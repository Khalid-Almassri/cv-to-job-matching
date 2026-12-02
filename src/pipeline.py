"""Run the whole project end to end, in order, with one command.

Each step calls a stage's own CLI (``python -m <module> ...``) in a separate process, so
memory is released between stages and every stage keeps its own log in ``logs/``.

GPU steps (BERT fine-tuning, cross-encoder training and re-ranking) are **reused by default**:
the models and runs produced on Colab are kept, and the step is skipped if its outputs exist.
Use ``--retrain-gpu`` to run them here instead (needs a CUDA GPU; on CPU they take many hours).
If the data the GPU models were trained on changes during the run (a content fingerprint of the
proxy qrels and the CV splits, taken before and after the alignment step), a warning is printed:
re-run the Colab notebooks to refresh them. Unchanged data -> the reused models are still valid.

Usage:
    python -m src.pipeline                        # everything, reusing the Colab models
    python -m src.pipeline --list                 # show the steps
    python -m src.pipeline --from retrieval       # resume from a step
    python -m src.pipeline --only evaluate error_analysis
    python -m src.pipeline --retrain-gpu          # also retrain BERT and the cross-encoder
    python -m src.pipeline --dry-run              # print the commands without running them
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, field

from src.utils.common import load_config, resolve, setup


@dataclass
class Step:
    name: str
    stage: str
    module: str
    args: list[str] = field(default_factory=list)
    gpu: bool = False                        # reused by default, retrained only with --retrain-gpu
    retrain_only: bool = False               # needed only when GPU steps are retrained
    outputs: list[str] = field(default_factory=list)   # what a reused GPU step must have produced
    note: str = ""


def build_steps(cfg: dict) -> list[Step]:
    runs = cfg["stage3"]["runs_dir"]
    ft = cfg["stage3"]["ce_finetune"]
    return [
        Step("download", "data", "src.data_prep.download_data", note="skips files already in data/raw"),
        Step("clean_resumes", "data", "src.data_prep.clean_resumes"),
        Step("clean_jobs", "data", "src.data_prep.clean_jobs"),
        Step("align", "2", "src.data_prep.taxonomy_alignment", note="never overwrites an annotated validation sample"),
        Step("baselines", "1", "src.models.baselines"),
        Step("sbert", "1", "src.models.sbert_classifier"),
        Step("bert_head_tail", "1", "src.models.bert_finetune", ["--truncation", "head_tail"], gpu=True,
             outputs=["models/stage1/bert_head_tail", "reports/stage1/bert_head_tail_metrics.json"],
             note="Colab: colab/stage1_bert_colab.ipynb"),
        Step("bert_sliding_window", "1", "src.models.bert_finetune", ["--truncation", "sliding_window"], gpu=True,
             outputs=["models/stage1/bert_sliding_window", "reports/stage1/bert_sliding_window_metrics.json"],
             note="Colab: colab/stage1_bert_colab.ipynb"),
        Step("compare", "1", "src.models.compare"),
        Step("retrieval", "3", "src.retrieval.run_retrieval",
             ["--methods", "tfidf", "bm25", "biencoder", "crossencoder"]),
        Step("ce_prepare", "3", "src.retrieval.finetune_crossencoder", ["prepare"], retrain_only=True),
        Step("ce_train", "3", "src.retrieval.finetune_crossencoder", ["train"], gpu=True,
             outputs=[ft["model_dir"]], note="Colab: colab/stage3_ce_colab.ipynb"),
        Step("ce_rerank", "3", "src.retrieval.finetune_crossencoder", ["rerank"], gpu=True,
             outputs=[f"{runs}/cv2job_biencoder_crossencoder_ft.parquet", f"{runs}/job2cv_biencoder_crossencoder_ft.parquet"],
             note="Colab: colab/stage3_ce_colab.ipynb"),
        Step("retrieval_eval", "3", "src.retrieval.run_retrieval",
             ["--methods", "tfidf", "bm25", "biencoder", "crossencoder", "crossencoder_ft", "--skip-existing"],
             note="scores all runs, incl. the fine-tuned cross-encoder"),
        Step("skill_gap", "3", "src.skills.run_skill_gap"),
        Step("evaluate", "4", "src.evaluation.evaluate"),
        Step("error_analysis", "4", "src.evaluation.error_analysis"),
    ]


def data_fingerprint(cfg: dict) -> str | None:
    """Content hash of what the GPU models depend on: proxy qrels + CV ids, labels and splits."""
    import hashlib

    import pandas as pd

    qrels, cvs = resolve(cfg["paths"]["category_qrels"]), resolve(cfg["paths"]["resumes_clean"])
    if not (qrels.exists() and cvs.exists()):
        return None
    h = hashlib.sha256(qrels.read_bytes())
    c = pd.read_parquet(cvs, columns=["cv_id", "category", "split"]).astype(str)
    h.update(c.sort_values("cv_id").to_csv(index=False).encode())
    return h.hexdigest()


def select(steps: list[Step], args) -> list[Step]:
    names = [s.name for s in steps]
    for n in (args.only or []) + [x for x in (args.from_step, args.to_step) if x]:
        if n not in names:
            raise SystemExit(f"Unknown step '{n}'. Steps: {', '.join(names)}")
    if args.only:
        return [s for s in steps if s.name in args.only]
    lo = names.index(args.from_step) if args.from_step else 0
    hi = names.index(args.to_step) if args.to_step else len(steps) - 1
    return steps[lo:hi + 1]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--from", dest="from_step", default=None, help="First step to run")
    ap.add_argument("--to", dest="to_step", default=None, help="Last step to run")
    ap.add_argument("--only", nargs="+", default=None, help="Run only these steps")
    ap.add_argument("--retrain-gpu", action="store_true", help="Retrain BERT and the cross-encoder here (needs a GPU)")
    ap.add_argument("--keep-going", action="store_true", help="Continue with the next step after a failure")
    ap.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    ap.add_argument("--list", action="store_true", help="List the steps and exit")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    steps = build_steps(cfg)
    if args.list:
        for i, s in enumerate(steps, 1):
            tag = " [GPU, reused by default]" if s.gpu else " [only with --retrain-gpu]" if s.retrain_only else ""
            print(f"{i:2d}. {s.name:<20} stage {s.stage:<4} python -m {s.module} {' '.join(s.args)}{tag}"
                  + (f"  - {s.note}" if s.note else ""))
        return

    _, log = setup("pipeline", args.config)
    plan = select(steps, args)
    extra = ["--config", args.config] if args.config else []
    fp_before = data_fingerprint(cfg)
    data_changed = False
    t_all, results = time.time(), []

    for s in plan:
        if s.retrain_only and not args.retrain_gpu:
            results.append((s.name, "skipped (Colab outputs reused)", 0.0))
            continue
        if s.gpu and not args.retrain_gpu:
            missing = [o for o in s.outputs if not resolve(o).exists()]
            if missing:
                log.error("[%s] GPU outputs missing: %s. Run %s or use --retrain-gpu.", s.name, ", ".join(missing),
                          s.note.replace("Colab: ", ""))
                results.append((s.name, "MISSING GPU OUTPUTS", 0.0))
                if not args.keep_going:
                    break
                continue
            if data_changed:
                log.warning("[%s] the data changed in this run but these outputs are reused - re-run %s to refresh them",
                            s.name, s.note.replace("Colab: ", ""))
            log.info("[%s] reusing existing outputs (%s)", s.name, ", ".join(s.outputs))
            results.append((s.name, "reused", 0.0))
            continue

        cmd = [sys.executable, "-m", s.module, *s.args, *extra]
        log.info("[%s] stage %s: %s", s.name, s.stage, " ".join(cmd[1:]))
        if args.dry_run:
            results.append((s.name, "dry-run", 0.0))
            continue
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=resolve(".")).returncode
        dt = time.time() - t0
        results.append((s.name, "ok" if rc == 0 else f"FAILED (exit {rc})", dt))
        log.info("[%s] %s in %.1f min", s.name, results[-1][1], dt / 60)
        if rc != 0 and not args.keep_going:
            break
        if s.name == "align":                 # downstream GPU outputs are compared against fresh data
            fp_before = data_fingerprint(cfg)
    data_changed = False

    log.info("Pipeline summary (%.1f min total):", (time.time() - t_all) / 60)
    for name, status, dt in results:
        log.info("  %-20s %-32s %6.1f min", name, status, dt / 60)
    not_run = [s.name for s in plan][len(results):]
    if not_run:
        log.info("  not run: %s", ", ".join(not_run))
    if any(st.startswith(("FAILED", "MISSING")) for _, st, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
