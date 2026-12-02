"""Fine-tune the cross-encoder on proxy category-aligned (CV, job) pairs – no synthetic pairs.

Three sub-commands (``prepare`` runs locally, ``train`` / ``rerank`` on a Colab GPU):

``prepare``
    Builds a compact, self-contained bundle in ``ce_finetune.bundle_dir``:

    * ``profiles.parquet``     – ``pid -> text`` for every CV / job profile needed
      (``cv:<id>`` / ``job:<id>``; same profile builders as :mod:`src.retrieval.data`)
    * ``train_pairs.parquet``  – ``q_pid, d_pid, label`` with graded labels ``rel / 2``
    * ``rerank_<dir>.parquet`` – bi-encoder top-``rerank_k`` candidates of each evaluation
      direction (``query_id, doc_id, q_pid, d_pid, first_stage_rank``)

    Training pairs come only from **train-split CVs**. For each CV it samples jobs with
    proxy rel=2 (same category, strong), rel=1 (weak / adjacent / secondary), *hard*
    negatives (rel=0 jobs the bi-encoder ranks in its top ``hard_neg_pool``) and random
    negatives. Jobs used as Job->CV evaluation queries are excluded from training.
    With ``bidirectional`` each pair is also added as ``(job, cv)`` so one model serves
    both directions.

``train``
    Plain PyTorch loop over ``AutoModelForSequenceClassification`` (1 logit) with
    ``BCEWithLogitsLoss`` on the soft labels, AdamW + linear warm-up, fp16 on CUDA.
    Saves an HF checkpoint loadable by ``sentence_transformers.CrossEncoder``.

``rerank``
    Scores the candidate files with the fine-tuned model and writes
    ``stage3.runs_dir/<dir>_biencoder_crossencoder_ft.parquet`` (same format as other runs).

Usage:
    python -m src.retrieval.finetune_crossencoder prepare      # local
    python -m src.retrieval.finetune_crossencoder train        # Colab GPU
    python -m src.retrieval.finetune_crossencoder rerank       # Colab GPU
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from src.utils.common import load_df, resolve, save_df, save_json, setup


# =============================================================================
# prepare (local)
# =============================================================================
def prepare(cfg: dict[str, Any], log) -> None:
    from src.retrieval.data import cv_profile, job_profile, load_directions
    from src.retrieval.dense import BiEncoderRetriever, EmbeddingStore

    s3, fcfg, seed = cfg["stage3"], cfg["stage3"]["ce_finetune"], int(cfg["project"]["seed"])
    rng = np.random.RandomState(seed)
    out = resolve(fcfg["bundle_dir"])
    out.mkdir(parents=True, exist_ok=True)
    nchars = int(s3["cross_encoder"]["query_chars"])

    dirs = load_directions(cfg)                    # evaluation directions (test CVs / sampled job queries)
    eval_job_queries = set(dirs["job2cv"].queries.qid)
    cvs = load_df(cfg["paths"]["resumes_clean"])
    cvs["cv_id"] = cvs.cv_id.astype(str)
    jobs = load_df(cfg["paths"]["jobs_aligned"])
    qrels = load_df(cfg["paths"]["category_qrels"])

    train_cvs = cvs[cvs.split.isin(fcfg["train_cv_splits"])].reset_index(drop=True)
    pool_jobs = jobs[~jobs.job_id.isin(eval_job_queries)].reset_index(drop=True)
    rel_by_cat = {c: g.set_index("job_id").rel for c, g in qrels[qrels.job_id.isin(set(pool_jobs.job_id))].groupby("cv_category")}
    log.info("Training CVs: %d | candidate jobs: %d (excluding %d Job->CV eval queries)",
             len(train_cvs), len(pool_jobs), len(eval_job_queries))

    # hard negatives from the bi-encoder
    store = EmbeddingStore(cfg, log)
    job_emb = store.get("job", pool_jobs.job_id.tolist(), pool_jobs.text_clean.tolist())
    cv_emb = store.get("cv", train_cvs.cv_id.tolist(), train_cvs.text_clean.tolist())
    k = int(fcfg["hard_neg_pool"])
    bi = BiEncoderRetriever().fit(job_emb, pool_jobs.job_id.tolist()).search(cv_emb, train_cvs.cv_id.tolist(), k)
    top_by_cv = bi.groupby("query_id").doc_id.apply(list).to_dict()

    all_job_ids = pool_jobs.job_id.to_numpy()
    n = fcfg["per_cv"]
    recs = []
    for cv_id, cat in zip(train_cvs.cv_id, train_cvs.category):
        rel = rel_by_cat.get(cat, pd.Series(dtype=int))
        pos2 = rel.index[rel.values == 2].to_numpy()
        pos1 = rel.index[rel.values == 1].to_numpy()
        hard = [j for j in top_by_cv.get(cv_id, []) if rel.get(j, 0) == 0]
        picks = []
        for arr, m, lab in ((pos2, n["rel2"], 1.0), (pos1, n["rel1"], 0.5)):
            if len(arr):
                picks += [(j, lab) for j in rng.choice(arr, min(m, len(arr)), replace=False)]
        if hard:
            picks += [(j, 0.0) for j in rng.choice(hard, min(n["hard_neg"], len(hard)), replace=False)]
        rand = []
        while len(rand) < n["rand_neg"]:
            j = all_job_ids[rng.randint(len(all_job_ids))]
            if rel.get(j, 0) == 0:
                rand.append(j)
        picks += [(j, 0.0) for j in rand]
        recs += [(f"cv:{cv_id}", f"job:{int(j)}", lab) for j, lab in picks]
    pairs = pd.DataFrame(recs, columns=["q_pid", "d_pid", "label"])
    if fcfg.get("bidirectional", True):
        pairs = pd.concat([pairs, pairs.rename(columns={"q_pid": "d_pid", "d_pid": "q_pid"})], ignore_index=True)
    pairs = pairs.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # evaluation candidates (bi-encoder top-k) for both directions
    runs_dir = resolve(s3["runs_dir"])
    rk = int(s3["rerank_k"])
    cand = {}
    for name, (qp, dp) in {"cv2job": ("cv", "job"), "job2cv": ("job", "cv")}.items():
        r = pd.read_parquet(runs_dir / f"{name}_biencoder.parquet")
        r = r[r["rank"] <= rk].rename(columns={"rank": "first_stage_rank"})
        r["q_pid"] = qp + ":" + r.query_id.astype(str)
        r["d_pid"] = dp + ":" + r.doc_id.astype(str)
        cand[name] = r[["query_id", "doc_id", "q_pid", "d_pid", "first_stage_rank"]]

    need = set(pairs.q_pid) | set(pairs.d_pid) | {p for c in cand.values() for p in set(c.q_pid) | set(c.d_pid)}
    need_cv = {p[3:] for p in need if p.startswith("cv:")}
    need_job = {int(p[4:]) for p in need if p.startswith("job:")}
    prof = pd.concat([
        pd.DataFrame({"pid": "cv:" + cvs.loc[cvs.cv_id.isin(need_cv), "cv_id"],
                      "text": cvs[cvs.cv_id.isin(need_cv)].apply(lambda r: cv_profile(r, nchars), axis=1)}),
        pd.DataFrame({"pid": "job:" + jobs.loc[jobs.job_id.isin(need_job), "job_id"].astype(str),
                      "text": jobs[jobs.job_id.isin(need_job)].apply(lambda r: job_profile(r, nchars), axis=1)}),
    ], ignore_index=True)
    assert need <= set(prof.pid), "missing profiles"

    save_df(prof, out / "profiles.parquet", log)
    save_df(pairs, out / "train_pairs.parquet", log)
    for name, c in cand.items():
        c = c.assign(query_id=c.query_id.astype(str), doc_id=c.doc_id.astype(str))
        save_df(c, out / f"rerank_{name}.parquet", log)
    stats = {"train_pairs": len(pairs), "label_counts": pairs.label.value_counts().to_dict(),
             "train_cvs": len(train_cvs), "profiles": len(prof),
             "rerank_pairs": {k: len(v) for k, v in cand.items()}}
    save_json(stats, out / "bundle_stats.json")
    log.info("Bundle stats: %s", stats)


# =============================================================================
# train / rerank (GPU)
# =============================================================================
def _device_amp(fcfg):
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return dev, bool(fcfg["fp16"]) and dev.type == "cuda"


def train(cfg: dict[str, Any], log, max_pairs: int | None = None, epochs: int | None = None) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    fcfg, seed = cfg["stage3"]["ce_finetune"], int(cfg["project"]["seed"])
    bundle = resolve(fcfg["bundle_dir"])
    prof = pd.read_parquet(bundle / "profiles.parquet").set_index("pid").text.to_dict()
    pairs = pd.read_parquet(bundle / "train_pairs.parquet")
    if max_pairs:
        pairs = pairs.head(max_pairs)
    dev, amp = _device_amp(fcfg)
    log.info("Device %s | AMP %s | %d training pairs | label counts %s", dev, amp, len(pairs),
             pairs.label.value_counts().to_dict())

    tok = AutoTokenizer.from_pretrained(fcfg["base_model"])
    model = AutoModelForSequenceClassification.from_pretrained(fcfg["base_model"], num_labels=1).to(dev)
    q = [prof[p] for p in pairs.q_pid]
    d = [prof[p] for p in pairs.d_pid]
    y = torch.tensor(pairs.label.to_numpy(), dtype=torch.float32)

    bs, n_ep = int(fcfg["batch_size"]), int(epochs or fcfg["epochs"])
    g = torch.Generator().manual_seed(seed)
    steps = (len(pairs) + bs - 1) // bs * n_ep
    no_decay = ("bias", "LayerNorm.weight")
    opt = torch.optim.AdamW([
        {"params": [p for n_, p in model.named_parameters() if not any(x in n_ for x in no_decay)],
         "weight_decay": float(fcfg["weight_decay"])},
        {"params": [p for n_, p in model.named_parameters() if any(x in n_ for x in no_decay)], "weight_decay": 0.0},
    ], lr=float(fcfg["lr"]))
    sched = get_linear_schedule_with_warmup(opt, int(float(fcfg["warmup_ratio"]) * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history = []
    log.info("TRAINING STARTED: %d epochs x %d steps", n_ep, steps // n_ep)
    for ep in range(1, n_ep + 1):
        model.train()
        perm = torch.randperm(len(pairs), generator=g).tolist()
        t0, tot = time.time(), 0.0
        for s in range(0, len(perm), bs):
            idx = perm[s : s + bs]
            enc = tok([q[i] for i in idx], [d[i] for i in idx], truncation="longest_first",
                      max_length=int(fcfg["max_length"]), padding=True, return_tensors="pt").to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits.float(), y[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(idx)
            step = s // bs + 1
            if step % 100 == 0:
                log.info("  epoch %d step %d/%d loss=%.4f (%.0fs)", ep, step, (len(perm) + bs - 1) // bs,
                         tot / (s + len(idx)), time.time() - t0)
        history.append({"epoch": ep, "train_loss": tot / len(perm), "seconds": time.time() - t0})
        log.info("Epoch %d: loss=%.4f (%.0fs)", ep, tot / len(perm), time.time() - t0)

    out = resolve(fcfg["model_dir"])
    model.save_pretrained(out)
    tok.save_pretrained(out)
    save_json({"history": history, "n_pairs": len(pairs), "config": fcfg}, out / "training_info.json")
    log.info("Saved fine-tuned cross-encoder -> %s", out)


def rerank(cfg: dict[str, Any], log, max_queries: int | None = None) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    s3, fcfg = cfg["stage3"], cfg["stage3"]["ce_finetune"]
    bundle, mdir = resolve(fcfg["bundle_dir"]), resolve(fcfg["model_dir"])
    prof = pd.read_parquet(bundle / "profiles.parquet").set_index("pid").text.to_dict()
    dev, amp = _device_amp(fcfg)
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForSequenceClassification.from_pretrained(mdir).to(dev).eval()
    bs = int(fcfg["batch_size"]) * 4
    runs_dir = resolve(s3["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    for name in ("cv2job", "job2cv"):
        c = pd.read_parquet(bundle / f"rerank_{name}.parquet")
        if max_queries:
            c = c[c.query_id.isin(c.query_id.unique()[:max_queries])]
        q, d = [prof[p] for p in c.q_pid], [prof[p] for p in c.d_pid]
        scores = np.zeros(len(c), dtype=np.float32)
        t0 = time.time()
        with torch.no_grad():
            for s in range(0, len(c), bs):
                enc = tok(q[s : s + bs], d[s : s + bs], truncation="longest_first", max_length=int(fcfg["max_length"]),
                          padding=True, return_tensors="pt").to(dev)
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                    scores[s : s + bs] = model(**enc).logits.squeeze(-1).float().cpu().numpy()
        log.info("[%s] scored %d pairs in %.0fs", name, len(c), time.time() - t0)
        run = c[["query_id", "doc_id", "first_stage_rank"]].assign(score=scores, method="biencoder+crossencoder_ft")
        job_col = "doc_id" if name == "cv2job" else "query_id"          # restore int64 job ids (CV ids stay str)
        run[job_col] = run[job_col].astype("int64")
        run = run.sort_values(["query_id", "score"], ascending=[True, False], kind="stable")
        run["rank"] = run.groupby("query_id").cumcount() + 1
        save_df(run.reset_index(drop=True), runs_dir / f"{name}_biencoder_crossencoder_ft.parquet", log)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "train", "rerank"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-pairs", type=int, default=None, help="train: use only N pairs (smoke test)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-queries", type=int, default=None, help="rerank: only N queries per direction (smoke test)")
    args = ap.parse_args(argv)
    cfg, log = setup(f"stage3_ce_{args.command}", args.config)
    if args.command == "prepare":
        prepare(cfg, log)
    elif args.command == "train":
        train(cfg, log, args.max_pairs, args.epochs)
    else:
        rerank(cfg, log, args.max_queries)


if __name__ == "__main__":
    main()
