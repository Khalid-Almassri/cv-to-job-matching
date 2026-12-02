"""Stage 3 CLI: run all retrieval methods in both directions and save the runs.

Methods: ``tfidf``, ``bm25``, ``biencoder`` (FAISS), ``crossencoder`` (re-ranks the
bi-encoder top-``rerank_k``). Each run is saved to
``stage3.runs_dir/<direction>_<method>.parquet`` with columns
``query_id, doc_id, rank, score, method`` (+ ``first_stage_rank`` for re-ranked runs).
A quick metric table (P@5/10, nDCG@5/10, MRR) is written to
``reports/stage3/retrieval_summary.md``; the full Stage-4 evaluation and error
analysis reuse the same run files.

Usage:
    python -m src.retrieval.run_retrieval [--directions cv2job job2cv] [--methods tfidf bm25 biencoder crossencoder]
                                          [--skip-existing] [--max-queries N]
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from src.evaluation.ir_metrics import evaluate_run
from src.retrieval.data import Direction, load_directions
from src.retrieval.dense import BiEncoderRetriever, EmbeddingStore
from src.retrieval.lexical import BM25Retriever, TfidfRetriever
from src.utils.common import resolve, save_df, setup

METHOD_FILE = {"tfidf": "tfidf", "bm25": "bm25", "biencoder": "biencoder", "crossencoder": "biencoder_crossencoder",
               "crossencoder_ft": "biencoder_crossencoder_ft"}  # _ft runs are produced on Colab (finetune_crossencoder rerank)


def run_direction(name: str, d: Direction, methods: list[str], cfg: dict, store: EmbeddingStore, args, log) -> dict:
    """Run the requested methods for one direction; returns {method: run DataFrame}."""
    s3 = cfg["stage3"]
    runs_dir = resolve(s3["runs_dir"])
    k = int(s3["top_k"])
    q_ids, d_ids = d.queries.qid.tolist(), d.corpus.did.tolist()
    runs: dict[str, pd.DataFrame] = {}

    def path(m: str):
        return runs_dir / f"{name}_{METHOD_FILE[m]}.parquet"

    def done(m: str) -> bool:
        if args.skip_existing and path(m).exists():
            runs[m] = pd.read_parquet(path(m))
            log.info("[%s] %s: loaded existing run", name, m)
            return True
        return False

    for m in ("tfidf", "bm25"):
        if m in methods and not done(m):
            t0 = time.time()
            r = (TfidfRetriever(**s3["tfidf"]) if m == "tfidf" else BM25Retriever(**s3["bm25"]))
            r.fit(d.corpus.text_lex.tolist(), d_ids)
            runs[m] = r.search(d.queries.text_lex.tolist(), q_ids, k)
            save_df(runs[m], path(m), log)
            log.info("[%s] %s: %d queries in %.1fs", name, m, len(q_ids), time.time() - t0)

    need_dense = "biencoder" in methods or "crossencoder" in methods
    if need_dense and not done("biencoder"):
        t0 = time.time()
        q_kind, d_kind = ("cv", "job") if name == "cv2job" else ("job", "cv")
        q_emb = store.get(q_kind, q_ids, d.queries.text_clean.tolist())
        d_emb = store.get(d_kind, d_ids, d.corpus.text_clean.tolist())
        runs["biencoder"] = BiEncoderRetriever().fit(d_emb, d_ids).search(q_emb, q_ids, k)
        save_df(runs["biencoder"], path("biencoder"), log)
        log.info("[%s] biencoder: %d queries in %.1fs", name, len(q_ids), time.time() - t0)

    if "crossencoder" in methods and not done("crossencoder"):
        from src.retrieval.rerank import CrossEncoderReranker

        c = s3["cross_encoder"]
        rr = CrossEncoderReranker(c["model"], int(c["max_length"]), int(c["batch_size"]))
        runs["crossencoder"] = rr.rerank(runs["biencoder"], dict(zip(d.queries.qid, d.queries.profile)),
                                         dict(zip(d.corpus.did, d.corpus.profile)), int(s3["rerank_k"]), log)
        save_df(runs["crossencoder"], path("crossencoder"), log)

    if "crossencoder_ft" in methods:
        if path("crossencoder_ft").exists():
            runs["crossencoder_ft"] = pd.read_parquet(path("crossencoder_ft"))
            log.info("[%s] crossencoder_ft: loaded run produced on Colab", name)
        else:
            log.warning("[%s] %s not found - run the Colab notebook first", name, path("crossencoder_ft").name)
    return {m: runs[m] for m in methods if m in runs}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--directions", nargs="+", default=["cv2job", "job2cv"], choices=["cv2job", "job2cv"])
    ap.add_argument("--methods", nargs="+", default=["tfidf", "bm25", "biencoder", "crossencoder"],
                    choices=list(METHOD_FILE))
    ap.add_argument("--skip-existing", action="store_true", help="Reuse run files that already exist")
    ap.add_argument("--max-queries", type=int, default=None, help="Use only the first N queries (debugging)")
    args = ap.parse_args(argv)

    cfg, log = setup("stage3_retrieval", args.config)
    dirs = load_directions(cfg, args.directions)
    if args.max_queries:
        for d in dirs.values():
            d.queries = d.queries.head(args.max_queries)
    store = EmbeddingStore(cfg, log)

    rows = []
    for name, d in dirs.items():
        log.info("=== %s: %d queries x %d documents ===", name, len(d.queries), len(d.corpus))
        for m, run in run_direction(name, d, args.methods, cfg, store, args, log).items():
            pq = evaluate_run(run, d.rel, d.rel_counts)
            save_df(pq, resolve(cfg["stage3"]["reports_dir"]) / f"per_query_{name}_{METHOD_FILE[m]}.csv")
            rows.append({"direction": name, "method": m, "n_queries": len(pq),
                         **pq.drop(columns="query_id").mean().round(4).to_dict()})
            log.info("[%s] %-12s %s", name, m, rows[-1])

    table = pd.DataFrame(rows)
    out = resolve(cfg["stage3"]["reports_dir"])
    table.to_csv(out / "retrieval_summary.csv", index=False)
    (out / "retrieval_summary.md").write_text(
        "# Stage 3 – retrieval summary (proxy qrels)\n\n" + table.to_markdown(index=False) + "\n", encoding="utf-8")
    log.info("\n%s", table.to_string(index=False))


if __name__ == "__main__":
    main()
