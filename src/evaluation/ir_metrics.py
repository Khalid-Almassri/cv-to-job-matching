"""Graded IR metrics for the proxy ground truth: Precision@k, nDCG@k, MRR.

Conventions
-----------
* A document is *relevant* for P@k and MRR if ``rel > 0`` (rel ∈ {0, 1, 2}).
* nDCG uses exponential gain ``2^rel - 1`` and log2 discount. The ideal DCG is
  computed from **all** judged documents in the corpus for that query (not only
  the retrieved ones), so a method cannot score well by retrieving few documents.
* MRR = 1 / rank of the first relevant document within the run depth (0 if none).
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def dcg(gains: np.ndarray) -> float:
    """Discounted cumulative gain of a gain vector in rank order."""
    if gains.size == 0:
        return 0.0
    return float(np.sum(gains / np.log2(np.arange(2, gains.size + 2))))


def ideal_dcg(rel_counts: dict[int, int], k: int) -> float:
    """IDCG@k from the number of judged documents per grade, e.g. ``{2: 120, 1: 900}``."""
    rels: list[int] = []
    for grade in sorted(rel_counts, reverse=True):
        if grade > 0:
            rels.extend([grade] * min(rel_counts[grade], k - len(rels)))
        if len(rels) >= k:
            break
    return dcg(2.0 ** np.asarray(rels, dtype=float) - 1)


def query_metrics(ranked_rels: np.ndarray, rel_counts: dict[int, int], ks: Iterable[int] = (5, 10)) -> dict[str, float]:
    """Metrics for one query given the grades of its ranked documents."""
    out: dict[str, float] = {}
    for k in ks:
        top = ranked_rels[:k]
        out[f"P@{k}"] = float((top > 0).sum() / k)
        idcg = ideal_dcg(rel_counts, k)
        out[f"nDCG@{k}"] = dcg(2.0 ** top.astype(float) - 1) / idcg if idcg > 0 else 0.0
    hits = np.flatnonzero(ranked_rels > 0)
    out["MRR"] = float(1.0 / (hits[0] + 1)) if hits.size else 0.0
    return out


def evaluate_run(run: pd.DataFrame, rel_fn, rel_counts_fn, ks: Iterable[int] = (5, 10)) -> pd.DataFrame:
    """Per-query metrics for a run.

    Args:
        run: columns ``query_id, doc_id, rank`` (rank starts at 1).
        rel_fn: ``(query_id, doc_ids: np.ndarray) -> np.ndarray`` of grades.
        rel_counts_fn: ``query_id -> {grade: count}`` over the whole corpus.
    """
    rows = []
    for qid, g in run.sort_values(["query_id", "rank"]).groupby("query_id", sort=False):
        rels = rel_fn(qid, g.doc_id.to_numpy())
        rows.append({"query_id": qid, **query_metrics(rels, rel_counts_fn(qid), ks)})
    return pd.DataFrame(rows)
