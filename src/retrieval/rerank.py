"""Two-stage re-ranking: bi-encoder top-K candidates re-scored by a cross-encoder.

The cross-encoder (default ``cross-encoder/ms-marco-MiniLM-L-6-v2``) reads the
concatenated ``(query profile, document profile)`` pair, truncated to
``max_length`` word-pieces. Profiles are compact section-based texts built in
:mod:`src.retrieval.data` (CV: summary + skills + experience; job: title +
responsibilities + qualifications + skills), because full CVs and postings do
not fit together in 512 tokens.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd


class CrossEncoderReranker:
    """Re-score the top ``k`` candidates of a first-stage run with a cross-encoder."""

    name = "biencoder+crossencoder"

    def __init__(self, model_name: str, max_length: int = 512, batch_size: int = 32) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=max_length)
        self.batch_size = batch_size

    def rerank(self, first_stage: pd.DataFrame, q_text: dict, d_text: dict, k: int, log=None) -> pd.DataFrame:
        """Return a run containing the top-``k`` first-stage candidates re-ordered by cross-encoder score."""
        cand = first_stage[first_stage["rank"] <= k].sort_values(["query_id", "rank"]).reset_index(drop=True)
        pairs = [(q_text[q], d_text[d]) for q, d in zip(cand.query_id, cand.doc_id)]
        t0 = time.time()
        if log:
            log.info("  cross-encoding %d pairs (%d queries x top-%d)", len(pairs), cand.query_id.nunique(), k)
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=True, convert_to_numpy=True)
        if log:
            log.info("  cross-encoder done in %.0fs (%.1f pairs/s)", time.time() - t0, len(pairs) / max(time.time() - t0, 1e-9))
        cand = cand.assign(first_stage_rank=cand["rank"], score=np.asarray(scores, dtype=np.float32), method=self.name)
        cand = cand.sort_values(["query_id", "score"], ascending=[True, False], kind="stable")
        cand["rank"] = cand.groupby("query_id").cumcount() + 1
        return cand.reset_index(drop=True)
