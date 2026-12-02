"""Stage 3 data layer: corpora, query sets and proxy relevance for both directions.

Directions
----------
* ``cv2job`` – queries: CVs of ``stage3.cv2job.query_splits`` (default: test, 373);
  corpus: all aligned LinkedIn jobs (``paths.jobs_aligned``, ~66k).
* ``job2cv`` – queries: a category-stratified sample of aligned jobs
  (``queries_per_category`` each, seed 42); corpus: CVs of ``job2cv.corpus_splits``
  (default: val + test). Train CVs are excluded so they stay available for
  fine-tuning the cross-encoder without leakage.

Relevance comes from ``paths.category_qrels`` (Stage 2): ``rel(job, cv_category)``.
A CV's grade for a job is the grade of the CV's category; pairs not listed are 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.utils.common import load_df


def cv_profile(row: pd.Series, n_chars: int) -> str:
    """Compact CV text for cross-encoders: summary + skills + experience, char-truncated."""
    parts = [row.get("sec_summary", ""), row.get("sec_skills", ""), row.get("sec_experience", "")]
    text = " ".join(p.replace("\n", " ") for p in parts if isinstance(p, str) and p)
    return (text or row["text_clean"])[:n_chars]


def job_profile(row: pd.Series, n_chars: int) -> str:
    """Compact job text for cross-encoders: title + responsibilities + qualifications + skills."""
    parts = [row.get("sec_responsibilities", ""), row.get("sec_qualifications", ""), row.get("sec_skills", ""),
             row.get("skills_desc", "")]
    body = " ".join(p.replace("\n", " ") for p in parts if isinstance(p, str) and p)
    if len(body) < 200:
        body = str(row["text_clean"]).replace("\n", " ")
    return f"{row['title_raw']}. {body}"[:n_chars]


@dataclass
class Direction:
    """Queries, corpus and relevance lookups for one retrieval direction."""

    name: str
    queries: pd.DataFrame          # must contain `qid` and text columns
    corpus: pd.DataFrame           # must contain `did` and text columns
    _rel_by_cat: dict[str, pd.Series] = field(default_factory=dict, repr=False)
    _qrels: pd.DataFrame | None = field(default=None, repr=False)

    # --- relevance ---------------------------------------------------------
    def rel(self, qid: Any, doc_ids: np.ndarray) -> np.ndarray:
        """Grades of ``doc_ids`` for query ``qid``."""
        if self.name == "cv2job":
            cat = self._q_cat[qid]
            return self._rel_by_cat[cat].reindex(doc_ids).fillna(0).to_numpy(dtype=int)
        job_rel = self._job_rel[qid]          # {cv_category: rel}
        cats = self._d_cat.reindex(doc_ids).to_numpy()
        return np.array([job_rel.get(c, 0) for c in cats], dtype=int)

    def rel_counts(self, qid: Any) -> dict[int, int]:
        """Number of corpus documents per grade for ``qid`` (for IDCG)."""
        return self._counts[qid]

    def finalize(self, qrels: pd.DataFrame) -> "Direction":
        """Pre-compute relevance lookups from the category qrels."""
        self._qrels = qrels
        if self.name == "cv2job":
            corpus_ids = set(self.corpus.did)
            q = qrels[qrels.job_id.isin(corpus_ids)]
            self._rel_by_cat = {c: g.set_index("job_id").rel for c, g in q.groupby("cv_category")}
            self._q_cat = self.queries.set_index("qid").category.to_dict()
            cat_counts = {c: s.value_counts().to_dict() for c, s in self._rel_by_cat.items()}
            self._counts = {qid: cat_counts.get(c, {}) for qid, c in self._q_cat.items()}
        else:
            q = qrels[qrels.job_id.isin(set(self.queries.qid))]
            self._job_rel = {j: dict(zip(g.cv_category, g.rel)) for j, g in q.groupby("job_id")}
            self._d_cat = self.corpus.set_index("did").category
            n_per_cat = self.corpus.category.value_counts().to_dict()
            self._counts = {}
            for j in self.queries.qid:
                c: dict[int, int] = {}
                for cat, r in self._job_rel.get(j, {}).items():
                    c[r] = c.get(r, 0) + n_per_cat.get(cat, 0)
                self._counts[j] = c
        return self


def load_directions(cfg: dict[str, Any], which: list[str] | None = None) -> dict[str, Direction]:
    """Build the ``cv2job`` and/or ``job2cv`` directions from processed data."""
    s3, seed = cfg["stage3"], int(cfg["project"]["seed"])
    ccfg = s3["cross_encoder"]
    cvs = load_df(cfg["paths"]["resumes_clean"])
    jobs = load_df(cfg["paths"]["jobs_aligned"])
    qrels = load_df(cfg["paths"]["category_qrels"])
    cvs["cv_id"] = cvs.cv_id.astype(str)
    which = which or ["cv2job", "job2cv"]
    out: dict[str, Direction] = {}

    if "cv2job" in which:
        q = cvs[cvs.split.isin(s3["cv2job"]["query_splits"])].copy()
        q["qid"] = q.cv_id
        q["profile"] = q.apply(lambda r: cv_profile(r, ccfg["query_chars"]), axis=1)
        d = jobs.copy()
        d["did"] = d.job_id
        d["profile"] = d.apply(lambda r: job_profile(r, ccfg["doc_chars"]), axis=1)
        out["cv2job"] = Direction("cv2job", q.reset_index(drop=True), d.reset_index(drop=True)).finalize(qrels)

    if "job2cv" in which:
        n = int(s3["job2cv"]["queries_per_category"])
        q = (jobs.groupby("category", group_keys=False)
             .apply(lambda g: g.sample(min(n, len(g)), random_state=seed)).copy())
        q["qid"] = q.job_id
        q["profile"] = q.apply(lambda r: job_profile(r, ccfg["query_chars"]), axis=1)
        d = cvs[cvs.split.isin(s3["job2cv"]["corpus_splits"])].copy()
        d["did"] = d.cv_id
        d["profile"] = d.apply(lambda r: cv_profile(r, ccfg["doc_chars"]), axis=1)
        out["job2cv"] = Direction("job2cv", q.reset_index(drop=True), d.reset_index(drop=True)).finalize(qrels)
    return out
