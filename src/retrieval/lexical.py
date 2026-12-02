"""Lexical retrieval baselines: TF-IDF cosine similarity and Okapi BM25.

Both operate on the ``text_lex`` view (lower-cased, technical tokens protected).

BM25 is implemented with sparse matrices so that ~370 long CV queries can be
scored against ~66k jobs in seconds. The scoring function is **identical** to
``rank_bm25.BM25Okapi`` (same IDF with ``epsilon`` floor for negative IDFs, same
term-frequency saturation, query-term repeats counted); :func:`check_against_rank_bm25`
verifies this on a sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

TOKEN_PATTERN = r"(?u)\b[a-z0-9][a-z0-9+#.\-]*[a-z0-9+#]\b|\b[a-z0-9]\b"


def topk_from_scores(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k indices (sorted by descending score) and their scores."""
    k = min(k, scores.shape[1])
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-part, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, axis=1)
    return idx, np.take_along_axis(scores, idx, axis=1)


def to_run(qids, doc_ids: np.ndarray, idx: np.ndarray, scores: np.ndarray, method: str) -> pd.DataFrame:
    """Convert top-k index/score matrices to a long run DataFrame."""
    nq, k = idx.shape
    return pd.DataFrame({
        "query_id": np.repeat(np.asarray(qids, dtype=object), k),
        "doc_id": doc_ids[idx.ravel()],
        "rank": np.tile(np.arange(1, k + 1), nq),
        "score": scores.ravel().astype(np.float32),
        "method": method,
    })


class TfidfRetriever:
    """Cosine similarity between L2-normalised TF-IDF vectors (fit on the corpus side)."""

    name = "tfidf"

    def __init__(self, ngram_range=(1, 2), min_df=2, max_df=0.8) -> None:
        self.vec = TfidfVectorizer(ngram_range=tuple(ngram_range), min_df=min_df, max_df=max_df,
                                   sublinear_tf=True, token_pattern=TOKEN_PATTERN, dtype=np.float32)

    def fit(self, texts: list[str], doc_ids) -> "TfidfRetriever":
        self.D = self.vec.fit_transform(texts)
        self.doc_ids = np.asarray(doc_ids, dtype=object)
        return self

    def search(self, queries: list[str], qids, k: int, batch: int = 64) -> pd.DataFrame:
        Q = self.vec.transform(queries)
        runs = []
        for s in range(0, Q.shape[0], batch):
            sc = (Q[s : s + batch] @ self.D.T).toarray()
            idx, top = topk_from_scores(sc, k)
            runs.append(to_run(list(qids)[s : s + batch], self.doc_ids, idx, top, self.name))
        return pd.concat(runs, ignore_index=True)


class BM25Retriever:
    """Sparse-matrix Okapi BM25 equivalent to ``rank_bm25.BM25Okapi``."""

    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25, remove_stopwords: bool = True) -> None:
        self.k1, self.b, self.eps = k1, b, epsilon
        self.cv = CountVectorizer(token_pattern=TOKEN_PATTERN, lowercase=False,
                                  stop_words=list(ENGLISH_STOP_WORDS) if remove_stopwords else None, dtype=np.float32)

    def fit(self, texts: list[str], doc_ids) -> "BM25Retriever":
        tf = self.cv.fit_transform(texts).tocsr()                       # docs x vocab
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = dl.mean()
        df = np.bincount(tf.indices, minlength=tf.shape[1]).astype(np.float64)
        idf = np.log(n_docs - df + 0.5) - np.log(df + 0.5)
        idf = np.where(idf < 0, self.eps * idf.mean(), idf)            # rank_bm25 epsilon floor
        # saturated tf weight per non-zero: tf*(k1+1) / (tf + k1*(1-b+b*dl/avgdl))
        norm = self.k1 * (1 - self.b + self.b * dl / avgdl)
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        data = tf.data * (self.k1 + 1) / (tf.data + norm[rows])
        self.W = sp.csr_matrix((data * idf[tf.indices], tf.indices, tf.indptr), shape=tf.shape).T.tocsr()  # vocab x docs
        self.doc_ids = np.asarray(doc_ids, dtype=object)
        return self

    def search(self, queries: list[str], qids, k: int, batch: int = 64) -> pd.DataFrame:
        Q = self.cv.transform(queries)          # query term counts (repeats count, as in rank_bm25)
        runs = []
        for s in range(0, Q.shape[0], batch):
            sc = (Q[s : s + batch] @ self.W).toarray()
            idx, top = topk_from_scores(sc, k)
            runs.append(to_run(list(qids)[s : s + batch], self.doc_ids, idx, top, self.name))
        return pd.concat(runs, ignore_index=True)


def check_against_rank_bm25(texts: list[str], queries: list[str], **kw) -> float:
    """Max absolute score difference vs ``rank_bm25.BM25Okapi`` on the same tokenisation."""
    from rank_bm25 import BM25Okapi

    r = BM25Retriever(**kw).fit(texts, np.arange(len(texts)))
    analyzer = r.cv.build_analyzer()
    ref = BM25Okapi([analyzer(t) for t in texts], k1=r.k1, b=r.b, epsilon=r.eps)
    mine = (r.cv.transform(queries) @ r.W).toarray()
    theirs = np.stack([ref.get_scores(analyzer(q)) for q in queries])
    return float(np.abs(mine - theirs).max())
