"""Dense bi-encoder retrieval with FAISS (exact inner product on L2-normalised vectors).

Embeddings are reused from earlier stages (same encoder, ``all-MiniLM-L6-v2``):

* jobs – ``paths.job_embeddings_cache`` (Stage 2: title + first 2,000 chars, 256 tokens)
* CVs  – ``data/interim/cv_emb_all-MiniLM-L6-v2.npy`` (Stage 1: mean of 200-word windows)

Missing vectors are encoded on the fly with the same recipe, so the module also
works on a fresh checkout.
"""

from __future__ import annotations

from typing import Any

import faiss
import numpy as np
import pandas as pd

from src.retrieval.lexical import to_run
from src.utils.common import resolve


class EmbeddingStore:
    """Looks up cached CV / job embeddings by id, encoding anything not cached."""

    def __init__(self, cfg: dict[str, Any], log) -> None:
        self.cfg, self.log = cfg, log
        self.model_name = cfg["stage3"]["dense"]["model"]
        short = self.model_name.split("/")[-1]
        self._cache: dict[str, tuple[np.ndarray, dict]] = {}
        job_path = resolve(cfg["paths"]["job_embeddings_cache"])
        cv_path = resolve(cfg["paths"]["interim_dir"]) / f"cv_emb_{short}.npy"
        for kind, path in (("job", job_path), ("cv", cv_path)):
            ids_path = path.with_suffix(".ids.npy")
            if path.exists() and ids_path.exists():
                ids = np.load(ids_path, allow_pickle=True)
                key = (lambda x: int(x)) if kind == "job" else (lambda x: str(x))
                self._cache[kind] = (np.load(path), {key(i): n for n, i in enumerate(ids)})
                log.info("  loaded %d cached %s embeddings (%s)", len(ids), kind, path.name)
        self._model = None

    def _encoder(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self._model.max_seq_length = 256
        return self._model

    def get(self, kind: str, ids, texts: list[str]) -> np.ndarray:
        """Embeddings for ``ids`` (``kind`` in {"cv", "job"}); ``texts`` used only for cache misses."""
        emb, index = self._cache.get(kind, (None, {}))
        key = int if kind == "job" else str
        rows = [index.get(key(i)) for i in ids]
        miss = [n for n, r in enumerate(rows) if r is None]
        dim = emb.shape[1] if emb is not None else self._encoder().get_sentence_embedding_dimension()
        out = np.zeros((len(rows), dim), dtype=np.float32)
        hit = [n for n, r in enumerate(rows) if r is not None]
        if hit:
            out[hit] = emb[[rows[n] for n in hit]]
        if miss:
            self.log.info("  encoding %d uncached %s texts", len(miss), kind)
            out[miss] = self._encoder().encode([texts[n][:2000] for n in miss], batch_size=64,
                                               normalize_embeddings=True, show_progress_bar=False)
        return out


class BiEncoderRetriever:
    """Exact top-k search with ``faiss.IndexFlatIP`` over normalised embeddings."""

    name = "biencoder"

    def fit(self, doc_emb: np.ndarray, doc_ids) -> "BiEncoderRetriever":
        self.index = faiss.IndexFlatIP(doc_emb.shape[1])
        self.index.add(np.ascontiguousarray(doc_emb, dtype=np.float32))
        self.doc_ids = np.asarray(doc_ids, dtype=object)
        return self

    def search(self, query_emb: np.ndarray, qids, k: int) -> pd.DataFrame:
        scores, idx = self.index.search(np.ascontiguousarray(query_emb, dtype=np.float32), k)
        return to_run(qids, self.doc_ids, idx, scores, self.name)
