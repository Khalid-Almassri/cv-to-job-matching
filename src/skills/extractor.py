"""Hybrid skill extraction: ESCO phrase matching + transformer NER, normalised to ESCO.

1. **Exact ESCO matching** – FlashText (Aho-Corasick-style trie) over all ESCO
   preferred / alternative / hidden labels plus acronym aliases, applied to the
   ``text_lex`` view. Aliases that are too short or that fire in more than
   ``max_alias_doc_freq`` of sampled documents (e.g. "lead", "sales") are dropped
   – a data-driven filter for over-generic labels.
2. **Fuzzy ESCO matching** – short items from skill lists (CV "Skills" sections,
   comma/bullet separated) that did not match exactly are compared with all aliases
   using ``rapidfuzz`` ``token_sort_ratio`` (catches "MS-Excel", "Microsoft Excell").
3. **Transformer NER** – token classifiers trained on the SkillSpan corpus
   (``jjzha/jobbert_skill_extraction`` and ``jjzha/jobbert_knowledge_extraction``)
   tag skill / knowledge spans in free text. Each span is **linked** to ESCO by exact
   alias lookup or, failing that, nearest ESCO label by sentence-embedding cosine
   (>= ``ner_link_threshold``); unlinked spans are kept as free-text skills
   (``free:<span>``).

Every extracted skill is ``{"id", "label", "sources"}`` with ``id`` an ESCO URI or
``free:<normalised span>``.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable

import numpy as np

from src.skills.esco import ESCO, normalise_alias
from src.utils.common import resolve

_ITEM_SPLIT = re.compile(r"[,;\n|•·]+|\s{2,}|\s-\s")
_KIND_PRIORITY = {"preferred": 0, "alt": 1, "acronym": 2, "hidden": 3}
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _STOP  # noqa: E402


def merge_bio(ents: list[dict], text: str) -> list[str]:
    """Merge pipeline entities into spans.

    The JobBERT taggers use bare ``B`` / ``I`` labels, so the HF aggregation returns a
    ``B`` piece and separate ``I`` pieces. An ``I`` piece that starts within one
    character of the previous piece's end is appended to it; the span text is cut
    from the original chunk via character offsets.
    """
    spans: list[list[int]] = []
    for e in sorted(ents, key=lambda x: x["start"]):
        if e["entity_group"] == "I" and spans and e["start"] <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], e["end"])
        else:
            spans.append([e["start"], e["end"]])
    return [re.sub(r"\s+", " ", text[s:t]).strip(" .,:;-()") for s, t in spans]


class SkillEmbedder:
    """Sentence embeddings for ESCO labels (cached on disk) and arbitrary skill strings."""

    def __init__(self, esco: ESCO, model_name: str, cache_dir: str, log=None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.uris = esco.skills.uri.tolist()
        self.uri_index = {u: i for i, u in enumerate(self.uris)}
        cache = resolve(cache_dir) / f"esco_label_emb_{model_name.split('/')[-1]}.npy"
        if cache.exists() and np.load(cache, mmap_mode="r").shape[0] == len(self.uris):
            self.label_emb = np.load(cache)
        else:
            if log:
                log.info("Encoding %d ESCO skill labels (cached afterwards) ...", len(self.uris))
            self.label_emb = self.model.encode(esco.skills.label.tolist(), batch_size=256,
                                               normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.label_emb)
        self._free: dict[str, np.ndarray] = {}

    def encode_free(self, texts: list[str]) -> np.ndarray:
        new = [t for t in dict.fromkeys(texts) if t not in self._free]
        if new:
            for t, e in zip(new, self.model.encode(new, batch_size=128, normalize_embeddings=True)):
                self._free[t] = e.astype(np.float32)
        return np.stack([self._free[t] for t in texts]) if texts else np.zeros((0, self.label_emb.shape[1]), np.float32)

    def vector(self, skill_id: str, label: str) -> np.ndarray:
        i = self.uri_index.get(skill_id)
        return self.label_emb[i] if i is not None else self.encode_free([label])[0]


class SkillExtractor:
    """ESCO exact + fuzzy matching and NER-based skill extraction."""

    def __init__(self, esco: ESCO, scfg: dict[str, Any], embedder: SkillEmbedder | None = None, log=None) -> None:
        from flashtext import KeywordProcessor

        self.esco, self.cfg, self.log, self.embedder = esco, scfg, log, embedder
        self.labels = esco.label
        al = esco.aliases.copy()
        wl = set(scfg.get("alias_whitelist", []))
        al = al[al.label_kind != "hidden"]                          # hidden labels = misspellings / search terms
        al = al[(al.alias.str.len() >= int(scfg["min_alias_chars"])) | al.alias.isin(wl)]
        al = al[~al.alias.isin(set(scfg.get("alias_blocklist", [])))]   # ambiguous surface forms
        al["prio"] = al.label_kind.map(_KIND_PRIORITY)
        al = al.sort_values("prio").drop_duplicates("alias")      # one URI per surface form
        self.alias2uri: dict[str, str] = dict(zip(al.alias, al.uri))
        # Single-word aliases that are ordinary words ("design", "lead", "care", "history") are only
        # trusted inside skill lists; multi-word aliases and technical single tokens (acronyms such as
        # SQL / CRM / CPR, tokens with digits or + # .) are matched anywhere in the text.
        raw = al.raw.fillna("").astype(str)
        single = al.alias.str.count(" ") == 0
        acronym = single & raw.str.strip().str.isupper() & (raw.str.strip().str.len() <= 6)
        technical = al.alias.str.contains(r"[0-9+#.]") | al.alias.isin(wl) | (al.label_kind == "acronym")
        full_aliases = al.alias[(~single | technical) & ~acronym].tolist()
        skill_aliases = al.alias[single & ~technical & ~acronym].tolist()
        self.kp = KeywordProcessor(case_sensitive=True)            # applied to the whole lexical text
        for a in full_aliases:
            self.kp.add_keyword(a, a)
        self.kp_skill = KeywordProcessor(case_sensitive=True)      # applied to skill lists only
        for a in skill_aliases:
            self.kp_skill.add_keyword(a, a)
        # All-caps ESCO acronyms ("SQL", "CRM", "CALL") must also be all-caps in the original-case text.
        self.kp_acr = KeywordProcessor(case_sensitive=True)
        for r, a in zip(raw[acronym], al.alias[acronym]):
            self.kp_acr.add_keyword(r.strip(), a)
        if log:
            log.info("Aliases: %d matched anywhere, %d single-word only in skill lists, %d case-sensitive acronyms",
                     len(full_aliases), len(skill_aliases), int(acronym.sum()))
        self._ner = None

    # ------------------------------------------------------------------ filters
    def drop_generic_aliases(self, sample_texts: Iterable[str]) -> list[str]:
        """Remove aliases whose document frequency in ``sample_texts`` exceeds ``max_alias_doc_freq``."""
        texts = list(sample_texts)
        df = Counter()
        for t in texts:
            df.update(set(self.kp.extract_keywords(t)))
        limit = float(self.cfg["max_alias_doc_freq"]) * len(texts)
        generic = sorted(a for a, n in df.items() if n > limit)
        for a in generic:
            self.kp.remove_keyword(a)
            self.alias2uri.pop(a, None)
        if self.log:
            self.log.info("Dropped %d over-generic aliases (df > %.0f%%): %s", len(generic),
                          100 * float(self.cfg["max_alias_doc_freq"]), generic[:30])
        return generic

    # ------------------------------------------------------------------ ESCO matching
    def exact(self, text_lex: str, skill_text: str = "", text_clean: str = "") -> dict[str, str]:
        """{uri: alias}: aliases over ``text_lex``, acronyms over cased ``text_clean``, single words over skill list."""
        out: dict[str, str] = {}
        hits = self.kp.extract_keywords(text_lex) + self.kp_acr.extract_keywords(text_clean or "")
        if skill_text:
            hits += self.kp_skill.extract_keywords(normalise_alias(skill_text))
        for a in hits:
            if a in self.alias2uri:
                out.setdefault(self.alias2uri[a], a)
        return out

    def fuzzy(self, skill_text: str, already: set[str]) -> dict[str, str]:
        """Fuzzy-match short skill-list items (1-6 words) that were not matched exactly."""
        from rapidfuzz import fuzz, process

        if not hasattr(self, "_token_index"):
            # 4-char token prefix -> aliases; a fuzzy candidate must share a token prefix with the item.
            # Keeps typo matches ("excell" ~ "excel") while shrinking 100k choices to a few hundred.
            self._token_index: dict[str, list[str]] = {}
            for a in self.alias2uri:
                for t in {t[:4] for t in a.split()}:
                    self._token_index.setdefault(t, []).append(a)
        out: dict[str, str] = {}
        for item in _ITEM_SPLIT.split(skill_text or ""):
            norm = normalise_alias(item)
            if not norm or not 1 <= len(norm.split()) <= 6 or norm in self.alias2uri:
                continue
            cands = list({a for t in {t[:4] for t in norm.split()} for a in self._token_index.get(t, ())})
            if not cands:
                continue
            hit = process.extractOne(norm, cands, scorer=fuzz.token_sort_ratio,
                                     score_cutoff=float(self.cfg["fuzzy_threshold"]))
            if hit:
                uri = self.alias2uri[hit[0]]
                if uri not in already:
                    out.setdefault(uri, item.strip())
        return out

    # ------------------------------------------------------------------ NER
    def _pipelines(self):
        if self._ner is None:
            import torch
            from transformers import pipeline

            dev = 0 if torch.cuda.is_available() else -1
            self._ner = [pipeline("token-classification", model=m, aggregation_strategy="first", device=dev)
                         for m in self.cfg["ner_models"]]
        return self._ner

    def ner_spans(self, texts: list[str]) -> list[list[str]]:
        """Skill / knowledge spans per text.

        Long texts are cut into windows of at most ``ner_max_tokens`` word-pieces using the
        tokenizer's character offsets (word counts are unreliable: symbol-heavy CVs can expand
        375 words into >600 word-pieces), always cutting at a whitespace boundary.
        """
        tok = self._pipelines()[0].tokenizer
        size = min(int(self.cfg["ner_max_tokens"]), 510)
        chunks, owner = [], []
        for i, t in enumerate(texts):
            t = t or ""
            offs = tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            start_tok = 0
            while start_tok < len(offs) or (not offs and start_tok == 0):
                if not offs:
                    chunks.append(t)
                    owner.append(i)
                    break
                end_tok = min(start_tok + size, len(offs))
                # back off to a token that starts after whitespace so words are not split
                while end_tok < len(offs) and end_tok > start_tok + size // 2 and \
                        not t[offs[end_tok - 1][1]: offs[end_tok][0]].isspace():
                    end_tok -= 1
                chunks.append(t[offs[start_tok][0]: offs[end_tok - 1][1]])
                owner.append(i)
                start_tok = end_tok
        spans: list[list[str]] = [[] for _ in texts]
        for pipe in self._pipelines():
            for i, chunk, ents in zip(owner, chunks, pipe(chunks, batch_size=int(self.cfg["ner_batch_size"]))):
                for s in merge_bio(ents, chunk):
                    words = s.lower().split()
                    if len(s) >= 2 and len(words) <= 8 and not all(w in _STOP for w in words):
                        spans[i].append(s)
        return spans

    def link_spans(self, spans: list[str]) -> dict[str, str]:
        """Map NER spans to ESCO URIs (alias lookup, then embedding NN) or ``free:<span>``."""
        out: dict[str, str] = {}
        todo = []
        for s in dict.fromkeys(spans):
            n = normalise_alias(s)
            if not n:
                continue
            if n in self.alias2uri:
                out.setdefault(self.alias2uri[n], s)
            else:
                todo.append((s, n))
        if todo and self.embedder is not None:
            E = self.embedder.encode_free([n for _, n in todo])
            sims = E @ self.embedder.label_emb.T
            best = sims.argmax(axis=1)
            for (s, n), j, sim in zip(todo, best, sims[np.arange(len(todo)), best]):
                if sim >= float(self.cfg["ner_link_threshold"]):
                    out.setdefault(self.embedder.uris[j], s)
                else:
                    out.setdefault(f"free:{n}", s)
        else:
            for s, n in todo:
                out.setdefault(f"free:{n}", s)
        return out

    # ------------------------------------------------------------------ combined
    def extract_many(self, docs: list[dict[str, str]], use_ner: bool = True) -> list[list[dict[str, Any]]]:
        """Extract skills for documents with keys ``text_lex``, ``text_clean``, ``skill_text``."""
        ner = self.ner_spans([d["text_clean"] for d in docs]) if use_ner else [[] for _ in docs]
        results = []
        for d, spans in zip(docs, ner):
            found: dict[str, dict[str, Any]] = {}

            def add(uri: str, surface: str, src: str) -> None:
                rec = found.setdefault(uri, {"id": uri, "label": self.labels.get(uri, uri.removeprefix("free:")),
                                             "surface": surface, "sources": []})
                if src not in rec["sources"]:
                    rec["sources"].append(src)

            for u, a in self.exact(d["text_lex"], d.get("skill_text", ""), d["text_clean"]).items():
                add(u, a, "esco_exact")
            for u, a in self.fuzzy(d.get("skill_text", ""), set(found)).items():
                add(u, a, "esco_fuzzy")
            for u, a in self.link_spans(spans).items():
                add(u, a, "ner" if u.startswith("free:") else "ner_esco")
            results.append(list(found.values()))
        return results
