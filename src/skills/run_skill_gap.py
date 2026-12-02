"""Stage 3 CLI: hybrid skill extraction and skill-gap mining for retrieved (CV, job) pairs.

Pairs = top-``pairs_top_n`` jobs per query CV from the re-ranked run
(``stage3.runs_dir/<pairs_direction>_<pairs_run>.parquet``).

Outputs
-------
* ``data/interim/skills/{cv,job}_skills.parquet`` – cached per-document skills
* ``outputs/skill_gap/<direction>_pairs.parquet``  – one row per pair: proxy rel, cross-encoder
  score, coverage, matched / transferable / missing skills (JSON strings)
* ``outputs/skill_gap/<direction>_examples.md``    – readable example cards
* ``reports/stage3/skill_gap_summary.{json,md}``   – coverage vs. relevance, extraction stats,
  most frequent missing skills per CV category

Usage:
    python -m src.skills.run_skill_gap [--config CFG] [--no-ner] [--max-pairs N]
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.retrieval.data import load_directions
from src.skills.esco import load_esco
from src.skills.extractor import SkillEmbedder, SkillExtractor
from src.skills.gap import skill_gap
from src.utils.common import load_df, resolve, save_df, save_json, setup


def cv_doc(r: pd.Series) -> dict[str, str]:
    return {"text_lex": r.text_lex, "text_clean": r.text_clean, "skill_text": r.get("sec_skills", "") or ""}


def job_doc(r: pd.Series) -> dict[str, str]:
    skill_text = "\n".join(x for x in (r.get("sec_skills", ""), r.get("skills_desc", ""), r.get("sec_qualifications", ""))
                           if isinstance(x, str) and x)
    return {"text_lex": r.text_lex, "text_clean": r.text_clean, "skill_text": skill_text}


def cached_extract(kind: str, frame: pd.DataFrame, id_col: str, make_doc, extractor: SkillExtractor,
                   cache_dir, use_ner: bool, log) -> dict[Any, list[dict]]:
    """Extract skills for ``frame`` rows, reusing ``<kind>_skills.parquet`` where possible."""
    path = resolve(cache_dir) / f"{kind}_skills{'' if use_ner else '_noner'}.parquet"
    cache: dict[str, list[dict]] = {}
    if path.exists():
        old = pd.read_parquet(path)
        cache = {str(k): json.loads(v) for k, v in zip(old.doc_id, old.skills)}
    todo = frame[~frame[id_col].astype(str).isin(cache)]
    if len(todo):
        log.info("Extracting skills for %d %s documents (NER=%s) ...", len(todo), kind, use_ner)
        res = extractor.extract_many([make_doc(r) for _, r in todo.iterrows()], use_ner=use_ner)
        for k, v in zip(todo[id_col].astype(str), res):
            cache[k] = v
        save_df(pd.DataFrame({"doc_id": list(cache), "skills": [json.dumps(v) for v in cache.values()]}), path, log)
    return {k: cache[str(k)] for k in frame[id_col].astype(str)}


def filter_free_spans(cv_sk: dict, job_sk: dict, scfg: dict, log) -> tuple[dict, dict]:
    """Keep unlinked NER spans only if they recur, are multi-word/technical and are not credentials.

    Rules: document frequency >= ``free_span_min_df`` across all extracted documents; at least
    two words *or* a technical token (digit / + / #); no match of ``free_span_drop_regex``
    (degrees, diplomas, "x years of experience", generic soft-skill phrases).
    """
    import re
    from collections import Counter

    drop = re.compile(scfg["free_span_drop_regex"])
    df = Counter(sid for v in list(cv_sk.values()) + list(job_sk.values())
                 for sid in {s["id"] for s in v if s["id"].startswith("free:")})

    def ok(sid: str) -> bool:
        txt = sid[5:]
        return (df[sid] >= int(scfg["free_span_min_df"]) and (len(txt.split()) >= 2 or re.search(r"[0-9+#]", txt))
                and not drop.search(txt))

    keep = {sid for sid in df if ok(sid)}
    flt = lambda d: {k: [s for s in v if not s["id"].startswith("free:") or s["id"] in keep] for k, v in d.items()}
    log.info("Free NER spans: kept %d of %d distinct (min_df=%s, multi-word/technical, no credentials)",
             len(keep), len(df), scfg["free_span_min_df"])
    return flt(cv_sk), flt(job_sk)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-ner", action="store_true", help="ESCO matching only (fast)")
    ap.add_argument("--max-pairs", type=int, default=None, help="Limit number of pairs (debugging)")
    args = ap.parse_args(argv)

    cfg, log = setup("stage3_skill_gap", args.config)
    s3, scfg, seed = cfg["stage3"], cfg["stage3"]["skills"], int(cfg["project"]["seed"])
    direction = scfg["pairs_direction"]
    use_ner = not args.no_ner

    run = pd.read_parquet(resolve(s3["runs_dir"]) / f"{direction}_{scfg['pairs_run']}.parquet")
    pairs = run[run["rank"] <= int(scfg["pairs_top_n"])].copy()
    if args.max_pairs:
        pairs = pairs.head(args.max_pairs)
    d = load_directions(cfg, [direction])[direction]
    cv_key, job_key = ("query_id", "doc_id") if direction == "cv2job" else ("doc_id", "query_id")
    pairs["rel"] = [int(d.rel(q, np.array([doc]))[0]) for q, doc in zip(pairs.query_id, pairs.doc_id)]
    log.info("%d pairs from %s (top-%s)", len(pairs), direction, scfg["pairs_top_n"])

    esco = load_esco(resolve(cfg["paths"]["esco_dir"]), log)
    embedder = SkillEmbedder(esco, scfg["embedding_model"], scfg["cache_dir"], log)
    extractor = SkillExtractor(esco, scfg, embedder, log)

    cvs = load_df(cfg["paths"]["resumes_clean"])
    cvs["cv_id"] = cvs.cv_id.astype(str)
    jobs = load_df(cfg["paths"]["jobs_aligned"])
    sample = pd.concat([
        cvs.text_lex.sample(min(len(cvs), int(scfg["doc_freq_sample"]) // 2), random_state=seed),
        jobs.text_lex.sample(int(scfg["doc_freq_sample"]) // 2, random_state=seed),
    ])
    extractor.drop_generic_aliases(sample)

    need_cv = cvs[cvs.cv_id.isin(pairs[cv_key].astype(str))]
    need_job = jobs[jobs.job_id.isin(pairs[job_key].astype("int64"))]
    cv_sk = cached_extract("cv", need_cv, "cv_id", cv_doc, extractor, scfg["cache_dir"], use_ner, log)
    job_sk = cached_extract("job", need_job, "job_id", job_doc, extractor, scfg["cache_dir"], use_ner, log)
    cv_sk, job_sk = filter_free_spans(cv_sk, job_sk, scfg, log)

    rows = []
    cat = cvs.set_index("cv_id").category.to_dict()
    job_cat = jobs.set_index("job_id").category.to_dict()
    title = jobs.set_index("job_id").title_raw.to_dict()
    for p in pairs.itertuples(index=False):
        cv_id, job_id = str(getattr(p, cv_key)), int(getattr(p, job_key))
        g = skill_gap(cv_sk[cv_id], job_sk[str(job_id)], esco, embedder, scfg)
        rows.append({"cv_id": cv_id, "job_id": job_id, "cv_category": cat[cv_id], "job_category": job_cat[job_id],
                     "job_title": title[job_id], "rank": p.rank, "ce_score": float(p.score), "rel": p.rel,
                     "coverage": g["coverage"], "n_job_skills": g["n_job_skills"], "n_cv_skills": g["n_cv_skills"],
                     "n_matched": len(g["matched"]), "n_transferable": len(g["transferable"]),
                     "n_missing": len(g["missing"]), "matched": json.dumps(g["matched"]),
                     "transferable": json.dumps(g["transferable"]), "missing": json.dumps(g["missing"]),
                     "other_matched": json.dumps(g["other_matched"]), "other_missing": json.dumps(g["other_missing"])})
    res = pd.DataFrame(rows)
    out = resolve(scfg["out_dir"])
    save_df(res, out / f"{direction}_pairs.parquet", log)

    # ---- summary -----------------------------------------------------------------
    valid = res.dropna(subset=["coverage"])
    all_sk = [s for v in list(cv_sk.values()) + list(job_sk.values()) for s in v]
    src_counts = pd.Series([src for s in all_sk for src in s["sources"]]).value_counts().to_dict()
    transversal = set(esco.skills.label[esco.skills.reuse_level == "transversal"])
    top_missing = (valid.assign(m=valid.missing.map(json.loads)).explode("m").dropna(subset=["m"])
                   .loc[lambda x: ~x.m.isin(transversal)]          # domain skills only (no soft skills)
                   .groupby("cv_category").m.agg(lambda s: s.value_counts().head(8).index.tolist()).to_dict())
    summary = {
        "n_pairs": len(res), "ner": use_ner,
        "mean_coverage": round(float(valid.coverage.mean()), 4),
        "coverage_by_rel": valid.groupby("rel").coverage.mean().round(4).to_dict(),
        "spearman_coverage_vs_rel": round(float(spearmanr(valid.coverage, valid.rel).statistic), 4),
        "spearman_coverage_vs_ce_score": round(float(spearmanr(valid.coverage, valid.ce_score).statistic), 4),
        "mean_skills_per_cv": round(float(np.mean([len(v) for v in cv_sk.values()])), 1),
        "mean_skills_per_job": round(float(np.mean([len(v) for v in job_sk.values()])), 1),
        "extraction_source_counts": src_counts,
        "mean_matched_transferable_missing": valid[["n_matched", "n_transferable", "n_missing"]].mean().round(2).to_dict(),
        "top_missing_skills_by_cv_category": top_missing,
    }
    save_json(summary, resolve(s3["reports_dir"]) / "skill_gap_summary.json")

    ex = res.sort_values("coverage", ascending=False)
    cards = ["# Skill-gap examples\n"]
    for _, r in pd.concat([ex.head(3), ex.iloc[len(ex) // 2 : len(ex) // 2 + 2], ex.dropna().tail(3)]).iterrows():
        tr = json.loads(r.transferable)
        cards += [f"## CV {r.cv_id} ({r.cv_category}) -> {r.job_title} [{r.job_category}]",
                  f"rank {r['rank']}, proxy rel {r.rel}, coverage **{r.coverage}**", "",
                  f"* **Matched** ({r.n_matched}): {', '.join(json.loads(r.matched)[:15])}",
                  f"* **Transferable** ({r.n_transferable}): " + "; ".join(f"{t['skill']} ← {t['via']}" for t in tr[:10]),
                  f"* **Missing** ({r.n_missing}): {', '.join(json.loads(r.missing)[:15])}",
                  f"* Other requirements (unlinked NER spans) missing: {', '.join(json.loads(r.other_missing)[:10])}", ""]
    (out / f"{direction}_examples.md").write_text("\n".join(cards), encoding="utf-8")
    (resolve(s3["reports_dir"]) / "skill_gap_summary.md").write_text(
        "# Stage 3 – skill-gap summary\n\n```json\n" + json.dumps(summary, indent=2, ensure_ascii=False) + "\n```\n",
        encoding="utf-8")
    log.info("Summary: %s", {k: v for k, v in summary.items() if k != "top_missing_skills_by_cv_category"})


if __name__ == "__main__":
    main()
