"""Stage 4 CLI: automated error analysis of the retrieval runs.

Every top-``k`` result of every method/direction is labelled with the proxy grade and,
for errors, with one or more failure types:

1. **Role-granularity confusion** – the system retrieved a *neighbouring* role instead of the
   exact one:
   * ``adjacent_role``   – rel = 1 because the document's category is only adjacent/secondary
     to the query's (e.g. ACCOUNTANT CV → financial-analyst job): partial credit, lost nDCG gain;
   * ``sibling_domain``  – rel = 0 but both categories belong to the same occupational family
     (e.g. DESIGNER ↔ APPAREL ↔ ARTS);
   * ``same_role_head``  – rel = 0 but both titles share the same generic role noun
     (manager, assistant, specialist, …) in different domains (Sales Manager → Restaurant Manager).
2. **Lexical/synonym mismatch**
   * ``lexical_false_friend`` – rel = 0 although the query–document TF-IDF cosine is at least the
     median cosine of true (rel = 2) matches: surface overlap without the same occupation;
   * *vocabulary-gap misses* (separate table) – exact matches that the fine-tuned cross-encoder ranks
     in its top-k but BM25 does not retrieve in its top-``vocab_gap_depth``; we measure their term
     overlap and count explicit synonym/acronym gaps (ML ↔ machine learning, lawyer ↔ attorney, …).
3. **Seniority mismatch** – |seniority(query) − seniority(document)| ≥ ``seniority_gap`` levels on the
   ordinal scale intern < entry < mid < senior < lead < director < executive. The proxy qrels ignore
   seniority, so we report it for *relevant* results too ("hidden" errors), against a random baseline
   of relevant documents.

Remaining false positives are ``unexplained`` (typically noisy category labels).

Outputs (``reports/stage4/``): ``error_composition.{csv,md}``, ``error_fp_types.csv``,
``error_confusions_<dir>.csv``, ``error_seniority.csv``, ``error_vocab_gap.csv``,
``error_failed_queries.csv``, ``error_examples.md``, ``error_analysis.md``, ``fig_error_composition.png``,
and the labelled results ``outputs/error_analysis/top_results_labelled.parquet``.

Usage:
    python -m src.evaluation.error_analysis [--config CFG]
"""

from __future__ import annotations

import argparse
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.data_prep.taxonomy_alignment import ADJACENT_CATEGORIES
from src.evaluation.evaluate import DIRECTIONS, METHOD_COLORS, METHOD_LABELS
from src.retrieval.run_retrieval import METHOD_FILE
from src.utils.common import load_df, resolve, save_df, setup
from src.utils.seniority import SENIORITY_LEVELS
from src.utils.text import ACRONYMS

# Coarse occupational families (one level above the 24 CV categories).
FAMILIES: dict[str, list[str]] = {
    "finance": ["ACCOUNTANT", "FINANCE", "BANKING"],
    "business": ["SALES", "BUSINESS-DEVELOPMENT", "BPO", "CONSULTANT", "PUBLIC-RELATIONS", "HR"],
    "creative": ["DESIGNER", "ARTS", "DIGITAL-MEDIA", "APPAREL"],
    "technical": ["INFORMATION-TECHNOLOGY", "ENGINEERING", "CONSTRUCTION", "AUTOMOBILE", "AVIATION"],
    "care_education": ["HEALTHCARE", "FITNESS", "TEACHER"],
    "food": ["CHEF"], "agriculture": ["AGRICULTURE"], "legal": ["ADVOCATE"],
}
FAMILY_OF = {c: f for f, cs in FAMILIES.items() for c in cs}

ROLE_HEADS = ["manager", "assistant", "specialist", "coordinator", "analyst", "representative", "director",
              "associate", "consultant", "administrator", "technician", "officer", "supervisor", "engineer",
              "clerk", "agent", "advisor", "executive", "instructor", "lead", "generalist", "intern"]
_HEAD_RX = re.compile(r"\b(" + "|".join(ROLE_HEADS) + r")s?\b", re.IGNORECASE)

# Synonym / acronym groups for the vocabulary-gap analysis (ambiguous acronyms removed).
_AMBIGUOUS = {"cv", "sem", "dl", "pr", "bi", "ui"}
SYNONYM_GROUPS: list[list[str]] = [[a, e] for a, e in ACRONYMS.items() if a not in _AMBIGUOUS] + [
    ["lawyer", "attorney", "counsel"], ["cook", "chef"], ["physician", "doctor"],
    ["teacher", "educator", "instructor", "tutor"], ["trainer", "coach"], ["recruiter", "talent acquisition"],
    ["bookkeeper", "accounting clerk"], ["mechanic", "automotive technician", "auto technician"],
    ["call center", "contact center"], ["customer service representative", "csr"],
    ["developer", "programmer", "software engineer"], ["paralegal", "legal assistant"],
    ["human resources", "personnel"], ["salesperson", "sales representative", "sales associate"],
    ["graphic designer", "visual designer"], ["farm", "ranch"], ["nurse", "rn", "lpn"],
    ["advocate", "attorney"], ["help desk", "service desk"], ["javascript", "js"],
    ["kubernetes", "k8s"], ["postgresql", "postgres"], ["microsoft excel", "ms excel"],
]
_SYN_RX = [[(f, re.compile(r"\b" + re.escape(f) + r"\b")) for f in g] for g in SYNONYM_GROUPS]


def role_head(title: str) -> str | None:
    m = _HEAD_RX.findall(str(title).lower())
    return m[-1].lower() if m else None          # last head noun = the role (e.g. "sales *manager*")


def synonym_gaps(q: str, d: str) -> list[str]:
    """Synonym/acronym pairs where the query uses one form and the document only another."""
    out = []
    for group in _SYN_RX:
        in_q = {f for f, rx in group if rx.search(q)}
        in_d = {f for f, rx in group if rx.search(d)}
        if in_q and in_d and not (in_q & in_d):
            out.append(f"{sorted(in_q)[0]} ↔ {sorted(in_d)[0]}")
    return out


class Lexical:
    """TF-IDF space over all CVs and aligned jobs for query–document cosine and shared terms."""

    def __init__(self, cvs: pd.DataFrame, jobs: pd.DataFrame, log):
        keys = [("cv", k) for k in cvs.cv_id] + [("job", k) for k in jobs.job_id.astype(str)]
        texts = cvs.text_lex.tolist() + jobs.text_lex.tolist()
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.5,
                                   token_pattern=r"(?u)\b[a-z][a-z0-9+#]{1,}\b", dtype=np.float32)
        self.X = normalize(self.vec.fit_transform(texts)).tocsr()
        self.row = {k: i for i, k in enumerate(keys)}
        self.vocab = np.array(self.vec.get_feature_names_out())
        log.info("Lexical space: %d docs x %d terms", *self.X.shape)

    def _rows(self, kinds, ids):
        return np.array([self.row[(k, str(i))] for k, i in zip(kinds, ids)])

    def cosine(self, qk, qi, dk, di) -> np.ndarray:
        A, B = self.X[self._rows(qk, qi)], self.X[self._rows(dk, di)]
        return np.asarray(A.multiply(B).sum(axis=1)).ravel()

    def term_recall(self, qk, qi, dk, di) -> np.ndarray:
        """Share of the query's distinct terms that also occur in the document."""
        A, B = self.X[self._rows(qk, qi)], self.X[self._rows(dk, di)]
        A.data[:] = 1
        B = B.copy()
        B.data[:] = 1
        return np.asarray(A.multiply(B).sum(axis=1)).ravel() / np.maximum(A.getnnz(axis=1), 1)

    def shared_terms(self, qk, qi, dk, di, n: int = 6) -> str:
        p = self.X[self.row[(qk, str(qi))]].multiply(self.X[self.row[(dk, str(di))]]).tocoo()
        top = p.col[np.argsort(-p.data)[:n]]
        return ", ".join(self.vocab[top])


def load_top(cfg: dict, direction: str, method: str, k: int) -> pd.DataFrame:
    run = pd.read_parquet(resolve(cfg["stage3"]["runs_dir"]) / f"{direction}_{METHOD_FILE[method]}.parquet")
    run = run[run["rank"] <= k][["query_id", "doc_id", "rank"]].copy()
    run["query_id"], run["doc_id"] = run.query_id.astype(str), run.doc_id.astype(str)
    run["method"] = method
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg, log = setup("stage4_errors", args.config)
    s4, e = cfg["stage4"], cfg["stage4"]["errors"]
    methods, ref, k = s4["methods"], s4["reference_method"], int(e["top_k"])
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    out = resolve(s4["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)

    cvs = load_df(cfg["paths"]["resumes_clean"])
    cvs["cv_id"] = cvs.cv_id.astype(str)
    jobs = load_df(cfg["paths"]["jobs_aligned"])
    jobs["jid"] = jobs.job_id.astype(str)
    qrels = load_df(cfg["paths"]["category_qrels"])
    R = {(str(j), c): int(r) for j, c, r in zip(qrels.job_id, qrels.cv_category, qrels.rel)}
    cv_meta = cvs.set_index("cv_id")[["category", "cv_title", "seniority", "split"]]
    job_meta = jobs.set_index("jid")[["category", "title_raw", "seniority", "secondary_category"]]
    lex = Lexical(cvs, jobs, log)

    # ---- label every top-k result ----------------------------------------------------
    frames = []
    for dname in DIRECTIONS:
        q_is_cv = dname == "cv2job"
        for m in methods:
            t = load_top(cfg, dname, m, k)
            cvid = t.query_id if q_is_cv else t.doc_id
            jid = t.doc_id if q_is_cv else t.query_id
            t["direction"] = dname
            t["cv_category"] = cv_meta.category.reindex(cvid).to_numpy()
            t["job_category"] = job_meta.category.reindex(jid).to_numpy()
            t["cv_title"] = cv_meta.cv_title.reindex(cvid).to_numpy()
            t["job_title"] = job_meta.title_raw.reindex(jid).to_numpy()
            t["cv_seniority"] = cv_meta.seniority.reindex(cvid).to_numpy()
            t["job_seniority"] = job_meta.seniority.reindex(jid).to_numpy()
            t["rel"] = [R.get((j, c), 0) for j, c in zip(jid, t.cv_category)]
            qk, dk = ("cv", "job") if q_is_cv else ("job", "cv")
            t["cosine"] = lex.cosine([qk] * len(t), t.query_id, [dk] * len(t), t.doc_id)
            frames.append(t)
    res = pd.concat(frames, ignore_index=True)
    lv = SENIORITY_LEVELS
    res["seniority_gap"] = res.job_seniority.map(lv) - res.cv_seniority.map(lv)   # >0: job more senior than CV
    res["q_category"] = np.where(res.direction == "cv2job", res.cv_category, res.job_category)
    res["d_category"] = np.where(res.direction == "cv2job", res.job_category, res.cv_category)
    res["q_title"] = np.where(res.direction == "cv2job", res.cv_title, res.job_title)
    res["d_title"] = np.where(res.direction == "cv2job", res.job_title, res.cv_title)

    # lexical threshold = quantile of cosine among exact (rel=2) matches, per direction × method
    thr = (res[res.rel == 2].groupby(["direction", "method"]).cosine.quantile(float(e["lexical_quantile"])))
    res["lex_thr"] = [thr.get((d, m), np.inf) for d, m in zip(res.direction, res.method)]

    fp = res.rel == 0
    same_cat = res.cv_category == res.job_category
    heads_q, heads_d = res.q_title.map(role_head), res.d_title.map(role_head)
    res["adjacent_role"] = (res.rel == 1) & ~same_cat
    res["sibling_domain"] = fp & (res.cv_category.map(FAMILY_OF) == res.job_category.map(FAMILY_OF))
    res["same_role_head"] = fp & heads_q.notna() & (heads_q == heads_d)
    res["lexical_false_friend"] = fp & (res.cosine >= res.lex_thr)
    res["seniority_mismatch"] = res.seniority_gap.abs() >= int(e["seniority_gap"])
    res["granularity"] = res.sibling_domain | res.same_role_head
    res["unexplained"] = fp & ~res.granularity & ~res.lexical_false_friend & ~res.seniority_mismatch

    def primary(r) -> str:
        if r.rel == 2:
            return "exact (rel 2)"
        if r.rel == 1:
            return "adjacent role (rel 1)" if r.adjacent_role else "exact, weak alignment (rel 1)"
        if r.granularity:
            return "FP: role granularity"
        if r.lexical_false_friend:
            return "FP: lexical false friend"
        if r.seniority_mismatch:
            return "FP: seniority only"
        return "FP: unexplained"
    res["outcome"] = res.apply(primary, axis=1)
    save_df(res.drop(columns="lex_thr"), resolve("outputs/error_analysis/top_results_labelled.parquet"), log)

    # ---- 1. composition of the top-k ---------------------------------------------------
    order = ["exact (rel 2)", "exact, weak alignment (rel 1)", "adjacent role (rel 1)", "FP: role granularity",
             "FP: lexical false friend", "FP: seniority only", "FP: unexplained"]
    comp = (res.groupby(["direction", "method"]).outcome.value_counts(normalize=True).unstack(fill_value=0)
            .reindex(columns=order, fill_value=0))
    comp["seniority mismatch (all results)"] = res.groupby(["direction", "method"]).seniority_mismatch.mean()
    comp = comp.reindex(pd.MultiIndex.from_product([list(DIRECTIONS), methods]))
    comp.round(4).to_csv(out / "error_composition.csv")

    # ---- 2. multi-label FP type rates --------------------------------------------------
    tags = ["sibling_domain", "same_role_head", "lexical_false_friend", "seniority_mismatch", "unexplained"]
    fps = res[fp]
    fp_types = fps.groupby(["direction", "method"])[tags].mean()
    fp_types.insert(0, "n_fp", fps.groupby(["direction", "method"]).size())
    fp_types.insert(1, "fp_rate", (res.rel == 0).groupby([res.direction, res.method]).mean())
    fp_types = fp_types.reindex(pd.MultiIndex.from_product([list(DIRECTIONS), methods]))
    fp_types.round(4).to_csv(out / "error_fp_types.csv")

    # ---- 3. most frequent confusions (reference method) --------------------------------
    conf_md = []
    for dname in DIRECTIONS:
        f = res[(res.direction == dname) & (res.method == ref) & (res.rel == 0)]
        c = (f.groupby(["q_category", "d_category"]).size().rename("n").reset_index()
             .sort_values("n", ascending=False))
        c["share_of_fp"] = (c.n / len(f)).round(4)
        c["same_family"] = c.q_category.map(FAMILY_OF) == c.d_category.map(FAMILY_OF)
        c.to_csv(out / f"error_confusions_{dname}.csv", index=False)
        conf_md.append((dname, c.head(8)))

    # ---- 4. seniority: methods vs. random relevant baseline ----------------------------
    sen_rows = []
    gap_thr = int(e["seniority_gap"])
    jobs_k = jobs[jobs.keep] if "keep" in jobs else jobs
    for dname in DIRECTIONS:
        sub = res[(res.direction == dname) & (res.rel > 0)]
        for m in methods:
            s = sub[sub.method == m].dropna(subset=["seniority_gap"])
            sen_rows.append({"direction": dname, "method": m, "n_relevant_results": len(s),
                             "mismatch_rate": (s.seniority_gap.abs() >= gap_thr).mean(),
                             "mean_abs_gap": s.seniority_gap.abs().mean(),
                             "job_more_senior": (s.seniority_gap >= gap_thr).mean(),
                             "job_more_junior": (s.seniority_gap <= -gap_thr).mean()})
        # baseline: 50 random relevant documents per query
        gaps = []
        qids = res[(res.direction == dname) & (res.method == ref)].query_id.unique()
        if dname == "cv2job":
            rel_jobs = qrels[qrels.rel > 0].groupby("cv_category").job_id.apply(lambda s: s.astype(str).to_numpy())
            jl = jobs_k.set_index("jid").seniority.map(lv)
            for q in qids:
                pool = rel_jobs[cv_meta.category[q]]
                pick = rng.choice(pool, size=min(50, len(pool)), replace=False)
                gaps.append(jl.reindex(pick).to_numpy() - lv[cv_meta.seniority[q]])
        else:
            corpus = cvs[cvs.split.isin(cfg["stage3"]["job2cv"]["corpus_splits"])]
            by_cat = corpus.groupby("category").seniority.apply(lambda s: s.map(lv).to_numpy())
            jr = qrels[qrels.rel > 0].groupby("job_id").cv_category.apply(list)
            jr.index = jr.index.astype(str)
            for q in qids:
                pool = np.concatenate([by_cat[c] for c in jr.get(q, []) if c in by_cat] or [np.array([])])
                if pool.size:
                    pick = rng.choice(pool, size=min(50, pool.size), replace=False)
                    gaps.append(lv[job_meta.seniority[q]] - pick)      # same sign convention: job - CV
        g = np.concatenate(gaps)
        g = g[~np.isnan(g)]
        sen_rows.append({"direction": dname, "method": "random relevant (baseline)", "n_relevant_results": len(g),
                         "mismatch_rate": (np.abs(g) >= gap_thr).mean(), "mean_abs_gap": np.abs(g).mean(),
                         "job_more_senior": (g >= gap_thr).mean(), "job_more_junior": (g <= -gap_thr).mean()})
    sen = pd.DataFrame(sen_rows)
    sen.round(4).to_csv(out / "error_seniority.csv", index=False)

    # ---- 5. vocabulary-gap misses: exact matches found by the reference but not by BM25 ----
    depth = int(e["vocab_gap_depth"])
    vg_rows, vg_examples = [], []
    text_of = {("cv", i): t for i, t in zip(cvs.cv_id, cvs.text_lex)}
    text_of.update({("job", i): t for i, t in zip(jobs.jid, jobs.text_lex)})
    for dname in DIRECTIONS:
        qk, dk = ("cv", "job") if dname == "cv2job" else ("job", "cv")
        bm = load_top(cfg, dname, "bm25", depth)
        bm_set = set(zip(bm.query_id, bm.doc_id))
        bm10 = set(zip(bm[bm["rank"] <= k].query_id, bm[bm["rank"] <= k].doc_id))
        exact = res[(res.direction == dname) & (res.method == ref) & (res.rel == 2)].copy()
        exact["group"] = ["vocab-gap miss (not in BM25 top-%d)" % depth if (q, d) not in bm_set
                          else ("found by BM25 top-%d" % k if (q, d) in bm10 else "BM25 rank %d-%d" % (k + 1, depth))
                          for q, d in zip(exact.query_id, exact.doc_id)]
        exact["term_recall"] = lex.term_recall([qk] * len(exact), exact.query_id, [dk] * len(exact), exact.doc_id)
        exact["syn_gaps"] = [synonym_gaps(text_of[(qk, q)], text_of[(dk, d)])
                             for q, d in zip(exact.query_id, exact.doc_id)]
        for gname, g in exact.groupby("group"):
            vg_rows.append({"direction": dname, "group": gname, "n_pairs": len(g),
                            "share_of_exact_hits": len(g) / len(exact),
                            "mean_cosine": g.cosine.mean(), "mean_term_recall": g.term_recall.mean(),
                            "with_synonym_gap": g.syn_gaps.map(bool).mean(),
                            "top_synonym_gaps": "; ".join(f"{s} ({n})" for s, n in
                                                         Counter(x for v in g.syn_gaps for x in v).most_common(6))})
        miss = exact[exact.group.str.startswith("vocab-gap")]
        miss = miss[miss.syn_gaps.map(bool)].sort_values("cosine")
        vg_examples += [(dname, r) for _, r in miss.head(2).iterrows()]
    vg = pd.DataFrame(vg_rows)
    vg.round(4).to_csv(out / "error_vocab_gap.csv", index=False)

    # ---- 6. failed queries (reference method) ------------------------------------------
    fq_rows = []
    for dname in DIRECTIONS:
        pq = pd.read_csv(resolve(cfg["stage3"]["reports_dir"]) / f"per_query_{dname}_{METHOD_FILE[ref]}.csv",
                         dtype={"query_id": str})
        low = set(pq[pq["nDCG@10"] < float(e["low_ndcg"])].query_id)
        r = res[(res.direction == dname) & (res.method == ref)]
        r = r.assign(failed=r.query_id.isin(low))
        for cat, g in r.groupby("q_category"):
            f = g[g.failed & (g.rel == 0)]
            fq_rows.append({"direction": dname, "category": cat, "n_queries": g.query_id.nunique(),
                            "failed_queries": g[g.failed].query_id.nunique(),
                            "failed_share": g[g.failed].query_id.nunique() / g.query_id.nunique(),
                            "fp_granularity": f.granularity.mean() if len(f) else np.nan,
                            "fp_lexical": f.lexical_false_friend.mean() if len(f) else np.nan,
                            "fp_seniority": f.seniority_mismatch.mean() if len(f) else np.nan,
                            "top_wrong_categories": ", ".join(f.d_category.value_counts().head(3).index)})
    fq = pd.DataFrame(fq_rows).sort_values(["direction", "failed_share"], ascending=[True, False])
    fq.round(4).to_csv(out / "error_failed_queries.csv", index=False)

    # ---- example cards ----------------------------------------------------------------
    n_ex = int(e["n_examples"])
    cards = ["# Stage 4 – error examples (fine-tuned cross-encoder, top-10)\n"]
    r_ref = res[res.method == ref]
    for title, mask in [("Role granularity – adjacent role ranked as a top match (rel 1)", r_ref.adjacent_role & (r_ref["rank"] <= 3)),
                        ("Role granularity – same generic role, different domain (rel 0)", r_ref.same_role_head),
                        ("Role granularity – sibling domain (rel 0)", r_ref.sibling_domain),
                        ("Lexical false friend (rel 0, high term overlap)", r_ref.lexical_false_friend & ~r_ref.granularity),
                        ("Seniority mismatch on a relevant result", r_ref.seniority_mismatch & (r_ref.rel > 0) & (r_ref["rank"] <= 3))]:
        cards.append(f"\n## {title}\n")
        sel = r_ref[mask]
        sel = sel.sample(min(n_ex, len(sel)), random_state=int(cfg["project"]["seed"])) if len(sel) else sel
        for _, r in sel.iterrows():
            qk, dk = ("cv", "job") if r.direction == "cv2job" else ("job", "cv")
            cards.append(f"* **{DIRECTIONS[r.direction]}**, rank {r['rank']}: query *{r.q_title}* [{r.q_category}] → "
                         f"*{r.d_title}* [{r.d_category}] — rel {r.rel}, cosine {r.cosine:.2f}, seniority "
                         f"CV {r.cv_seniority} / job {r.job_seniority}; shared terms: "
                         f"{lex.shared_terms(qk, r.query_id, dk, r.doc_id)}")
    cards.append("\n## Vocabulary-gap misses (exact matches BM25 did not retrieve; synonym/acronym gap detected)\n")
    for dname, r in vg_examples:
        cards.append(f"* **{DIRECTIONS[dname]}**: *{r.q_title}* [{r.q_category}] → *{r.d_title}* [{r.d_category}] — "
                     f"cosine {r.cosine:.2f}, term recall {r.term_recall:.2f}, gaps: {', '.join(r.syn_gaps)}")
    (out / "error_examples.md").write_text("\n".join(cards) + "\n", encoding="utf-8")

    plot_composition(comp, methods, out / "fig_error_composition.png", log)
    write_report(out, comp, fp_types, conf_md, sen, vg, fq, cfg, ref, k)
    log.info("Stage 4 error analysis done -> %s", out)


def plot_composition(comp: pd.DataFrame, methods: list[str], path, log) -> None:
    import matplotlib.pyplot as plt

    cols = ["exact (rel 2)", "exact, weak alignment (rel 1)", "adjacent role (rel 1)", "FP: role granularity",
            "FP: lexical false friend", "FP: seniority only", "FP: unexplained"]
    # relevant outcomes: blue ramp; errors: distinct categorical hues in fixed order
    colors = ["#256abf", "#6da7ec", "#b7d3f6", "#eb6834", "#eda100", "#6250d6", "#a3a29c"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (dname, label) in zip(axes, DIRECTIONS.items()):
        c = comp.loc[dname].loc[methods, cols]
        left = np.zeros(len(methods))
        y = np.arange(len(methods))
        for col, colr in zip(cols, colors):
            ax.barh(y, c[col], left=left, color=colr, edgecolor="white", linewidth=2, height=0.62, label=col)
            for yi, l, v in zip(y, left, c[col]):
                if v >= 0.07:
                    ax.text(l + v / 2, yi, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                            color="white" if col in ("exact (rel 2)", "FP: role granularity", "FP: seniority only") else "#0b0b0b")
            left += c[col].to_numpy()
        ax.set_yticks(y, [METHOD_LABELS[m] for m in methods], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(f"{label} – top-10 results", fontsize=11)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    log.info("Saved %s", path)


def write_report(out, comp, fp_types, conf_md, sen, vg, fq, cfg, ref, k) -> None:
    e = cfg["stage4"]["errors"]
    pct = lambda x: f"{x:.1%}" if pd.notna(x) else "–"
    md = ["# Stage 4 – automated error analysis\n",
          f"All top-{k} results of every method are labelled with their proxy grade and failure type "
          "(definitions in `src/evaluation/error_analysis.py`). Reference system: fine-tuned cross-encoder.\n",
          "![composition](fig_error_composition.png)\n",
          "## 1. What fills the top-10?\n",
          "| Direction | Method | exact | exact-weak | adjacent role | FP granularity | FP lexical | FP seniority-only | FP unexplained | seniority mismatch (all) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for (d, m), r in comp.iterrows():
        md.append(f"| {DIRECTIONS[d]} | {METHOD_LABELS[m]} | " + " | ".join(pct(v) for v in r.to_numpy()) + " |")
    md += ["\nPrimary label priority for false positives: granularity → lexical → seniority → unexplained.\n",
           "## 2. False-positive failure types (multi-label)\n",
           "Share of false positives (rel 0) carrying each tag; a result can carry several.\n",
           "| Direction | Method | FP rate | sibling domain | same role head | lexical false friend | seniority mismatch | unexplained |",
           "|---|---|---|---|---|---|---|---|"]
    for (d, m), r in fp_types.iterrows():
        md.append(f"| {DIRECTIONS[d]} | {METHOD_LABELS[m]} | {pct(r.fp_rate)} | {pct(r.sibling_domain)} | "
                  f"{pct(r.same_role_head)} | {pct(r.lexical_false_friend)} | {pct(r.seniority_mismatch)} | {pct(r.unexplained)} |")
    md.append("\n## 3. Most frequent category confusions (fine-tuned cross-encoder, rel 0)\n")
    for d, c in conf_md:
        md += [f"**{DIRECTIONS[d]}**\n", "| Query category | Retrieved category | n | share of FPs | same family |",
               "|---|---|---|---|---|"]
        md += [f"| {r.q_category} | {r.d_category} | {r.n} | {pct(r.share_of_fp)} | {'yes' if r.same_family else 'no'} |"
               for r in c.itertuples()]
        md.append("")
    md += [f"## 4. Seniority mismatch among *relevant* results (|gap| ≥ {e['seniority_gap']} levels)\n",
           "The proxy qrels ignore seniority, so these are errors the IR metrics cannot see. Baseline: 50 random "
           "relevant documents per query.\n",
           "| Direction | Method | relevant results | mismatch | mean abs. gap | job more senior | job more junior |",
           "|---|---|---|---|---|---|---|"]
    for r in sen.itertuples():
        md.append(f"| {DIRECTIONS[r.direction]} | {METHOD_LABELS.get(r.method, r.method)} | {r.n_relevant_results} | "
                  f"{pct(r.mismatch_rate)} | {r.mean_abs_gap:.2f} | {pct(r.job_more_senior)} | {pct(r.job_more_junior)} |")
    md += [f"\n## 5. Lexical/synonym mismatch: exact matches in the fine-tuned cross-encoder's top-{k}, by BM25 rank\n",
           "| Direction | Group | pairs | share | mean cosine | mean term recall | with synonym/acronym gap | most frequent gaps |",
           "|---|---|---|---|---|---|---|---|"]
    for r in vg.itertuples():
        md.append(f"| {DIRECTIONS[r.direction]} | {r.group} | {r.n_pairs} | {pct(r.share_of_exact_hits)} | {r.mean_cosine:.3f} | "
                  f"{r.mean_term_recall:.3f} | {pct(r.with_synonym_gap)} | {r.top_synonym_gaps} |")
    md += [f"\n## 6. Failed queries (nDCG@10 < {e['low_ndcg']}, fine-tuned cross-encoder)\n",
           "| Direction | Category | queries | failed | FP granularity | FP lexical | FP seniority | wrong categories retrieved |",
           "|---|---|---|---|---|---|---|---|"]
    for r in fq[fq.failed_share > 0].itertuples():
        md.append(f"| {DIRECTIONS[r.direction]} | {r.category} | {r.n_queries} | {pct(r.failed_share)} | {pct(r.fp_granularity)} | "
                  f"{pct(r.fp_lexical)} | {pct(r.fp_seniority)} | {r.top_wrong_categories} |")
    md.append("\nExample cards: `error_examples.md`.\n")
    (out / "error_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
