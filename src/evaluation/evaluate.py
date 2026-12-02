"""Stage 4 CLI: final IR evaluation of all retrieval methods in both directions.

Reads the per-query metric files written by Stage 3 (``reports/stage3/per_query_<dir>_<run>.csv``)
and produces

* ``reports/stage4/ir_results.{csv,md}`` – mean P@5/10, nDCG@5/10, MRR with 95% bootstrap CIs
* ``reports/stage4/significance.csv``     – paired randomisation test of the reference method
  (fine-tuned cross-encoder) against every other method, Holm-corrected per direction & metric
* ``reports/stage4/per_category_ndcg10_<dir>.csv`` – nDCG@10 per query category
* ``reports/stage4/fig_ndcg10.png``, ``fig_per_category_<dir>.png``

Usage:
    python -m src.evaluation.evaluate [--config CFG]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.retrieval.run_retrieval import METHOD_FILE
from src.utils.common import load_df, resolve, setup

DIRECTIONS = {"cv2job": "CV → Job", "job2cv": "Job → CV"}
# Validated categorical palette (fixed order, one slot per method) – see the dataviz reference palette.
METHOD_COLORS = {"tfidf": "#2a78d6", "bm25": "#eb6834", "biencoder": "#1baf7a", "crossencoder": "#eda100",
                 "crossencoder_ft": "#e87ba4"}
METHOD_LABELS = {"tfidf": "TF-IDF", "bm25": "BM25", "biencoder": "Bi-encoder", "crossencoder": "Cross-enc. (off-the-shelf)",
                 "crossencoder_ft": "Cross-enc. (fine-tuned)"}


def load_per_query(cfg: dict, direction: str, methods: list[str]) -> dict[str, pd.DataFrame]:
    d = resolve(cfg["stage3"]["reports_dir"])
    return {m: pd.read_csv(d / f"per_query_{direction}_{METHOD_FILE[m]}.csv", dtype={"query_id": str})
            .set_index("query_id").sort_index() for m in methods}


def bootstrap_ci(x: np.ndarray, n: int, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_permutation(a: np.ndarray, b: np.ndarray, n: int, rng: np.random.Generator) -> float:
    """Two-sided paired randomisation (sign-flip) test on mean(a - b)."""
    diff = a - b
    obs = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (n + 1))


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def query_categories(cfg: dict) -> dict[str, dict[str, str]]:
    cvs = load_df(cfg["paths"]["resumes_clean"])
    jobs = load_df(cfg["paths"]["jobs_aligned"])
    return {"cv2job": dict(zip(cvs.cv_id.astype(str), cvs.category)),
            "job2cv": dict(zip(jobs.job_id.astype(str), jobs.category))}


def plot_overall(table: pd.DataFrame, methods: list[str], path, log) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (dname, label) in zip(axes, DIRECTIONS.items()):
        t = table[(table.direction == dname) & (table.metric == "nDCG@10")].set_index("method").loc[methods]
        x = np.arange(len(methods))
        err = np.vstack([t["mean"] - t.ci_low, t.ci_high - t["mean"]])
        ax.bar(x, t["mean"], width=0.62, color=[METHOD_COLORS[m] for m in methods], edgecolor="white", linewidth=2)
        ax.errorbar(x, t["mean"], yerr=err, fmt="none", ecolor="#52514e", elinewidth=1.2, capsize=3)
        for xi, v in zip(x, t["mean"]):
            ax.text(xi, v + 0.035, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color="#0b0b0b")
        ax.set_xticks(x, [METHOD_LABELS[m].replace(" (", "\n(") for m in methods], fontsize=8.5)
        ax.set_title(label, fontsize=11, color="#0b0b0b")
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("nDCG@10 (mean, 95% CI)")
    axes[0].set_ylim(0, 0.8)
    fig.suptitle("Retrieval quality on proxy qrels", fontsize=12, color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    log.info("Saved %s", path)


def plot_per_category(pc: pd.DataFrame, methods: list[str], title: str, path, log) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # Sequential single-hue blue ramp (steps 100 -> 650 of the reference palette).
    cmap = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"])
    data = pc[methods].to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(pc) + 1.6))
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if data[i, j] > 0.55 else "#0b0b0b")
    ax.set_xticks(range(len(methods)), [METHOD_LABELS[m].replace(" (", "\n(") for m in methods], fontsize=8)
    ax.set_yticks(range(len(pc)), [f"{c} (n={n})" for c, n in zip(pc.index, pc.n_queries)], fontsize=8)
    ax.set_xticks(np.arange(-.5, len(methods)), minor=True)
    ax.set_yticks(np.arange(-.5, len(pc)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="nDCG@10")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    log.info("Saved %s", path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg, log = setup("stage4_evaluate", args.config)
    s4 = cfg["stage4"]
    methods, ref, metrics = s4["methods"], s4["reference_method"], s4["metrics"]
    out = resolve(s4["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["project"]["seed"])
    qcat = query_categories(cfg)

    rows, sig = [], []
    for dname in DIRECTIONS:
        pq = load_per_query(cfg, dname, methods)
        ids = pq[ref].index
        for m in methods:
            assert pq[m].index.equals(ids), f"{dname}/{m}: query sets differ"
        for m in methods:
            for met in metrics:
                rng = np.random.default_rng(seed)
                x = pq[m][met].to_numpy()
                lo, hi = bootstrap_ci(x, int(s4["bootstrap_samples"]), rng)
                rows.append({"direction": dname, "method": m, "metric": met, "n_queries": len(x),
                             "mean": x.mean(), "ci_low": lo, "ci_high": hi})
        for met in metrics:
            others = [m for m in methods if m != ref]
            ps, block = [], []
            for m in others:
                rng = np.random.default_rng(seed)
                a, b = pq[ref][met].to_numpy(), pq[m][met].to_numpy()
                p = paired_permutation(a, b, int(s4["permutation_samples"]), rng)
                ps.append(p)
                block.append({"direction": dname, "metric": met, "method_a": ref, "method_b": m,
                              "mean_a": a.mean(), "mean_b": b.mean(), "diff": a.mean() - b.mean(),
                              "wins": int((a > b).sum()), "ties": int((a == b).sum()), "losses": int((a < b).sum()),
                              "p_value": p})
            for r, pa in zip(block, holm(ps)):
                r["p_holm"] = pa
                r["significant_0.05"] = pa < 0.05
            sig += block

        # per-category nDCG@10
        cats = pd.Series({q: qcat[dname][q] for q in ids})
        pc = pd.DataFrame({m: pq[m]["nDCG@10"].groupby(cats).mean() for m in methods})
        pc["n_queries"] = cats.value_counts()
        pc = pc.sort_values(ref, ascending=False)
        pc.round(4).to_csv(out / f"per_category_ndcg10_{dname}.csv", index_label="category")
        plot_per_category(pc, methods, f"nDCG@10 per query category – {DIRECTIONS[dname]}",
                          out / f"fig_per_category_{dname}.png", log)

    table = pd.DataFrame(rows)
    table.round(4).to_csv(out / "ir_results.csv", index=False)
    sig_df = pd.DataFrame(sig)
    sig_df.round(5).to_csv(out / "significance.csv", index=False)
    plot_overall(table, methods, out / "fig_ndcg10.png", log)

    # ---- markdown ----------------------------------------------------------------
    md = ["# Stage 4 – IR evaluation (proxy qrels)\n",
          "Mean over queries; 95% percentile-bootstrap CI in brackets "
          f"({s4['bootstrap_samples']} resamples, seed {seed}). Best value per direction in **bold**.\n"]
    for dname, label in DIRECTIONS.items():
        t = table[table.direction == dname]
        n = int(t.n_queries.iloc[0])
        best = t.groupby("metric")["mean"].max()
        md += [f"\n## {label} ({n} queries)\n", "| Method | " + " | ".join(metrics) + " |",
               "|---|" + "---|" * len(metrics)]
        for m in methods:
            cells = []
            for met in metrics:
                r = t[(t.method == m) & (t.metric == met)].iloc[0]
                v = f"{r['mean']:.3f}"
                v = f"**{v}**" if np.isclose(r["mean"], best[met]) else v
                cells.append(f"{v} [{r.ci_low:.3f}, {r.ci_high:.3f}]")
            md.append(f"| {METHOD_LABELS[m]} | " + " | ".join(cells) + " |")
    md += ["\n## Significance: fine-tuned cross-encoder vs. each method\n",
           f"Paired two-sided randomisation test ({s4['permutation_samples']} sign flips), Holm-corrected within "
           "each direction × metric. W/T/L = queries where the fine-tuned cross-encoder wins / ties / loses.\n",
           "| Direction | Metric | vs. | Δ mean | W/T/L | p (Holm) |", "|---|---|---|---|---|---|"]
    for r in sig_df[sig_df.metric.isin(["nDCG@10", "MRR"])].itertuples():
        md.append(f"| {DIRECTIONS[r.direction]} | {r.metric} | {METHOD_LABELS[r.method_b]} | {r.diff:+.3f} | "
                  f"{r.wins}/{r.ties}/{r.losses} | {r.p_holm:.4f}{' *' if r.p_holm < 0.05 else ''} |")
    md += ["\n(Full table for all metrics: `significance.csv`.)\n",
           "\n## Per-category nDCG@10\n", "See `per_category_ndcg10_<direction>.csv` and the heatmaps "
           "`fig_per_category_<direction>.png`.\n"]
    for dname, label in DIRECTIONS.items():
        pc = pd.read_csv(out / f"per_category_ndcg10_{dname}.csv", index_col=0)
        md += [f"\n**{label}** – hardest categories for the fine-tuned cross-encoder: " +
               ", ".join(f"{c} ({v:.2f})" for c, v in pc[ref].nsmallest(4).items()) +
               "; easiest: " + ", ".join(f"{c} ({v:.2f})" for c, v in pc[ref].nlargest(4).items()) + "."]
    (out / "ir_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log.info("Wrote %s", out / "ir_results.md")


if __name__ == "__main__":
    main()
