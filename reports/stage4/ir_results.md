# Stage 4 – IR evaluation (proxy qrels)

Mean over queries; 95% percentile-bootstrap CI in brackets (2000 resamples, seed 42). Best value per direction in **bold**.


## CV → Job (373 queries)

| Method | P@5 | P@10 | nDCG@5 | nDCG@10 | MRR |
|---|---|---|---|---|---|
| TF-IDF | 0.658 [0.617, 0.699] | 0.651 [0.611, 0.692] | 0.454 [0.419, 0.490] | 0.449 [0.417, 0.486] | 0.721 [0.682, 0.763] |
| BM25 | 0.651 [0.609, 0.697] | 0.651 [0.609, 0.695] | 0.442 [0.407, 0.480] | 0.438 [0.404, 0.475] | 0.718 [0.677, 0.761] |
| Bi-encoder | 0.665 [0.625, 0.704] | 0.656 [0.616, 0.696] | 0.445 [0.410, 0.483] | 0.439 [0.405, 0.476] | 0.727 [0.686, 0.767] |
| Cross-enc. (off-the-shelf) | 0.639 [0.597, 0.680] | 0.639 [0.599, 0.678] | 0.425 [0.389, 0.463] | 0.428 [0.393, 0.464] | 0.692 [0.651, 0.732] |
| Cross-enc. (fine-tuned) | **0.702** [0.661, 0.744] | **0.693** [0.652, 0.735] | **0.531** [0.493, 0.573] | **0.518** [0.480, 0.558] | **0.761** [0.719, 0.802] |

## Job → CV (1008 queries)

| Method | P@5 | P@10 | nDCG@5 | nDCG@10 | MRR |
|---|---|---|---|---|---|
| TF-IDF | 0.450 [0.431, 0.469] | 0.437 [0.420, 0.453] | 0.394 [0.375, 0.413] | 0.383 [0.367, 0.399] | 0.623 [0.599, 0.646] |
| BM25 | 0.537 [0.518, 0.557] | 0.515 [0.497, 0.533] | 0.483 [0.464, 0.502] | 0.463 [0.446, 0.481] | 0.716 [0.695, 0.739] |
| Bi-encoder | 0.635 [0.614, 0.654] | 0.603 [0.585, 0.621] | 0.570 [0.550, 0.590] | 0.545 [0.526, 0.563] | 0.779 [0.757, 0.800] |
| Cross-enc. (off-the-shelf) | 0.592 [0.572, 0.612] | 0.571 [0.554, 0.588] | 0.529 [0.510, 0.548] | 0.510 [0.493, 0.526] | 0.747 [0.726, 0.768] |
| Cross-enc. (fine-tuned) | **0.712** [0.692, 0.730] | **0.672** [0.654, 0.690] | **0.663** [0.643, 0.682] | **0.630** [0.612, 0.648] | **0.836** [0.816, 0.854] |

## Significance: fine-tuned cross-encoder vs. each method

Paired two-sided randomisation test (10000 sign flips), Holm-corrected within each direction × metric. W/T/L = queries where the fine-tuned cross-encoder wins / ties / loses.

| Direction | Metric | vs. | Δ mean | W/T/L | p (Holm) |
|---|---|---|---|---|---|
| CV → Job | nDCG@10 | TF-IDF | +0.069 | 182/90/101 | 0.0004 * |
| CV → Job | nDCG@10 | BM25 | +0.080 | 191/85/97 | 0.0004 * |
| CV → Job | nDCG@10 | Bi-encoder | +0.079 | 185/107/81 | 0.0004 * |
| CV → Job | nDCG@10 | Cross-enc. (off-the-shelf) | +0.091 | 195/101/77 | 0.0004 * |
| CV → Job | MRR | TF-IDF | +0.040 | 61/252/60 | 0.0202 * |
| CV → Job | MRR | BM25 | +0.043 | 66/254/53 | 0.0153 * |
| CV → Job | MRR | Bi-encoder | +0.035 | 48/271/54 | 0.0202 * |
| CV → Job | MRR | Cross-enc. (off-the-shelf) | +0.069 | 68/272/33 | 0.0004 * |
| Job → CV | nDCG@10 | TF-IDF | +0.247 | 807/30/171 | 0.0004 * |
| Job → CV | nDCG@10 | BM25 | +0.167 | 729/41/238 | 0.0004 * |
| Job → CV | nDCG@10 | Bi-encoder | +0.085 | 643/62/303 | 0.0004 * |
| Job → CV | nDCG@10 | Cross-enc. (off-the-shelf) | +0.120 | 705/43/260 | 0.0004 * |
| Job → CV | MRR | TF-IDF | +0.213 | 448/421/139 | 0.0004 * |
| Job → CV | MRR | BM25 | +0.119 | 319/547/142 | 0.0004 * |
| Job → CV | MRR | Bi-encoder | +0.056 | 237/611/160 | 0.0004 * |
| Job → CV | MRR | Cross-enc. (off-the-shelf) | +0.089 | 292/576/140 | 0.0004 * |

(Full table for all metrics: `significance.csv`.)


## Per-category nDCG@10

See `per_category_ndcg10_<direction>.csv` and the heatmaps `fig_per_category_<direction>.png`.


**CV → Job** – hardest categories for the fine-tuned cross-encoder: ADVOCATE (0.09), BPO (0.09), AGRICULTURE (0.13), ARTS (0.17); easiest: HR (0.91), ACCOUNTANT (0.89), INFORMATION-TECHNOLOGY (0.81), CHEF (0.80).

**Job → CV** – hardest categories for the fine-tuned cross-encoder: BPO (0.18), AGRICULTURE (0.23), ADVOCATE (0.24), HEALTHCARE (0.47); easiest: CHEF (0.90), DESIGNER (0.81), ENGINEERING (0.81), FINANCE (0.79).
