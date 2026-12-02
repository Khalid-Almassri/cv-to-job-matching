# Stage 4 – Evaluation and error analysis: summary of findings

Reproduce with:

```
python -m src.evaluation.evaluate          # metric tables, CIs, significance, per-category heatmaps
python -m src.evaluation.error_analysis    # failure-type labelling of every top-10 result
```

Detailed tables: `ir_results.md`, `significance.csv`, `per_category_ndcg10_*.csv`, `error_analysis.md`,
`error_examples.md`. All numbers use the proxy category qrels from Stage 2 (rel ∈ {0, 1, 2}).

## 1. Retrieval quality

![nDCG@10](fig_ndcg10.png)

| Direction | Best first-stage method | nDCG@10 | Fine-tuned cross-encoder | nDCG@10 | MRR |
|---|---|---|---|---|---|
| CV → Job (373 test CVs, 66k jobs) | TF-IDF | 0.449 | **0.518** [0.480, 0.558] | +0.069 | 0.761 |
| Job → CV (1,008 jobs, 745 CVs) | Bi-encoder | 0.545 | **0.630** [0.612, 0.648] | +0.085 | 0.836 |

* The fine-tuned cross-encoder beats **every** other method on **every** metric in both directions.
  The paired randomisation test, Holm-corrected, gives p < 0.05 in all 40 comparisons; for nDCG@10, p ≈ 0.0004.
* The off-the-shelf MS-MARCO cross-encoder is *worse* than its own first stage (−0.011 / −0.035 nDCG@10).
  Web-search relevance does not transfer to CV–job matching without in-domain supervision.
* For CV → Job, the lexical baselines are as good as the bi-encoder: CVs are long and keyword-rich.
  For Job → CV, dense retrieval clearly wins (+0.08 over BM25): short job queries need semantic matching.
* Difficulty depends strongly on the category (heatmaps `fig_per_category_*.png`).
  * HR, ACCOUNTANT, IT and CHEF have nDCG@10 ≥ 0.8.
  * ADVOCATE, BPO, AGRICULTURE and ARTS are below 0.25 for every method.
  * These weak categories are the ones with few, heterogeneous CVs (BPO: 22 CVs in total) or with few matching LinkedIn postings.

## 2. Failure types

![composition](fig_error_composition.png)

The fine-tuned cross-encoder raises the share of *exact* matches in the top-10:

* CV → Job: from 32–34% to 42%.
* Job → CV: from 18–25% to 30%.

It also lowers the false-positive rate:

* CV → Job: from about 35% to 31%.
* Job → CV: from 40–56% to 33%.

What remains wrong is described below.

### 2.1 Role-granularity confusion (the largest error class)

* **Adjacent roles take about 19–21% of the top-10** for every method. These are rel 1 results, such as a diesel-technician posting retrieving an aviation maintenance technician. They earn partial credit but cap nDCG.
  * Fine-tuning reduced this only slightly (CV → Job: 22% → 19%). The model learned the adjacency structure it was trained on.
* **Sibling-domain and same-role-head false positives** make up about 11–13% and 7–9% of false positives respectively (multi-label).
  * The generic role noun dominates the match: *Inside Account Manager* (ARTS CV) → *Sales Account Manager*; *Business Development Manager* → *Finance Manager*.
  * The worst cases are BPO queries (customer-service roles confused with BANKING, BUSINESS-DEVELOPMENT and CONSULTANT) and CONSTRUCTION ↔ AVIATION/ENGINEERING.

### 2.2 Lexical / synonym mismatch

* **Lexical false friends.** These are false positives with as much term overlap as a median true match, and they make up 18–26% of false positives.
  * Example: *In-House Counsel* → healthcare administrator (shared terms: contracts, agreements, laws).
  * Example: *Automobile Service Manager* → customer-service representative (shared terms: vehicle, repair, warranty).
  * ADVOCATE → HEALTHCARE is the single largest confusion (7.8% of CV → Job false positives). Legal-advocacy CVs in LiveCareer are often patient or customer advocates.
* **Vocabulary-gap misses.** 70% of the exact matches the fine-tuned cross-encoder ranks in its CV → Job top-10 are *not* in BM25's top-100. For Job → CV the figure is 21%.
  * These pairs have clearly lower term overlap: cosine 0.13 vs. 0.22, term recall 0.14 vs. 0.19.
  * Only 4–8% of them show an explicit synonym or acronym gap, such as attorney ↔ advocate, cook ↔ chef, human resources ↔ personnel, or CRM ↔ customer relationship management.
  * The lexical gap is therefore mostly *paraphrase-level*: different descriptions of the same work. A synonym dictionary alone would not close it, but a semantic re-ranker does.

### 2.3 Seniority mismatch (invisible to the proxy metrics)

* 39–45% of the *relevant* top-10 results differ by ≥ 2 seniority levels. A random relevant document differs that much 43–44% of the time.
  * No method, including the fine-tuned cross-encoder, models seniority beyond chance. The category-level qrels give it no training signal.
* The gap is asymmetric: in 31–37% of results the job is ≥ 2 levels *more junior* than the CV, against 7–8% where it is more senior.
  * Candidates are mostly matched to roles below their level. This partly reflects the data: LiveCareer CVs are skewed to senior/lead, while LinkedIn postings are mostly entry/mid.
* Seniority is a clear next step: use it as a re-ranking feature or filter, or add a graded seniority penalty to the qrels.

### 2.4 Unexplained false positives

* 9–23% of top-10 results are false positives with no lexical, granularity or seniority explanation. On inspection, many come from proxy-label noise:
  * multi-role CVs (e.g. a CONSULTANT CV whose experience is retail sales);
  * generic postings whose category was assigned with weak alignment confidence.
* This is an upper bound on how much of the measured error is real model error.

## 3. Limitations

* The relevance is category-based (proxy): a "relevant" pair can still be a poor match, for example because of seniority or specialisation, and vice versa. Absolute scores should be read as category-level agreement.
* Seniority labels are heuristic (title rules + years of experience, capped at "senior" for CVs).
* The 300-row alignment validation sample (`reports/alignment_validation_sample.csv`) is not yet annotated. Once it is, it gives the noise rate of the job labels that the metrics above inherit.
