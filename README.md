# Skill Bridge: Semantic Resume-to-Job Matching & Skill-Gap Mining

Course project for Text Mining. It matches real LiveCareer CVs with real LinkedIn postings in both directions (CV→Job and Job→CV), using proxy relevance labels built from category alignment. It also mines matched, transferable and missing skills against the ESCO taxonomy. No synthetic CV–job pairs are used.

The final report is a shared doc: *Skill Bridge – Final Project Report*.

## Quick start

```powershell
pip install -r requirements.txt
python -m src.pipeline --list        # the 17 steps, in order
python -m src.pipeline               # run everything, reusing the models trained on Colab
```

The pipeline runs each stage's own CLI in order. It stops at the first failure and prints a per-step summary.

| Option | What it does |
|---|---|
| `--from STEP` / `--to STEP` | Run a slice of the pipeline, e.g. `--from retrieval` |
| `--only STEP [STEP ...]` | Run only these steps, e.g. `--only evaluate error_analysis` |
| `--retrain-gpu` | Also retrain BERT and the cross-encoder locally (needs a CUDA GPU; many hours on CPU) |
| `--dry-run` | Print the commands without running them |
| `--keep-going` | Continue after a failed step |

Rough timings on a laptop CPU, with the Colab models reused:

| Part | Time |
|---|---|
| Data cleaning, alignment and baselines | 30–60 min |
| Retrieval, including the off-the-shelf cross-encoder | about 1 h |
| Skill gap | 30–60 min with fresh NER; about 1 min with cached extractions |
| Evaluation and error analysis | about 2 min |

### Reproducibility notes

- **Seeds and config.** The seed is 42 everywhere. All paths, thresholds and weights live in `config/config.yaml`, and every script logs to `logs/`.
- **Deterministic steps.** The CPU stages (cleaning, splits, alignment, qrels, TF-IDF/BM25, LR/SVM, Stage 4) reproduce identically with the same data and library versions.
- **Caches.** Embeddings and skill extractions are cached under `data/interim/`. Delete them to recompute.
- **GPU fine-tuning is not bit-exact.** Retraining BERT or the cross-encoder moves scores by roughly ±1–2 points.
- **Reused models and changing data.** If a run changes the data the GPU models were trained on, the pipeline warns. Re-run the Colab notebooks in that case.
- **Don't re-download the data.** `download_data` skips data already in `data/raw/`. A newer Kaggle version of the LinkedIn dataset would change every count.
- **Annotations are safe.** The alignment step never overwrites an annotated `reports/alignment_validation_sample.csv`; it writes `alignment_validation_sample_new.csv` instead.

## GPU steps on Colab

Two steps were trained on a Colab GPU. Upload the bundle zip and the notebook to `MyDrive/Text_Mining/`, then run the notebook; it writes its outputs back into Drive. Copy those outputs into the same folders here.

| Notebook | Upload | Produces |
|---|---|---|
| `colab/stage1_bert_colab.ipynb` | `colab/stage1_bert_bundle.zip` | `models/stage1/bert_{head_tail,sliding_window}/`, `reports/stage1/bert_*` |
| `colab/stage3_ce_colab.ipynb` | `colab/stage3_ce_bundle.zip` (from `python -m src.retrieval.finetune_crossencoder prepare`) | `models/stage3/crossencoder_ft/`, `outputs/runs/*_biencoder_crossencoder_ft.parquet` |

## Stages and commands

| Step | Command | Main outputs |
|---|---|---|
| Data | `python -m src.data_prep.download_data`, `clean_resumes`, `clean_jobs` | `data/processed/resumes_clean.parquet`, `data/interim/jobs_clean.parquet` |
| 2 – Alignment | `python -m src.data_prep.taxonomy_alignment` | `data/processed/jobs_aligned.parquet`, `qrels_category.csv`, `reports/alignment_report.md` |
| 1 – Baselines | `python -m src.models.baselines`, `python -m src.models.sbert_classifier` | `reports/stage1/*_metrics.json` |
| 1 – BERT (GPU) | `python -m src.models.bert_finetune --truncation head_tail` / `sliding_window` | `models/stage1/bert_*` |
| 1 – Comparison | `python -m src.models.compare` | `reports/stage1/comparison.md` |
| 3 – Retrieval | `python -m src.retrieval.run_retrieval` | `outputs/runs/*.parquet`, `reports/stage3/retrieval_summary.md` |
| 3 – Cross-encoder fine-tuning | `python -m src.retrieval.finetune_crossencoder prepare` → `train` → `rerank` (GPU) | `models/stage3/crossencoder_ft`, `*_ft.parquet` runs |
| 3 – Skill gap | `python -m src.skills.run_skill_gap` | `outputs/skill_gap/`, `reports/stage3/skill_gap_summary.md` |
| 4 – Evaluation | `python -m src.evaluation.evaluate` | `reports/stage4/ir_results.md`, `significance.csv`, figures |
| 4 – Error analysis | `python -m src.evaluation.error_analysis` | `reports/stage4/error_analysis.md`, `error_examples.md` |
| Summary | – | `reports/stage4/stage4_summary.md` |

## Layout

```
config/config.yaml              paths, seeds, thresholds, fusion weights, model settings
src/pipeline.py                 one-command runner for all stages
src/utils/                      config/logging/seeding/I-O, text cleaning, seniority heuristics
src/data_prep/                  download, CV and job cleaning, Stage-2 taxonomy alignment + proxy qrels
src/models/                     Stage-1 classifiers (TF-IDF, Sentence-BERT, BERT) and comparison
src/retrieval/                  Stage-3 TF-IDF, BM25, FAISS bi-encoder, cross-encoder (off-the-shelf + fine-tuned)
src/skills/                     ESCO loading, hybrid FlashText/fuzzy + JobBERT extraction, skill-gap scoring
src/evaluation/                 IR metrics, Stage-4 evaluation and automated error analysis
colab/, notebooks/              Colab bundles and notebooks for the GPU steps
data/{raw,interim,processed}    data (generated; raw data from Kaggle and ESCO)
models/, outputs/, reports/     trained models, retrieval runs, reports and figures
logs/                           one log file per script
```

## Data

- **Kaggle datasets** (fetched by `download_data` via kagglehub): [LiveCareer resumes](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) and [LinkedIn job postings](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings).
- **ESCO** is needed from Stage 3 onward. Download the *ESCO dataset – classification – en – csv* bundle (v1.2) from https://esco.ec.europa.eu/en/use-esco/download and unzip it into `data/raw/esco/`.

## Validating the alignment

To measure mapping precision, fill in `annotator_category` in `reports/alignment_validation_sample.csv`: use a LiveCareer category, or `NONE` if the posting is unrelated. Then run:

```powershell
python -m src.data_prep.taxonomy_alignment --score-validation reports/alignment_validation_sample.csv
```
