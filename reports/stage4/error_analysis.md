# Stage 4 – automated error analysis

All top-10 results of every method are labelled with their proxy grade and failure type (definitions in `src/evaluation/error_analysis.py`). Reference system: fine-tuned cross-encoder.

![composition](fig_error_composition.png)

## 1. What fills the top-10?

| Direction | Method | exact | exact-weak | adjacent role | FP granularity | FP lexical | FP seniority-only | FP unexplained | seniority mismatch (all) |
|---|---|---|---|---|---|---|---|---|---|
| CV → Job | TF-IDF | 34.5% | 10.5% | 20.1% | 6.2% | 6.6% | 9.5% | 12.5% | 37.3% |
| CV → Job | BM25 | 32.8% | 10.9% | 21.4% | 5.4% | 6.5% | 10.1% | 12.9% | 39.1% |
| CV → Job | Bi-encoder | 32.5% | 11.3% | 21.7% | 6.4% | 5.1% | 10.8% | 12.1% | 41.1% |
| CV → Job | Cross-enc. (off-the-shelf) | 32.4% | 9.7% | 21.8% | 7.6% | 5.4% | 11.1% | 12.0% | 38.6% |
| CV → Job | Cross-enc. (fine-tuned) | 41.6% | 9.0% | 18.6% | 5.5% | 6.8% | 9.7% | 8.8% | 41.0% |
| Job → CV | TF-IDF | 17.9% | 7.9% | 18.0% | 8.5% | 3.9% | 20.8% | 23.0% | 44.2% |
| Job → CV | BM25 | 21.4% | 9.8% | 20.3% | 7.8% | 5.2% | 16.0% | 19.6% | 42.6% |
| Job → CV | Bi-encoder | 24.8% | 12.5% | 23.1% | 7.5% | 5.4% | 11.5% | 15.3% | 43.4% |
| Job → CV | Cross-enc. (off-the-shelf) | 23.5% | 11.2% | 22.5% | 8.3% | 6.3% | 12.8% | 15.6% | 42.2% |
| Job → CV | Cross-enc. (fine-tuned) | 30.4% | 15.7% | 21.1% | 6.4% | 4.8% | 10.1% | 11.5% | 44.7% |

Primary label priority for false positives: granularity → lexical → seniority → unexplained.

## 2. False-positive failure types (multi-label)

Share of false positives (rel 0) carrying each tag; a result can carry several.

| Direction | Method | FP rate | sibling domain | same role head | lexical false friend | seniority mismatch | unexplained |
|---|---|---|---|---|---|---|---|
| CV → Job | TF-IDF | 34.9% | 9.5% | 8.7% | 21.5% | 40.1% | 35.8% |
| CV → Job | BM25 | 34.9% | 8.4% | 7.4% | 21.0% | 42.2% | 37.1% |
| CV → Job | Bi-encoder | 34.4% | 12.2% | 7.9% | 17.5% | 42.5% | 35.3% |
| CV → Job | Cross-enc. (off-the-shelf) | 36.1% | 12.1% | 10.6% | 18.5% | 42.6% | 33.2% |
| CV → Job | Cross-enc. (fine-tuned) | 30.7% | 11.0% | 8.5% | 25.6% | 46.4% | 28.5% |
| Job → CV | TF-IDF | 56.3% | 10.9% | 4.7% | 8.9% | 45.3% | 40.9% |
| Job → CV | BM25 | 48.5% | 10.7% | 5.9% | 13.9% | 42.1% | 40.4% |
| Job → CV | Bi-encoder | 39.7% | 12.9% | 6.7% | 17.1% | 40.7% | 38.6% |
| Job → CV | Cross-enc. (off-the-shelf) | 42.9% | 12.0% | 8.1% | 18.9% | 41.4% | 36.4% |
| Job → CV | Cross-enc. (fine-tuned) | 32.8% | 13.0% | 7.4% | 18.8% | 43.9% | 35.0% |

## 3. Most frequent category confusions (fine-tuned cross-encoder, rel 0)

**CV → Job**

| Query category | Retrieved category | n | share of FPs | same family |
|---|---|---|---|---|
| ADVOCATE | HEALTHCARE | 90 | 7.8% | no |
| APPAREL | ACCOUNTANT | 36 | 3.1% | no |
| CONSULTANT | ACCOUNTANT | 34 | 3.0% | no |
| FITNESS | SALES | 31 | 2.7% | no |
| AGRICULTURE | HEALTHCARE | 29 | 2.5% | no |
| ADVOCATE | HR | 23 | 2.0% | no |
| SALES | CHEF | 20 | 1.8% | no |
| CONSULTANT | DIGITAL-MEDIA | 20 | 1.8% | no |

**Job → CV**

| Query category | Retrieved category | n | share of FPs | same family |
|---|---|---|---|---|
| HEALTHCARE | ADVOCATE | 111 | 3.4% | no |
| ADVOCATE | BANKING | 54 | 1.6% | no |
| BPO | BANKING | 53 | 1.6% | no |
| BPO | BUSINESS-DEVELOPMENT | 47 | 1.4% | yes |
| AGRICULTURE | AVIATION | 47 | 1.4% | no |
| ADVOCATE | HR | 47 | 1.4% | no |
| BUSINESS-DEVELOPMENT | BANKING | 42 | 1.3% | no |
| CONSULTANT | DIGITAL-MEDIA | 41 | 1.2% | no |

## 4. Seniority mismatch among *relevant* results (|gap| ≥ 2 levels)

The proxy qrels ignore seniority, so these are errors the IR metrics cannot see. Baseline: 50 random relevant documents per query.

| Direction | Method | relevant results | mismatch | mean abs. gap | job more senior | job more junior |
|---|---|---|---|---|---|---|
| CV → Job | TF-IDF | 2427 | 35.8% | 1.25 | 8.9% | 26.9% |
| CV → Job | BM25 | 2428 | 37.4% | 1.26 | 9.8% | 27.6% |
| CV → Job | Bi-encoder | 2448 | 40.4% | 1.33 | 6.7% | 33.7% |
| CV → Job | Cross-enc. (off-the-shelf) | 2382 | 36.4% | 1.26 | 8.0% | 28.4% |
| CV → Job | Cross-enc. (fine-tuned) | 2584 | 38.7% | 1.31 | 7.0% | 31.6% |
| CV → Job | random relevant (baseline) | 18650 | 42.6% | 1.44 | 9.6% | 33.1% |
| Job → CV | TF-IDF | 4409 | 42.8% | 1.45 | 6.9% | 35.9% |
| Job → CV | BM25 | 5188 | 43.1% | 1.46 | 6.5% | 36.6% |
| Job → CV | Bi-encoder | 6078 | 45.1% | 1.50 | 7.7% | 37.4% |
| Job → CV | Cross-enc. (off-the-shelf) | 5753 | 42.8% | 1.43 | 7.4% | 35.4% |
| Job → CV | Cross-enc. (fine-tuned) | 6777 | 45.0% | 1.51 | 8.2% | 36.8% |
| Job → CV | random relevant (baseline) | 48854 | 44.0% | 1.50 | 9.7% | 34.3% |

## 5. Lexical/synonym mismatch: exact matches in the fine-tuned cross-encoder's top-10, by BM25 rank

| Direction | Group | pairs | share | mean cosine | mean term recall | with synonym/acronym gap | most frequent gaps |
|---|---|---|---|---|---|---|---|
| CV → Job | BM25 rank 11-100 | 377 | 24.3% | 0.180 | 0.176 | 4.5% | personnel ↔ human resources (3); certified public accountant ↔ cpa (2); federal aviation administration ↔ faa (2); user experience ↔ ux (2); coach ↔ trainer (2); trainer ↔ coach (2) |
| CV → Job | found by BM25 top-10 | 82 | 5.3% | 0.217 | 0.194 | 8.5% | human resources ↔ personnel (3); instructor ↔ teacher (2); accounting clerk ↔ bookkeeper (1); coach ↔ trainer (1) |
| CV → Job | vocab-gap miss (not in BM25 top-100) | 1094 | 70.4% | 0.131 | 0.136 | 3.9% | advocate ↔ attorney (8); sales associate ↔ sales representative (5); human resources ↔ personnel (4); chef ↔ cook (3); instructor ↔ teacher (3); personnel ↔ human resources (3) |
| Job → CV | BM25 rank 11-100 | 1588 | 51.9% | 0.107 | 0.208 | 7.0% | cook ↔ chef (45); attorney ↔ advocate (16); generally accepted accounting principles ↔ gaap (8); trainer ↔ coach (6); microsoft excel ↔ ms excel (5); human resources ↔ personnel (5) |
| Job → CV | found by BM25 top-10 | 818 | 26.7% | 0.148 | 0.263 | 5.5% | cook ↔ chef (12); faa ↔ federal aviation administration (4); registered nurse ↔ rn (3); coach ↔ trainer (3); talent acquisition ↔ recruiter (3); trainer ↔ coach (3) |
| Job → CV | vocab-gap miss (not in BM25 top-100) | 655 | 21.4% | 0.067 | 0.146 | 8.2% | attorney ↔ advocate (20); cook ↔ chef (15); human resources ↔ personnel (4); crm ↔ customer relationship management (3); software engineer ↔ developer (2); trainer ↔ coach (2) |

## 6. Failed queries (nDCG@10 < 0.2, fine-tuned cross-encoder)

| Direction | Category | queries | failed | FP granularity | FP lexical | FP seniority | wrong categories retrieved |
|---|---|---|---|---|---|---|---|
| CV → Job | BPO | 3 | 100.0% | 65.2% | 17.4% | 26.1% | CONSULTANT, INFORMATION-TECHNOLOGY, HEALTHCARE |
| CV → Job | ADVOCATE | 18 | 88.9% | 7.7% | 28.2% | 47.4% | HEALTHCARE, HR, BPO |
| CV → Job | AGRICULTURE | 9 | 77.8% | 5.8% | 30.4% | 59.4% | HEALTHCARE, TEACHER, ACCOUNTANT |
| CV → Job | ARTS | 15 | 60.0% | 13.3% | 15.7% | 62.7% | HEALTHCARE, CHEF, SALES |
| CV → Job | AUTOMOBILE | 5 | 60.0% | 10.3% | 37.9% | 27.6% | ADVOCATE, BANKING, SALES |
| CV → Job | CONSULTANT | 18 | 55.6% | 33.3% | 43.7% | 19.5% | ACCOUNTANT, DIGITAL-MEDIA, SALES |
| CV → Job | HEALTHCARE | 18 | 55.6% | 18.7% | 28.6% | 51.6% | INFORMATION-TECHNOLOGY, HR, DIGITAL-MEDIA |
| CV → Job | APPAREL | 14 | 42.9% | 0.0% | 33.9% | 44.6% | ACCOUNTANT, HR, BPO |
| CV → Job | DESIGNER | 16 | 31.2% | 0.0% | 9.8% | 34.1% | ENGINEERING, INFORMATION-TECHNOLOGY, SALES |
| CV → Job | PUBLIC-RELATIONS | 16 | 31.2% | 43.5% | 34.8% | 50.0% | SALES, ACCOUNTANT, CHEF |
| CV → Job | BANKING | 17 | 29.4% | 15.0% | 55.0% | 32.5% | INFORMATION-TECHNOLOGY, ADVOCATE, HR |
| CV → Job | SALES | 18 | 22.2% | 23.1% | 30.8% | 23.1% | CHEF, DESIGNER, PUBLIC-RELATIONS |
| CV → Job | DIGITAL-MEDIA | 14 | 21.4% | 19.0% | 14.3% | 42.9% | SALES, APPAREL, ENGINEERING |
| CV → Job | CONSTRUCTION | 17 | 17.6% | 25.9% | 40.7% | 44.4% | DESIGNER, ADVOCATE, INFORMATION-TECHNOLOGY |
| CV → Job | FITNESS | 18 | 16.7% | 3.3% | 16.7% | 50.0% | SALES, BPO, BANKING |
| CV → Job | TEACHER | 15 | 13.3% | 42.1% | 5.3% | 42.1% | ADVOCATE, HEALTHCARE, BPO |
| CV → Job | ACCOUNTANT | 18 | 11.1% | 0.0% | 44.4% | 66.7% | SALES, CONSTRUCTION |
| CV → Job | AVIATION | 18 | 11.1% | 45.0% | 0.0% | 70.0% | HR, CONSTRUCTION, INFORMATION-TECHNOLOGY |
| CV → Job | BUSINESS-DEVELOPMENT | 18 | 11.1% | 18.8% | 50.0% | 43.8% | ACCOUNTANT, CHEF, DIGITAL-MEDIA |
| CV → Job | CHEF | 18 | 11.1% | 0.0% | 40.0% | 30.0% | HEALTHCARE, TEACHER, CONSULTANT |
| CV → Job | ENGINEERING | 18 | 11.1% | 0.0% | 0.0% | 44.4% | HR, TEACHER, BPO |
| CV → Job | HR | 16 | 6.2% | 100.0% | 0.0% | 90.0% | SALES |
| CV → Job | FINANCE | 18 | 5.6% | 33.3% | 16.7% | 66.7% | BPO, SALES |
| Job → CV | BPO | 42 | 66.7% | 32.8% | 21.9% | 46.9% | BANKING, BUSINESS-DEVELOPMENT, INFORMATION-TECHNOLOGY |
| Job → CV | ADVOCATE | 42 | 40.5% | 1.4% | 23.6% | 37.2% | HR, BANKING, CONSTRUCTION |
| Job → CV | AGRICULTURE | 42 | 38.1% | 2.6% | 8.6% | 42.1% | AVIATION, CONSTRUCTION, CHEF |
| Job → CV | DIGITAL-MEDIA | 42 | 14.3% | 24.1% | 33.3% | 42.6% | BANKING, BUSINESS-DEVELOPMENT, FINANCE |
| Job → CV | CONSTRUCTION | 42 | 11.9% | 61.9% | 4.8% | 19.0% | AVIATION, HEALTHCARE, INFORMATION-TECHNOLOGY |
| Job → CV | HR | 42 | 11.9% | 34.9% | 7.0% | 44.2% | PUBLIC-RELATIONS, BANKING, BUSINESS-DEVELOPMENT |
| Job → CV | APPAREL | 42 | 7.1% | 55.2% | 0.0% | 41.4% | ARTS, CHEF, TEACHER |
| Job → CV | PUBLIC-RELATIONS | 42 | 7.1% | 14.8% | 7.4% | 40.7% | INFORMATION-TECHNOLOGY, FINANCE, HEALTHCARE |
| Job → CV | SALES | 42 | 7.1% | 18.8% | 18.8% | 87.5% | BANKING, CONSTRUCTION, FITNESS |
| Job → CV | ACCOUNTANT | 42 | 4.8% | 0.0% | 5.9% | 64.7% | FITNESS, APPAREL, SALES |
| Job → CV | ARTS | 42 | 4.8% | 5.6% | 16.7% | 22.2% | CHEF, PUBLIC-RELATIONS, SALES |
| Job → CV | AUTOMOBILE | 42 | 4.8% | 0.0% | 5.3% | 63.2% | SALES, BANKING, ADVOCATE |
| Job → CV | AVIATION | 42 | 4.8% | 11.1% | 0.0% | 44.4% | ADVOCATE, FITNESS, CHEF |
| Job → CV | FINANCE | 42 | 4.8% | 5.3% | 26.3% | 10.5% | CONSTRUCTION, FITNESS, BUSINESS-DEVELOPMENT |
| Job → CV | INFORMATION-TECHNOLOGY | 42 | 4.8% | 0.0% | 0.0% | 25.0% | HEALTHCARE, ADVOCATE, SALES |
| Job → CV | BANKING | 42 | 2.4% | 0.0% | 11.1% | 66.7% | BUSINESS-DEVELOPMENT, SALES, ADVOCATE |
| Job → CV | DESIGNER | 42 | 2.4% | 0.0% | 0.0% | 25.0% | ENGINEERING, BANKING |
| Job → CV | FITNESS | 42 | 2.4% | 0.0% | 55.6% | 77.8% | BUSINESS-DEVELOPMENT, BANKING, APPAREL |
| Job → CV | HEALTHCARE | 42 | 2.4% | 0.0% | 0.0% | 12.5% | INFORMATION-TECHNOLOGY, ENGINEERING, CHEF |
| Job → CV | TEACHER | 42 | 2.4% | 22.2% | 22.2% | 22.2% | HEALTHCARE, ADVOCATE, FINANCE |

Example cards: `error_examples.md`.

