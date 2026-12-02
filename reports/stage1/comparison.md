# Stage 1 – CV categorisation results

Header titles are removed from the CV text (they contain the label), so the scores reflect the CV body only.
Model selection is done on validation macro-F1; the test split (373 CVs) is scored once.

| model                      |   val_macro_f1 |   test_macro_f1 |   test_accuracy |   test_weighted_f1 |
|:---------------------------|---------------:|----------------:|----------------:|-------------------:|
| bert_sliding_window        |         0.6838 |          0.7515 |          0.7748 |             0.7664 |
| tfidf_svm                  |         0.5706 |          0.6311 |          0.6568 |             0.6446 |
| tfidf_lr                   |         0.5494 |          0.6066 |          0.6381 |             0.6201 |
| sbert_all-MiniLM-L6-v2_lr  |         0.5593 |          0.6054 |          0.6273 |             0.6196 |
| sbert_all-MiniLM-L6-v2_mlp |         0.538  |          0.5907 |          0.63   |             0.621  |
| bert_head_tail             |         0.5324 |          0.5711 |          0.6166 |             0.5842 |

## Per-class test F1 (sorted by test support, smallest classes first)

|                        |   bert_sliding_window |   tfidf_svm |   tfidf_lr |   sbert_all-MiniLM-L6-v2_lr |   sbert_all-MiniLM-L6-v2_mlp |   bert_head_tail |   support |
|:-----------------------|----------------------:|------------:|-----------:|----------------------------:|-----------------------------:|-----------------:|----------:|
| BPO                    |                 0.4   |       0.5   |      0.5   |                       0.571 |                        0     |            0     |         3 |
| AUTOMOBILE             |                 0.889 |       0.333 |      0.333 |                       0.471 |                        0.5   |            0.75  |         5 |
| AGRICULTURE            |                 0.615 |       0.714 |      0.588 |                       0.286 |                        0.429 |            0.667 |         9 |
| APPAREL                |                 0.545 |       0.5   |      0.462 |                       0.519 |                        0.538 |            0.571 |        14 |
| DIGITAL-MEDIA          |                 0.636 |       0.593 |      0.538 |                       0.462 |                        0.462 |            0.519 |        14 |
| TEACHER                |                 0.8   |       0.743 |      0.765 |                       0.706 |                        0.667 |            0.632 |        15 |
| ARTS                   |                 0.6   |       0.462 |      0.48  |                       0.438 |                        0.467 |            0.316 |        15 |
| PUBLIC-RELATIONS       |                 0.824 |       0.667 |      0.684 |                       0.8   |                        0.71  |            0.75  |        16 |
| HR                     |                 0.833 |       0.789 |      0.857 |                       0.811 |                        0.882 |            0.757 |        16 |
| DESIGNER               |                 0.848 |       0.71  |      0.645 |                       0.643 |                        0.645 |            0.686 |        16 |
| CONSTRUCTION           |                 0.889 |       0.857 |      0.765 |                       0.703 |                        0.667 |            0.778 |        17 |
| BANKING                |                 0.875 |       0.765 |      0.743 |                       0.621 |                        0.645 |            0.71  |        17 |
| SALES                  |                 0.744 |       0.4   |      0.421 |                       0.526 |                        0.55  |            0.558 |        18 |
| CONSULTANT             |                 0.438 |       0.333 |      0.2   |                       0.32  |                        0.345 |            0.105 |        18 |
| BUSINESS-DEVELOPMENT   |                 0.829 |       0.611 |      0.579 |                       0.541 |                        0.526 |            0.533 |        18 |
| ENGINEERING            |                 0.833 |       0.737 |      0.667 |                       0.733 |                        0.75  |            0.732 |        18 |
| FINANCE                |                 0.667 |       0.6   |      0.581 |                       0.621 |                        0.625 |            0.25  |        18 |
| FITNESS                |                 0.865 |       0.737 |      0.684 |                       0.778 |                        0.789 |            0.789 |        18 |
| HEALTHCARE             |                 0.872 |       0.432 |      0.5   |                       0.595 |                        0.615 |            0.409 |        18 |
| AVIATION               |                 0.923 |       0.882 |      0.857 |                       0.833 |                        0.889 |            0.769 |        18 |
| INFORMATION-TECHNOLOGY |                 0.944 |       0.791 |      0.8   |                       0.762 |                        0.744 |            0.667 |        18 |
| ADVOCATE               |                 0.606 |       0.621 |      0.533 |                       0.438 |                        0.343 |            0.261 |        18 |
| CHEF                   |                 0.848 |       0.703 |      0.75  |                       0.703 |                        0.722 |            0.857 |        18 |
| ACCOUNTANT             |                 0.711 |       0.667 |      0.625 |                       0.653 |                        0.667 |            0.642 |        18 |
