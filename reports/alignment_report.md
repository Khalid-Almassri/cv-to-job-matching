# Stage 2 – Taxonomy alignment report

* Jobs in: **103,190**  →  kept: **66,235** (64.2%), dropped as unrelated: **36,955**
* Signals used: title, function, industry, classifier, embedding
* Qrels rows (rel>0): 228,841  (rel=2: 43,738, rel=1: 185,103)
* Jobs with rel=0 for every CV category after filtering: **0** (must be 0)

## Drop reasons

|                                       |     n |
|:--------------------------------------|------:|
| struct_hit_not_supported_by_semantics | 27522 |
| title_hit_low_confidence              |  4105 |
| out_of_scope_title                    |  3641 |
| unrelated_low_evidence                |  1687 |

## Decision paths (kept jobs)

|                            |     n |
|:---------------------------|------:|
| title                      | 62486 |
| function/industry+semantic |  3748 |
| semantic_only              |     1 |

## Kept jobs per category

| category               |   strong |   weak |   total |   n_cvs |   mean_conf |
|:-----------------------|---------:|-------:|--------:|--------:|------------:|
| ACCOUNTANT             |     2843 |    640 |    3483 |     118 |       0.635 |
| ADVOCATE               |     1497 |    288 |    1785 |     118 |       0.671 |
| AGRICULTURE            |       28 |     91 |     119 |      63 |       0.501 |
| APPAREL                |       28 |     71 |      99 |      97 |       0.508 |
| ARTS                   |       29 |    111 |     140 |     103 |       0.477 |
| AUTOMOBILE             |      261 |    360 |     621 |      36 |       0.515 |
| AVIATION               |      148 |     79 |     227 |     116 |       0.59  |
| BANKING                |      636 |    262 |     898 |     115 |       0.612 |
| BPO                    |       97 |   1186 |    1283 |      22 |       0.446 |
| BUSINESS-DEVELOPMENT   |      653 |    166 |     819 |     119 |       0.602 |
| CHEF                   |      474 |    488 |     962 |     118 |       0.537 |
| CONSTRUCTION           |     1051 |   1157 |    2208 |     112 |       0.544 |
| CONSULTANT             |      447 |    766 |    1213 |     115 |       0.517 |
| DESIGNER               |      654 |    515 |    1169 |     107 |       0.568 |
| DIGITAL-MEDIA          |      552 |   1520 |    2072 |      96 |       0.487 |
| ENGINEERING            |     2992 |   4466 |    7458 |     118 |       0.538 |
| FINANCE                |     1188 |    999 |    2187 |     117 |       0.564 |
| FITNESS                |      106 |    149 |     255 |     117 |       0.53  |
| HEALTHCARE             |    13141 |   2521 |   15662 |     115 |       0.704 |
| HR                     |     1376 |    416 |    1792 |     110 |       0.616 |
| INFORMATION-TECHNOLOGY |     9281 |   2933 |   12214 |     120 |       0.617 |
| PUBLIC-RELATIONS       |      222 |    266 |     488 |     111 |       0.527 |
| SALES                  |     5174 |   2613 |    7787 |     116 |       0.578 |
| TEACHER                |      860 |    434 |    1294 |     102 |       0.662 |

## Signal agreement with the final label (kept jobs)

|                                                    |   agreement |
|:---------------------------------------------------|------------:|
| title (argmax == label, where signal present)      |       0.949 |
| function (argmax == label, where signal present)   |       0.635 |
| industry (argmax == label, where signal present)   |       0.546 |
| classifier (argmax == label, where signal present) |       0.592 |
| embedding (argmax == label, where signal present)  |       0.664 |

## Most frequent unmapped industries among dropped jobs

| industry                                            |   n_jobs |   kept_rate | mapped_categories   |
|:----------------------------------------------------|---------:|------------:|:--------------------|
| Staffing and Recruiting                             |     7055 |       0.68  |                     |
| Non-profit Organizations                            |     1853 |       0.406 |                     |
| Government Administration                           |     1447 |       0.417 |                     |
| Transportation, Logistics, Supply Chain and Storage |     1275 |       0.362 |                     |
| Truck Transportation                                |      852 |       0.448 |                     |
| Facilities Services                                 |      586 |       0.408 |                     |
| Civic and Social Organizations                      |      475 |       0.255 |                     |
| Security and Investigations                         |      377 |       0.342 |                     |
| Travel Arrangements                                 |      278 |       0.442 |                     |
| Freight and Package Transportation                  |      261 |       0.172 |                     |
| Public Safety                                       |      254 |       0.445 |                     |
| Personal Care Product Manufacturing                 |      217 |       0.525 |                     |
| Warehousing and Storage                             |      163 |       0.35  |                     |
| Furniture and Home Furnishings Manufacturing        |      153 |       0.686 |                     |
| Gambling Facilities and Casinos                     |      134 |       0.47  |                     |
| Armed Forces                                        |      133 |       0.474 |                     |
| Beverage Manufacturing                              |      118 |       0.415 |                     |
| Non-profit Organization Management                  |       90 |       0.356 |                     |
| Law Enforcement                                     |       77 |       0.312 |                     |
| Religious Institutions                              |       67 |       0.358 |                     |
| Executive Offices                                   |       53 |       0.434 |                     |
| Maritime Transportation                             |       45 |       0.489 |                     |
| Repair and Maintenance                              |       44 |       0.386 |                     |
| Transportation/Trucking/Railroad                    |       39 |       0.333 |                     |
| Wholesale Food and Beverage                         |       38 |       0.526 |                     |
