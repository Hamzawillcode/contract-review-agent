| Scope | Search | ANN recall@10 | ANN recall@50 | Queries losing ≥1 of the exact top 10 | Median ms (Python + SQL) |
| --- | --- | ---: | ---: | ---: | ---: |
| Whole corpus (34,264 vectors) | exact (`exact_search = true`) | 1.000 | 1.000 | 0 | 76.0 |
|  | HNSW, ef_search = 40 | 0.928 | 0.923 | 38 | 3.7 |
|  | HNSW, ef_search = 100 | 0.962 | 0.941 | 23 | 3.8 |
|  | HNSW, ef_search = 200 | 0.979 | 0.972 | 15 | 4.7 |
| Filtered to the dev split (102 contracts) | exact (`exact_search = true`) | 1.000 | 1.000 | 0 | 15.6 |
|  | HNSW, ef_search = 40 | 1.000 | 1.000 | 0 | 15.1 |
|  | HNSW, ef_search = 100 | 1.000 | 1.000 | 0 | 14.9 |
|  | HNSW, ef_search = 200 | 1.000 | 1.000 | 0 | 15.2 |
