| Filter | Contracts | Plan PostgreSQL chose |
| --- | ---: | --- |
| one contract | 1 | exact (scan + sort by distance) |
| dev split (102 contracts) | 102 | HNSW index scan (approximate) |
| whole corpus | all | HNSW index scan (approximate) |
