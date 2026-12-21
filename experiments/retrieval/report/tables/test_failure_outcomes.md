| Configuration | Queries | Hit (top 5) | Below rank 5 | Not in the returned list | Misses with a split span | Misses with more than 5 relevant chunks | Reranker demoted / promoted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: BM25 | 1243 | 888 | 228 | 127 | 3 | 1 | – |
| B: Dense (BGE) | 1243 | 838 | 357 | 48 | 9 | 4 | – |
| C: Hybrid (RRF) | 1243 | 899 | 318 | 26 | 4 | 1 | – |
| D: Hybrid + cross-encoder | 1243 | 937 | 175 | 131 | 8 | 1 | 66 / 104 |
