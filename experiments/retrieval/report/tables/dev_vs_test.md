| Recall@5 | Dev, baseline (E00) | Test, baseline (E90) | Dev, optimized (E01 / E40) | Test, optimized (E91) |
| --- | ---: | ---: | ---: | ---: |
| Random ranking (expected) | 0.140 | 0.164 | 0.140 | 0.164 |
| A: BM25 | 0.593 | 0.601 | 0.642 | 0.652 |
| B: Dense (BGE) | 0.539 | 0.536 | 0.603 | 0.608 |
| C: Hybrid (RRF) | 0.617 | 0.608 | 0.667 | 0.656 |
| D: Hybrid + cross-encoder | 0.554 | 0.538 | 0.703 | 0.685 |
