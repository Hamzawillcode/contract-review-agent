| Configuration | hit@1 | hit@5 | span_recall@5 | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| A: BM25 | 0.461 <small>[0.435, 0.486]</small> | 0.714 <small>[0.689, 0.740]</small> | 0.659 <small>[0.626, 0.693]</small> | 5.5 | 7.8 |
| B: Dense (BGE) | 0.424 <small>[0.394, 0.455]</small> | 0.674 <small>[0.644, 0.705]</small> | 0.614 <small>[0.577, 0.653]</small> | 19.8 | 29.4 |
| C: Hybrid (RRF) | 0.495 <small>[0.469, 0.521]</small> | 0.723 <small>[0.697, 0.751]</small> | 0.664 <small>[0.629, 0.699]</small> | 25.7 | 37.5 |
| D: Hybrid + cross-encoder | 0.482 <small>[0.454, 0.512]</small> | 0.754 <small>[0.724, 0.785]</small> | 0.691 <small>[0.654, 0.728]</small> | 151.8 | 187.5 |
