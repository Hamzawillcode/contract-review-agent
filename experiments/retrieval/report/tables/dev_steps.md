| Exp. | Change (one factor) | System | Recall@5 | Δ Recall@5 | Δ MRR@10 | Δ nDCG@5 | Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| E01 | Query: template words removed (`category_description`) | D +Rerank | 0.554 → 0.706 | +0.152 <small>[+0.131, +0.175]</small> * | +0.138 <small>[+0.118, +0.159]</small> * | +0.142 <small>[+0.124, +0.161]</small> * | kept |
| E01 | (same change, hybrid C) | C Hybrid | 0.617 → 0.667 | +0.050 <small>[+0.034, +0.067]</small> * | +0.052 <small>[+0.042, +0.063]</small> * | +0.050 <small>[+0.041, +0.060]</small> * | kept |
| E02 | Query: category name only | D +Rerank | 0.706 → 0.686 | -0.021 <small>[-0.041, -0.001]</small> * | -0.014 <small>[-0.032, +0.004]</small> | -0.015 <small>[-0.033, +0.003]</small> | rejected |
| E10 | BM25 k1 = 0.5, b = 1.0 (best of 20-point grid) | A BM25 | 0.642 → 0.645 | +0.003 <small>[-0.004, +0.010]</small> | -0.008 <small>[-0.014, -0.002]</small> * | -0.005 <small>[-0.010, +0.001]</small> | rejected |
| E11 | BM25 keeps negations (no, not) | A BM25 | 0.642 → 0.641 | -0.001 <small>[-0.003, +0.000]</small> | +0.000 <small>[-0.001, +0.002]</small> | -0.000 <small>[-0.001, +0.001]</small> | rejected |
| E11 | BM25 removes no stopwords | A BM25 | 0.642 → 0.655 | +0.013 <small>[+0.002, +0.024]</small> * | +0.006 <small>[-0.002, +0.014]</small> | +0.008 <small>[+0.001, +0.016]</small> * | component only |
| E13 | (same change, full pipeline D) | D +Rerank | 0.706 → 0.707 | +0.001 <small>[-0.003, +0.005]</small> | -0.000 <small>[-0.001, +0.001]</small> | +0.001 <small>[-0.001, +0.003]</small> | rejected |
| E12 | BM25 without stemming | A BM25 | 0.642 → 0.604 | -0.039 <small>[-0.052, -0.025]</small> * | -0.032 <small>[-0.045, -0.017]</small> * | -0.034 <small>[-0.046, -0.022]</small> * | rejected |
| E20 | Dense without BGE query instruction | B Dense | 0.603 → 0.587 | -0.017 <small>[-0.027, -0.007]</small> * | -0.013 <small>[-0.021, -0.004]</small> * | -0.013 <small>[-0.020, -0.006]</small> * | rejected |
| E30 | RRF k = 10 (best of 1, 10, 30, 100) | C Hybrid | 0.667 → 0.673 | +0.006 <small>[-0.002, +0.014]</small> | +0.002 <small>[-0.001, +0.005]</small> | +0.004 <small>[-0.000, +0.008]</small> | rejected |
| E31 | RRF dense weight 0.5 (best of 0.5, 0.75, 1.5) | C Hybrid | 0.667 → 0.675 | +0.007 <small>[-0.003, +0.018]</small> | -0.001 <small>[-0.009, +0.006]</small> | +0.001 <small>[-0.006, +0.009]</small> | rejected |
| E32 | Candidate depth BM25 10 / dense 100 (best of 9) | C Hybrid | 0.667 → 0.674 | +0.007 <small>[-0.002, +0.016]</small> | -0.001 <small>[-0.003, +0.002]</small> | +0.003 <small>[-0.001, +0.007]</small> | rejected |
| E40 | Cross-encoder pool 50 instead of 30 | D +Rerank | 0.706 → 0.709 | +0.003 <small>[-0.001, +0.008]</small> | +0.000 <small>[-0.002, +0.002]</small> | +0.001 <small>[-0.001, +0.004]</small> | rejected |
| E40 | Cross-encoder pool 20 instead of 30 (latency) | D +Rerank | 0.706 → 0.703 | -0.004 <small>[-0.009, +0.002]</small> | +0.001 <small>[-0.002, +0.003]</small> | +0.000 <small>[-0.003, +0.003]</small> | kept (latency) |
| E40 | Cross-encoder pool 10 instead of 30 (latency) | D +Rerank | 0.706 → 0.693 | -0.013 <small>[-0.026, -0.002]</small> * | -0.003 <small>[-0.010, +0.003]</small> | -0.004 <small>[-0.012, +0.003]</small> | rejected (latency) |
