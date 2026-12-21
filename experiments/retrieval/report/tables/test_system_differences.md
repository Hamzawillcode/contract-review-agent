| Comparison (B − A, test, optimized query) | Δ Recall@5 | Δ MRR@10 | Δ nDCG@5 |
| --- | ---: | ---: | ---: |
| B Dense vs A BM25 | -0.044 <small>[-0.068, -0.019]</small> * | -0.035 <small>[-0.056, -0.014]</small> * | -0.040 <small>[-0.061, -0.020]</small> * |
| C Hybrid vs A BM25 | +0.005 <small>[-0.012, +0.020]</small> | +0.030 <small>[+0.015, +0.046]</small> * | +0.017 <small>[+0.003, +0.032]</small> * |
| D +Rerank vs C Hybrid | +0.028 <small>[+0.010, +0.048]</small> * | +0.002 <small>[-0.017, +0.020]</small> | +0.012 <small>[-0.004, +0.029]</small> |
| D +Rerank vs A BM25 | +0.033 <small>[+0.012, +0.055]</small> * | +0.032 <small>[+0.013, +0.052]</small> * | +0.029 <small>[+0.010, +0.048]</small> * |
