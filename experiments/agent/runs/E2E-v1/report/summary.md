| Metric | RAG | Long context |
| --- | ---: | ---: |
| Contracts (CUAD test split) | 5 | 5 |
| Clause-type decisions (contracts x 41) | 205 | 205 |
| **Clause extraction (final)** |  |  |
| Precision | 0.717 | 0.792 |
| Recall | 0.884 | 0.884 |
| F1 | 0.792 | 0.835 |
| Accuracy | 0.902 | 0.927 |
| Macro F1 over clause types present in at least one contract | 0.897 | 0.918 |
| TP / FP / FN / TN | 38 / 15 / 5 / 147 | 38 / 10 / 5 / 152 |
| Hallucinated-clause rate (FP / absent clause types) | 0.093 | 0.062 |
| Span hit (found clauses with a verified quote on the expert span) | 0.816 | 0.868 |
| **First model reply (before verification, reflection, enforcement)** |  |  |
| Precision | 0.698 | 0.804 |
| Recall | 0.881 | 0.953 |
| F1 | 0.779 | 0.872 |
| Hallucinated-clause rate | 0.099 | 0.062 |
| Quotes verified (first reply) | 0.800 | 0.945 |
| Quotes verified (final) | 1.000 | 1.000 |
| Clause types revised by self-reflection / of which withdrawn | 14 / 1 | 0 / 0 |
| **Context relevance (RAG Triad, from expert labels)** |  |  |
| Context precision (share of chunks shown that overlap an expert span) | 0.233 | 0.088 |
| Context hit (at least one relevant chunk shown) | 0.837 | 1.000 |
| **Risk scoring (playbook on extraction vs playbook on expert labels)** |  |  |
| Risk-flag precision | 0.857 | 0.895 |
| Risk-flag recall | 1.000 | 0.944 |
| Risk-flag F1 | 0.923 | 0.919 |
| Risk score mean absolute error (0-100 scale) | 2.9 | 1.8 |
| Risk band agreement | 0.800 | 1.000 |
| **Redlines** |  |  |
| Drafted (amend / insert) | 11 / 6 | 10 / 5 |
| Amendments whose passage is verified contract text | 0.909 | 1.000 |
| **Reliability** |  |  |
| Clause types that failed (no usable answer) | 0 | 0 |
| Contracts with any error | 0 | 0 |
| **Latency and cost per contract** |  |  |
| Latency median (s, end to end) | 165.3 | 6.6 |
| Latency p95 (s) | 221.1 | 10.8 |
| LLM calls | 47.8 | 4 |
| Input tokens | 49860 | 8251 |
| Output tokens (incl. thinking) | 7303 | 3771 |
| Estimated cost (USD) | 0.0332 | 0.0119 |
| **LLM judge (model opinion, not ground truth)** |  |  |
| Faithfulness (claims supported by the excerpts) | 0.986 | n/a |
| Answers with an unsupported claim | 0.038 | n/a |
| Answer relevance (1-5 mapped to 0-1) | 0.976 | n/a |
| Correctness vs CUAD expert text | 0.908 | n/a |
| Clauses judged | 53 | n/a |
