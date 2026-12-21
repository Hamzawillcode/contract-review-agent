Generator model: gemini-2.5-flash; cost at $0.30 input / $2.50 output per million tokens (list prices, no cache discount).

| Metric | RAG | Long context |
| --- | ---: | ---: |
| Contracts (CUAD test split) | 5 | 5 |
| Clause-type decisions (contracts x 41) | 205 | 205 |
| **Clause extraction (final)** |  |  |
| Precision | 0.809 | 0.833 |
| Recall | 0.884 | 0.930 |
| F1 | 0.844 | 0.879 |
| Accuracy | 0.932 | 0.946 |
| Macro F1 over clause types present in at least one contract | 0.934 | 0.928 |
| TP / FP / FN / TN | 38 / 9 / 5 / 153 | 40 / 8 / 3 / 154 |
| Hallucinated-clause rate (FP / absent clause types) | 0.056 | 0.049 |
| Span hit (found clauses with a verified quote on the expert span) | 0.816 | 0.875 |
| **First model reply (before verification, reflection, enforcement)** |  |  |
| Precision | 0.698 | 0.804 |
| Recall | 0.881 | 0.953 |
| F1 | 0.779 | 0.872 |
| Hallucinated-clause rate | 0.099 | 0.062 |
| Quotes verified (first reply) | 0.800 | 0.945 |
| Quotes verified (final) | 1.000 | 1.000 |
| Clause types revised by self-reflection / of which withdrawn | 14 / 4 | 3 / 1 |
| **Presence check (one call per contract, after extraction)** |  |  |
| F1 before the check | 0.792 | 0.860 |
| Hallucinated-clause rate before the check | 0.093 | 0.062 |
| Clause types checked | 53 | 50 |
| Withdrawn: correctly (CUAD absent) / wrongly (CUAD present) | 6 / 0 | 2 / 0 |
| Check call: median seconds | 3.4 | 2.8 |
| Check calls: input / output tokens (all contracts) | 8690 / 2966 | 7469 / 2652 |
| **Context relevance (RAG Triad, from expert labels)** |  |  |
| Context precision (share of chunks shown that overlap an expert span) | 0.233 | 0.088 |
| Context hit (at least one relevant chunk shown) | 0.837 | 1.000 |
| **Risk scoring (playbook on extraction vs playbook on expert labels)** |  |  |
| Risk-flag precision | 0.900 | 0.895 |
| Risk-flag recall | 1.000 | 0.944 |
| Risk-flag F1 | 0.947 | 0.919 |
| Risk score mean absolute error (0-100 scale) | 1.8 | 1.8 |
| Risk band agreement | 1.000 | 1.000 |
| **Redlines** |  |  |
| Drafted (amend / insert) | 10 / 6 | 10 / 5 |
| Amendments whose passage is verified contract text | 1.000 | 1.000 |
| **Reliability** |  |  |
| Clause types that failed (no usable answer) | 0 | 0 |
| Contracts with any error | 0 | 0 |
| **Latency and cost per contract** |  |  |
| Latency median (s, end to end) | 12.6 | 5.2 |
| Latency p95 (s) | 16.9 | 7.3 |
| LLM calls | 48.4 | 5.4 |
| Input tokens | 51200 | 13582 |
| Output tokens (incl. thinking) | 7849 | 4396 |
| Estimated cost (USD) | 0.0350 | 0.0151 |
| **LLM judge (model opinion, not ground truth)** |  |  |
| Faithfulness (claims supported by the excerpts) | n/a | 1.000 |
| Answers with an unsupported claim | n/a | 0.000 |
| Answer relevance (1-5 mapped to 0-1) | n/a | 0.931 |
| Correctness vs CUAD expert text | n/a | 0.964 |
| Clauses judged | n/a | 20 |
