Generator model: gemini-2.5-flash; cost at $0.30 input / $2.50 output per million tokens (list prices, no cache discount).

| Metric | RAG | Long context |
| --- | ---: | ---: |
| Contracts (CUAD test split) | 5 | 5 |
| Clause-type decisions (contracts x 41) | 205 | 205 |
| **Clause extraction (final)** |  |  |
| Precision | 0.826 | 0.891 |
| Recall | 0.717 | 0.925 |
| F1 | 0.768 | 0.907 |
| Accuracy | 0.888 | 0.951 |
| Macro F1 over clause types present in at least one contract | 0.826 | 0.909 |
| TP / FP / FN / TN | 38 / 8 / 15 / 144 | 49 / 6 / 4 / 146 |
| Hallucinated-clause rate (FP / absent clause types) | 0.053 | 0.039 |
| Span hit (found clauses with a verified quote on the expert span) | 0.947 | 0.898 |
| **First model reply (before verification, reflection, enforcement)** |  |  |
| Precision | 0.727 | 0.877 |
| Recall | 0.769 | 0.943 |
| F1 | 0.748 | 0.909 |
| Hallucinated-clause rate | 0.099 | 0.046 |
| Quotes verified (first reply) | 0.900 | 0.954 |
| Quotes verified (final) | 1.000 | 1.000 |
| Clause types revised by self-reflection / of which withdrawn | 11 / 1 | 3 / 1 |
| **Presence check (one call per contract, after extraction)** |  |  |
| F1 before the check | 0.752 | 0.899 |
| Hallucinated-clause rate before the check | 0.099 | 0.046 |
| Clause types checked | 56 | 56 |
| Withdrawn: correctly (CUAD absent) / wrongly (CUAD present) | 7 / 3 | 1 / 0 |
| Check call: median seconds | 2.6 | 2.4 |
| Check calls: input / output tokens (all contracts) | 10835 / 3136 | 9775 / 3069 |
| **Context relevance (RAG Triad, from expert labels)** |  |  |
| Context precision (share of chunks shown that overlap an expert span) | 0.211 | 0.085 |
| Context hit (at least one relevant chunk shown) | 0.774 | 1.000 |
| **Risk scoring (playbook on extraction vs playbook on expert labels)** |  |  |
| Risk-flag precision | 0.895 | 0.913 |
| Risk-flag recall | 0.739 | 0.913 |
| Risk-flag F1 | 0.810 | 0.913 |
| Risk score mean absolute error (0-100 scale) | 6.5 | 1.2 |
| Risk band agreement | 1.000 | 1.000 |
| **Redlines** |  |  |
| Drafted (amend / insert) | 10 / 4 | 14 / 4 |
| Amendments whose passage is verified contract text | 0.900 | 0.929 |
| **Reliability** |  |  |
| Clause types that failed (no usable answer) | 0 | 0 |
| Contracts with any error | 0 | 0 |
| **Latency and cost per contract** |  |  |
| Latency median (s, end to end) | 177.8 | 36.0 |
| Latency p95 (s) | 197.0 | 103.5 |
| LLM calls | 47.2 | 6.4 |
| Input tokens | 50525 | 17730 |
| Output tokens (incl. thinking) | 8397 | 5490 |
| Estimated cost (USD) | 0.0362 | 0.0190 |
