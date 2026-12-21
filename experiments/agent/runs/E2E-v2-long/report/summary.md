Generator model: gemini-2.5-flash; cost at $0.30 input / $2.50 output per million tokens (list prices, no cache discount).

| Metric | RAG | Long context |
| --- | ---: | ---: |
| Contracts (CUAD test split) | 3 | 3 |
| Clause-type decisions (contracts x 41) | 123 | 123 |
| **Clause extraction (final)** |  |  |
| Precision | 0.857 | 0.833 |
| Recall | 0.636 | 0.833 |
| F1 | 0.730 | 0.833 |
| Accuracy | 0.748 | 0.821 |
| Macro F1 over clause types present in at least one contract | 0.782 | 0.841 |
| TP / FP / FN / TN | 42 / 7 / 24 / 50 | 55 / 11 / 11 / 46 |
| Hallucinated-clause rate (FP / absent clause types) | 0.123 | 0.193 |
| Span hit (found clauses with a verified quote on the expert span) | 0.643 | 0.709 |
| **First model reply (before verification, reflection, enforcement)** |  |  |
| Precision | 0.820 | 0.814 |
| Recall | 0.631 | 0.864 |
| F1 | 0.713 | 0.838 |
| Hallucinated-clause rate | 0.158 | 0.228 |
| Quotes verified (first reply) | 0.823 | 0.785 |
| Quotes verified (final) | 1.000 | 1.000 |
| Clause types revised by self-reflection / of which withdrawn | 15 / 1 | 20 / 4 |
| **Presence check (one call per contract, after extraction)** |  |  |
| F1 before the check | 0.718 | 0.827 |
| Hallucinated-clause rate before the check | 0.158 | 0.211 |
| Clause types checked | 51 | 67 |
| Withdrawn: correctly (CUAD absent) / wrongly (CUAD present) | 2 / 0 | 1 / 0 |
| Check call: median seconds | 3.4 | 4.0 |
| Check calls: input / output tokens (all contracts) | 12825 / 2866 | 13146 / 3852 |
| **Context relevance (RAG Triad, from expert labels)** |  |  |
| Context precision (share of chunks shown that overlap an expert span) | 0.130 | 0.006 |
| Context hit (at least one relevant chunk shown) | 0.500 | 1.000 |
| **Risk scoring (playbook on extraction vs playbook on expert labels)** |  |  |
| Risk-flag precision | 0.647 | 0.667 |
| Risk-flag recall | 0.524 | 0.857 |
| Risk-flag F1 | 0.579 | 0.750 |
| Risk score mean absolute error (0-100 scale) | 20.6 | 11.8 |
| Risk band agreement | 0.000 | 1.000 |
| **Redlines** |  |  |
| Drafted (amend / insert) | 16 / 1 | 24 / 3 |
| Amendments whose passage is verified contract text | 1.000 | 0.958 |
| **Reliability** |  |  |
| Clause types that failed (no usable answer) | 0 | 0 |
| Contracts with any error | 0 | 0 |
| **Latency and cost per contract** |  |  |
| Latency median (s, end to end) | 190.3 | 217.4 |
| Latency p95 (s) | 218.7 | 236.4 |
| LLM calls | 53.7 | 13.3 |
| Input tokens | 64980 | 153575 |
| Output tokens (incl. thinking) | 14960 | 11563 |
| Estimated cost (USD) | 0.0569 | 0.0750 |
