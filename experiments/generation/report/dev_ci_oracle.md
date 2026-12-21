| Configuration | Span hit | Correctness (judge) | Faithfulness | Quote verified | Correct abstention | Incorrect abstention | Latency median (s) | Tokens / example |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G00 Baseline | 0.802 [0.731, 0.872] | pending | pending | 0.872 [0.813, 0.930] | 0.875 [0.757, 0.974] | 0.107 [0.052, 0.164] | 4.20 | 1055 |
| G01 Improved prompt | 0.875 [0.763, 0.958] | pending | pending | 0.987 [0.958, 1.000] | 0.769 [0.538, 1.000] | 0.100 [0.023, 0.195] | 2.15 | 1365 |
| G04 Verified (enforce) | 0.802 [0.731, 0.872] | pending | pending | 1.000 [1.000, 1.000] | 0.900 [0.789, 0.977] | 0.174 [0.107, 0.241] | 4.20 | 1055 |
| G05 Reflection (verifier) | 0.876 [0.812, 0.937] | pending | pending | 1.000 [1.000, 1.000] | 0.875 [0.757, 0.974] | 0.107 [0.052, 0.164] | 4.53 | 1414 |
