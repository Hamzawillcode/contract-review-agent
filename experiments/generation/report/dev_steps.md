*Paired differences (B − A) on the same dev examples; * = 95% contract-bootstrap interval excludes 0. For incorrect abstention, lower is better.*

| Step | Change | Evidence | Δ Span hit | Δ F1 (short) | Δ Quote verified | Δ Correct abst. | Δ Incorrect abst. | Δ Schema valid | Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| G01 vs G00 | v2 grounded prompt | oracle | +0.075 | -0.058 | +0.145* | -0.077 | +0.050 | -0.038 | incomplete (53/161 examples), not adopted |
| G04 vs G00 | failed citations removed after verification | oracle | +0.000 | -0.114 | +0.053* | +0.025 | +0.066* | +0.000 | rejected (quality) |
| G04 vs G00 | failed citations removed after verification | retrieved | +0.000 | +0.000 | +0.057* | +0.028 | +0.034 | +0.000 | rejected (quality) |
| G05 vs G04 | revise when the verifier finds a problem (max 2) | oracle | +0.074* | +0.114 | +0.000 | -0.025 | -0.066* | +0.000 | retained (quality) |
| G05 vs G04 | revise when the verifier finds a problem (max 2) | retrieved | +0.093* | +0.000 | +0.000 | -0.028 | -0.067* | +0.000 | retained (quality) |
