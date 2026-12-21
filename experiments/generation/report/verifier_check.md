*Verifier check on 193 expert spans (dev split). Produced by `cra gen verifier-check`.*

| Variant | Correct outcome | n | As expected | Statuses returned |
| --- | --- | ---: | ---: | --- |
| expert span, unchanged | verified | 193 | 193/193 | exact 193 |
| whitespace runs collapsed | verified | 62 | 62/62 | whitespace 62 |
| straight quotes made curly | verified | 68 | 68/68 | typography 68 |
| wrapped in “ ” | verified | 193 | 193/193 | typography 193 |
| "shall" -> "shall not" | rejected | 102 | 102/102 | altered 102 |
| "may" -> "shall" | rejected | 25 | 25/25 | altered 25 |
| one digit changed | rejected | 94 | 94/94 | altered 94 |
| middle word deleted | rejected | 185 | 185/185 | altered 185 |
| two words swapped | rejected | 185 | 185/185 | altered 185 |
| exact span, cited to another excerpt | wrong_chunk | 96 | 96/96 | wrong_chunk 96 |
| exact span, label E99 | invalid_evidence_id | 193 | 193/193 | invalid_evidence_id 193 |
