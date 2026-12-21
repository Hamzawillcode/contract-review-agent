# Experiment Log

Records every experiment with its configuration, metrics and actual results (master instructions §8).
A result is recorded only after the experiment has actually run. Results are never estimated or made up.

_Last updated: 2026-12-17 (Phase 1.3 in progress)_

- **Phase 1.1 (2026-12-16):** no experiments, as the phase brief requires. Only functional tests and demonstration runs were done. They are recorded in `PHASE_STATUS.md` and in `docs/learning/02_Retriever_Development.pdf`.
- **Phase 1.2 (2026-12-17):** retrieval evaluation and optimization on CUAD, EXP-001 to EXP-012 below. Full analysis: `docs/learning/03_Retriever_Evaluation_and_Optimization.pdf` and `docs/evaluation/01_Retriever_Evaluation_Report.pdf`.

## Phase 1.2: common configuration

| Field | Value |
|---|---|
| Code | No git commits yet (owner's instruction). Runs record `code_sha256` (SHA-256 over `src/`, `config/`, `pyproject.toml`, `uv.lock`). Final test runs: `22f22dce116b606c…` |
| Data | CUAD v1, 510 contracts; dataset `cuad-retrieval-v1` (`data/eval/cuad_retrieval_v1/`, rebuilt by `uv run cra eval dataset`): 6,702 contract-setting queries, 123 corpus-setting queries |
| Split | `cuad-split-v1` (`config/eval/cuad_split_v1.json`), by contract: test = CUAD official 102; dev = 102 drawn with seed 20261217; train = 306 (unused). SHA-256 `d0b594500018…` |
| Ground truth | `relevance-v1`: a chunk is relevant if it overlaps an expert span by ≥ 1 character (binary) |
| Systems | A BM25, B Dense (BGE + pgvector), C Hybrid (RRF), D C + cross-encoder; all from one production `HybridRetriever.search` call per query |
| Metrics | Contract setting: Recall@1/3/5/10, Hit@1/5, MRR@10, nDCG@5/10, SpanRecall@5. Corpus setting: Precision@1/5/10, Recall@30, MRR@10, nDCG@10. Latency per stage (median, p95), warm; cold start separately |
| Uncertainty | Contract-cluster bootstrap, 2,000 resamples, seed 0, 95%; paired differences for comparisons |
| Decision rules (fixed before results) | Primary Recall@5 (contract, dev); guards MRR@10 and nDCG@5. Keep iff the primary improves significantly and no guard drops significantly. Latency-only change: keep iff none of the three drops significantly (rule set before E40) |
| Hardware / software | Apple M4 (10 cores, 17.2 GB), MPS; Python 3.13.18, torch 2.15.0, sentence-transformers 6.3.0, bm25s 0.3.17, PostgreSQL 17.8 + pgvector 0.8.1 |
| Outputs | `experiments/retrieval/runs/<run>/` (`retrieval.jsonl.gz` raw ranked lists, `metrics_per_query.csv`, `per_category.csv`, `summary.json`, `run.json`); tables and figures in `experiments/retrieval/report/` (`uv run --group docs python scripts/eval_report.py`) |

### EXP-001: Evaluation dataset build

| Field | Value |
|---|---|
| Date | 2026-12-17 |
| Command | `uv run cra eval split`, then `uv run cra eval dataset` |
| Results | All 13,823 CUAD spans have exact offsets; all 34,264 chunk offsets verified. Spans: 98.5% inside one chunk, 199 split across chunks, 2 in dropped title lines. Queries per split: train 4,086, dev 1,372, test 1,244; 2 queries (1 train, 1 test) have no relevant chunk and are excluded. Leak check passed |
| Output | `data/eval/cuad_retrieval_v1/` (git-ignored), card copied to `experiments/retrieval/dataset_card.json` |

### EXP-002: E00 baseline, dev (Phase 1.1 configuration, verbatim CUAD question)

| Field | Value |
|---|---|
| Command | `uv run cra eval run experiments/retrieval/configs/E00_baseline_dev.toml` |
| Results (Recall@5 / MRR@10 / nDCG@5, median ms) | random 0.140 / 0.096 / 0.089; A 0.593 / 0.516 / 0.506, 5.8; B 0.539 / 0.476 / 0.461, 18.9; C 0.617 / 0.543 / 0.532, 25.1; D 0.554 / 0.467 / 0.460, 171.1 |
| Observations | D significantly worse than C (Recall@5 −0.063 [−0.091, −0.032]; worse on 258 queries, better on 118). B < A significantly. C > A significantly (+0.023). Parties and Document Name near random for all systems. Cold start: BGE 3.1 s, cross-encoder 1.9 s, first query 300 ms |

### EXP-003: Query formulation (E01 `category_description`, E02 `category_name`), dev

| Field | Value |
|---|---|
| Commands | `... E01_formulation-description_dev.toml`, `... E02_formulation-name_dev.toml` |
| Results | E01 Recall@5: A 0.642, B 0.603, C 0.667, D 0.706. D vs E00: +0.152 [+0.131, +0.175]; every system improved significantly. Within E01, D − C = +0.039 [+0.019, +0.061]. E02 vs E01 (D): −0.021 [−0.041, −0.001] |
| Decision | **Kept** `category_description`; E02 rejected |

### EXP-004: BM25 k1 × b grid (E10), dev, BM25 only

| Field | Value |
|---|---|
| Command | `... E10_bm25-grid_dev.toml` (sweep k1 ∈ {0.5, 0.9, 1.2, 1.6, 2.0} × b ∈ {0.25, 0.5, 0.75, 1.0}) |
| Results | Recall@5 range about 0.631–0.645; default (1.2, 0.75) 0.642; best (0.5, 1.0) +0.003 [−0.004, +0.010], with MRR@10 −0.008 (significant) |
| Decision | Rejected; defaults kept |

### EXP-005: Stopwords and negations (E11, E13), dev

| Field | Value |
|---|---|
| Code change | `retrieval/bm25.py`: explicit options `en`, `en_keep_negations` (keeps "no", "not"), `""`; unknown values now raise an error |
| Results | Keep negations: −0.001 (n.s.; 5 queries changed). No stopwords: BM25 +0.013 [+0.002, +0.024] (significant). E13 pipeline: C −0.002, D +0.001 (both n.s.) |
| Decision | Rejected (component-only gain); `stopwords = "en"` kept |

### EXP-006: No stemming (E12), dev

| Results | BM25 Recall@5 −0.039 [−0.052, −0.025] | Decision | Rejected |
|---|---|---|---|

### EXP-007: Dense: no query instruction (E20), exact search (E21), dev

| Field | Value |
|---|---|
| Results | No instruction: dense Recall@5 −0.017 [−0.027, −0.007]. Exact search: 1,372 / 1,372 ranked lists identical (per-contract search is already exact) |
| Decision | Rejected; no change |

### EXP-008: RRF k, weights, depth (E30, E31, E32), dev, hybrid only

| Field | Value |
|---|---|
| Results | k ∈ {1, 10, 30, 100}: best k = 10, +0.006 (n.s.); k = 1 worse. Dense weight ∈ {0.5, 0.75, 1.5}: best 0.5, +0.007 (n.s.). Depth (9 combinations): best BM25 10 / dense 100, +0.007 (n.s.) |
| Decision | Rejected; k = 60, weights 1 / 1, depth 50 / 50 kept |

### EXP-009: Cross-encoder pool size (E40), dev

| Field | Value |
|---|---|
| Command | `... E40_rerank-candidates_dev.toml` (candidates ∈ {5, 10, 20, 50}; 30 = E01) |
| Results (D Recall@5 / MRR@10 / rerank-stage median ms) | 5: 0.667 / 0.582 / 37; 10: 0.693 / 0.602 / 66; 20: 0.703 / 0.606 / 121; 30: 0.706 / 0.605 / 138; 50: 0.709 / 0.606 / 223. Paired vs 30: 10 → Recall@5 −0.013 (significant); 20 → −0.004, +0.001, +0.000 (all n.s.); 50 → +0.003 (n.s.) |
| Decision | **Kept 20** (latency rule). `config/retrieval.toml` and `config.py` changed 30 → 20; baseline experiment files pin 30 |

### EXP-010: Final test, contract setting (E90 baseline, E91 optimized)

| Field | Value |
|---|---|
| Commands | `... E90_baseline_test.toml`, `... E91_optimized_test.toml` (run once, after all dev decisions) |
| Results E90 (Recall@5 / MRR@10 / nDCG@5) | A 0.601 / 0.520 / 0.510; B 0.536 / 0.466 / 0.453; C 0.608 / 0.545 / 0.528; D 0.538 / 0.463 / 0.450 |
| Results E91 | A 0.652 / 0.565 / 0.557; B 0.608 / 0.530 / 0.517; C 0.656 / 0.595 / 0.575; **D 0.685 / 0.597 / 0.587**; D Hit@5 0.754, Recall@10 0.776 |
| Paired E90 → E91 (Recall@5) | A +0.051, B +0.072, C +0.048, D +0.146 [+0.125, +0.167]; all significant |
| Within E91 | B − A −0.044*; C − A +0.005 (n.s.), MRR +0.030*; D − C +0.028*, MRR +0.002 (n.s.) |
| Latency (test) | Rerank stage median 150 → 125 ms, p95 222 → 156 ms; pairs 26.6 → 18.7 |
| Observations | Dev and test Recall@5 agree within 0.02 for every system. D below C in 22 of 40 test categories (gains concentrated in Agreement Date, Document Name, Effective Date, Parties) |

### EXP-011: Final test, corpus setting (E95 baseline, E96 optimized)

| Field | Value |
|---|---|
| Results | 40 evaluable category queries (Price Restrictions absent from test). D Precision@1 0.400 → 0.675 (+0.275*), Precision@5 0.430 → 0.535*. C Precision@1 0.625 → 0.575 (n.s.). D's Recall@30 is capped by its pool (30 / 20) |

### EXP-012: HNSW vs exact search (E97, no labels)

| Field | Value |
|---|---|
| Command | `uv run cra eval ann` (re-run with `--overwrite` after adding the filtered scope; the first output is kept as `ann.first-run-unfiltered-only.json`) |
| Results | Whole corpus: ANN recall@10 0.928 / 0.962 / 0.979 at ef_search 40 / 100 / 200; 3.7–4.7 ms vs 76 ms exact. Filtered to 102 contracts: 1.000 at every ef_search (iterative scan); about 15 ms, same as exact. One contract: exact plan |
| Decision | ef_search = 100 kept |

## Phase 1.3: common configuration (generator)

| Field | Value |
|---|---|
| Code | No git commits (owner's instruction). Each run's `run.json` records the settings fingerprint, prompt SHA-256s, schema version, dataset file hashes and package versions |
| Data | Dataset `cuad-generation-v1` (`data/eval/cuad_generation_v1/`, git-ignored; rebuilt by `uv run cra gen dataset`). Dev = 161 examples from the Phase 1.2 dev contracts; test = 203 examples from the 306 reserved contracts. The Phase 1.2 test split (102 official CUAD test contracts) is not used |
| Inputs / references | `inputs.jsonl` (question only) and `evidence.jsonl` (chunk ids) go to the generator; `references.jsonl` (answers, spans, relevant chunks) is read only by scoring and the judge |
| Evidence settings | **oracle**: the chunks that contain the expert span (at most 5, in document order); unanswerable examples get the retriever's top 5 instead. **retrieved**: production retriever D (hybrid + rerank) top 5 for `"<category>. <description>"` |
| Generator | `gemini-2.5-flash` requested; **served by `gemini-3.5-flash-lite`** (recorded per call). temperature 0.2, max_output_tokens 2048, thinking_budget 0, seed 1234 (`config/generation.toml`) |
| Judge | Same requested model, served by the same model; temperature 0, thinking_budget -1 (dynamic), seed 7. Two calls per answered example: grounding (no reference shown) and correctness (reference shown) |
| Uncertainty | Contract-cluster bootstrap, 2,000 resamples, seed 0, 95%; paired differences for comparisons |
| Decision rules | `experiments/generation/DECISION_RULES.md` (written before any G01 output; amendment 1 written before any G01 score) |
| Outputs | `experiments/generation/runs/<config>-<evidence>/` (`outputs.jsonl`, `run.json`, `judge.jsonl`, `scores.json`, `per_example.jsonl`); tables and figures in `experiments/generation/report/` (`uv run --group docs python scripts/gen_report.py`) |

### EXP-101: Generation evaluation dataset

| Field | Value |
|---|---|
| Date | 2026-12-17 |
| Command | `HF_HUB_OFFLINE=1 uv run cra gen dataset` (seed 20261218) |
| Sampling | Per category: dev 3 answerable + 1 unanswerable; test 4 + 1. An answerable example needs an expert span; short-answer categories also need the CUAD CSV answer to appear in the span text |
| Results | Dev 161 examples (121 answerable: 21 short, 100 clause; 40 unanswerable), 78 contracts. Test 203 (164 answerable: 28 short, 136 clause; 39 unanswerable), 146 contracts. Relevant chunk in retrieved top 5: dev 0.711, test 0.744; top 10: 0.826, 0.817. Oracle chunks per example 1.50 (dev), 1.59 (test) |
| Observations | Exclusions are mostly CUAD inconsistencies between the CSV answer and the highlighted text (for example CSV 7/7/99 vs "7th day of September, 1999"); counted by reason in the dataset card |

### EXP-102: Quotation verifier check (no API)

| Field | Value |
|---|---|
| Command | `uv run cra gen verifier-check` → `experiments/generation/verifier_check.json` |
| Data | 193 expert spans (dev), each submitted unchanged and in 10 altered forms |
| Results | Unchanged 193/193 exact. Harmless changes accepted: wrapped in quotes 193 typography, curly quotes 68 typography, whitespace collapsed 62 whitespace. Meaning changes rejected: word deleted 185, word swapped 185, digit changed 94, "shall"→"shall not" 102, "may"→"shall" 25 (all `altered`). Wrong excerpt 96 `wrong_chunk`; label E99 193 `invalid_evidence_id`. Every variant gave its expected status |
| Note | A count below 193 means the edit did not apply to every span: spans under 6 words (word deleted or swapped), no digit, no "shall" or "may", no straight quote or whitespace run to change, or no second excerpt without the quote (wrong excerpt) |

### EXP-103: Model availability, serving model and quota

| Field | Value |
|---|---|
| Date | 2026-12-17 |
| Commands | `uv run cra gen models`; one-request probes per model (script in the session scratchpad, not part of the project) |
| Results | See `TECH_STACK_NOTES.md`, "Gemini models on this API key". Requests for `gemini-2.5-flash` are served by `gemini-3.5-flash-lite` (370/370 cached replies). The daily free-tier limit for that bucket is 500 requests, shared by generator and judge; it was reached at 23:26 IST |
| Consequence | Runs stop with status `incomplete (quota exhausted ...)` and resume after the reset. `DECISION_RULES.md` amendment 1: dev decisions use API-free metrics |

### EXP-104: G00 baseline (dev, both evidence settings)

| Field | Value |
|---|---|
| Config | `experiments/generation/configs/G00_baseline.toml`: prompt v1-baseline, JSON described in the prompt (no response schema), default context (5 chunks max, headings and pages shown, title hidden), verification policy report, no reflection |
| Command | `HF_HUB_OFFLINE=1 uv run cra gen run experiments/generation/configs/G00_baseline.toml`, then `cra gen score` |
| Results, oracle (n=161) | Span hit 0.802 [0.731, 0.872] (n=121). Short answers EM 0.524, F1 0.761 (n=21). Quotes verified 0.872, exact 0.741 (n=114 examples with citations); 201 citations: 138 exact, 34 whitespace, 24 elided, 2 altered, 3 fabricated. Correct abstention 0.875 (n=40); incorrect abstention 0.107 (n=121). Schema valid 1.000. 757 input + 297 output tokens; latency median 4.20 s, p95 12.47 s |
| Results, retrieved (n=161) | Span hit 0.872 [0.800, 0.940] (n=86, only examples whose relevant chunk was retrieved). EM 0.368, F1 0.594 (n=19). Quotes verified 0.896, exact 0.797 (n=100). Correct abstention 0.778 (n=72); incorrect abstention 0.067 (n=89). Schema valid 0.981 (3 schema errors). 1,302 + 270 tokens; median 6.49 s, p95 13.04 s |
| Judge | 2 of 161 oracle examples judged so far (quota). Judge results will be added when judging is complete |
| Observations | Span hit is not comparable across settings: the retrieved population contains only the examples where retrieval succeeded. "Elided" quotes (the model joined two passages with "...") are the most common verification failure |

### EXP-105: G04 verified generation (enforce), dev, both settings (2026-12-18)

- Config `experiments/generation/configs/G04_enforce.toml`: G00 plus `verification_policy = "enforce"`. Built on G00, not G02, because the free quota did not allow finishing G01/G02. Every request was a cache hit (322 hits, 0 API calls): the generation is identical to G00, only the policy differs.
- Results: `experiments/generation/runs/G04-*/scores.json`; summarized in the results PDF.

### EXP-106: G01 prompt v2 (partial, 53 of 161 oracle examples)

- Paired with G00 on the same 53 examples (cached outputs, no new calls): span hit 0.800 -> 0.875 (n=40), quote verified 0.842 -> 0.987 (n=38), F1 0.761 -> 0.703 (n=21), EM 0.524 -> 0.429, correct abstention 0.846 -> 0.769 (n=13), incorrect abstention 0.050 -> 0.100, schema valid 1.000 -> 0.962.
- Decision: mixed guards on a small partial sample, not adopted. The agent uses the dev-measured v1 configuration (G05).

### EXP-107: judge models and quotas (2026-12-18)

- `gemini-3.5-flash` (served by `gemini-3.6-flash`) and `gemini-4-hydrogen`: 20 requests per day and 5 per minute on the free tier (quota ids `GenerateRequestsPerDayPerProjectPerModel-FreeTier` = 20, per-minute = 5). An attempt to judge G00 with gemini-3.5-flash stopped after 1 example.
- Decision: the main judge stays `gemini-2.5-flash` (served by the generator's model, so self-preference is possible); `gemini-3.5-flash` judges a seeded sample of 9 agent answers as a consistency check.

### EXP-108: G05 self-reflection, dev, both settings (2026-12-18)

| Field | Value |
|---|---|
| Question | Does a verifier-triggered revision step (up to 2 revisions) recover the answers that enforcement alone (G04) turned into abstentions? |
| Configuration | `experiments/generation/configs/G05_reflection.toml`: G00 prompt v1 + verification_policy enforce + reflection mode verifier, max_revisions 2. Generator `gemini-2.5-flash` requested, served `gemini-3.5-flash-lite` |
| Data | `cuad-generation-v1` dev, 161 questions, oracle and retrieved evidence |
| Command | `cra gen run experiments/generation/configs/G05_reflection.toml --retry-errors`; `cra gen score experiments/generation/runs/G05-oracle experiments/generation/runs/G05-retrieved --original`; `python scripts/gen_report.py` |
| Results | Oracle: span hit 0.876 (G04 0.802), quote verified 1.000, F1 0.761 (G04 0.647), incorrect abstention 0.107 (G04 0.174). Retrieved: span hit 0.965 (G04 0.872), quote verified 1.000, incorrect abstention 0.034 (G04 0.101). Paired vs G04: span hit +0.074\* / +0.093\*, incorrect abstention −0.066\* / −0.067\*. 21 examples revised per setting; 1.14 calls/example; tokens/example 1,414 / 1,988 (G00 1,055 / 1,573). 0 API errors. Tables: `experiments/generation/report/` |
| Observations | Reflection fixes the quote instead of dropping the answer. G05 is retained by the decision rules and is the agent's configuration. `gen_report.py` now marks partial runs (G01, 53/161) as "incomplete, not adopted" instead of letting a partial paired comparison read as "retained" |

### EXP-109: end-to-end agent, RAG vs long context, CUAD test (2026-12-18)

| Field | Value |
|---|---|
| Question | How well does the full agent extract clauses, score risk and draft verifiable redlines, and how do RAG and long-context modes compare on quality, cost and latency? |
| Configuration | `config/agent.toml`: retrieval D (top 5 of 20), G05 generator settings, playbook v1 (18 rules), max concurrency 4. Long context: whole contract in one call, same verifier/playbook/drafter, no revision loop. Pricing assumption $0.30 / $2.50 per 1M tokens |
| Data | 5 contracts from the CUAD test split (seed 20261218), 41 clause types each: 205 decisions per mode, 43 present in CUAD |
| Command | `cra agent eval --contracts 5 --modes rag,long_context --split test --seed 20261218 --run E2E-v1`; `cra agent judge E2E-v1 --mode rag`; `cra agent judge E2E-v1 --mode rag --model gemini-3.5-flash --sample 9 --tag check --workers 2`; `cra agent score E2E-v1`; `python scripts/agent_report.py experiments/agent/runs/E2E-v1` |
| Results | RAG / long context: clause P 0.717 / 0.792, R 0.884 / 0.884, F1 0.792 / 0.835; hallucinated-clause rate 0.093 / 0.062; span hit 0.816 / 0.868; final quotes verified 1.000 / 1.000 (first reply 0.800 / 0.945); risk-flag F1 0.923 / 0.919; risk MAE 2.9 / 1.8; band agreement 0.80 / 1.00; redlines 17 / 15 (amend verified 10/11, 10/10); latency median 165.3 / 6.6 s; calls 47.8 / 4; cost $0.0332 / $0.0119 per contract; 0 errors. Judge (RAG, 53 clauses, served gemini-3.5-flash-lite): faithfulness 0.986, unsupported 0.038, relevance 0.976, correctness 0.908 (n=38). Check (served gemini-3.6-flash, 9 clauses): unsupported-claim agreement 1.000, correctness agreement 5/5, faithfulness diff 0.028. Raw: `experiments/agent/runs/E2E-v1/` |
| Observations | Long context won on these short contracts (≈240–16,600 tokens). 6 of 25 false positives are answers that say the clause is absent but cite a verified quote of the excluding clause (presence-rule flaw; fix not measured). Long context lost 3 true positives to enforcement (no revision loop). First judge run crashed: worker threads shared the store's DB connection; fixed by reading chunk text before the thread pool (regression test `test_judge_reads_chunk_text_before_the_thread_pool`) |
| Next steps | Presence field in the answer schema; reflection in long-context mode; larger sample and long contracts once billing is enabled |

**HITL demo (2026-12-18):** `cra agent review cuad-precigen-inc-01-22-2020-ex-99-1-joint-filing-agreement --mode rag --thread demo-hitl-precigen`, then `cra agent approve demo-hitl-precigen --reject R-no-liability-cap --edit "R-no-governing-law=…"`, resumed from the PostgreSQL checkpoint. Report: `outputs/agent/demo-hitl-precigen/report.md`.

**Results PDF:** `docs/results/Contract_Review_Agent_Results.pdf` (source `.md` alongside).

### EXP-110: presence check and long-context revision, same 5 test contracts (2026-12-18)

| Field | Value |
|---|---|
| Question | Do (a) a presence check (one structured call per contract over the claimed clauses, their CUAD definitions, answers and verified quotes) and (b) one revision call for long-context quotes that fail verification fix the two error classes EXP-109 found? |
| Configuration | `config/agent.toml`: `[presence_check] enabled = true` (prompt `presence-v1`, `src/contract_review/agent/presence.py`); `[long_context] max_revisions = 1`. Everything else as EXP-109; extraction calls replayed from the response cache |
| Data | The same 5 test contracts as EXP-109 (seed 20261218). **Caveat:** the check targets an error class found on these contracts, so this is an optimistic, in-sample measurement; EXP-111 measures it on fresh contracts |
| Command | `cra agent eval --contracts 5 --modes rag,long_context --split test --seed 20261218 --run E2E-v2`; `cra agent score E2E-v2`; `python scripts/agent_report.py experiments/agent/runs/E2E-v2 --baseline E2E-v1` |
| Results | RAG: F1 0.792 → **0.844** (P 0.717 → 0.809, R 0.884 unchanged), FP 15 → 9, hallucinated-clause rate 0.093 → 0.056, risk-flag F1 0.923 → 0.947, risk MAE 2.9 → 1.8. The check withdrew 6 clause types, all CUAD-absent (0 true positives lost). Long context: F1 0.835 → **0.879** (P 0.792 → 0.833, R 0.884 → 0.930); revision ran on 2 contracts (3 clause types) and recovered 2 true positives; the check withdrew 2, both CUAD-absent. Cost per contract: RAG $0.0332 → $0.0350, long context $0.0119 → $0.0151; check call median 3.4 s (RAG) / 2.8 s (long context). Table: `experiments/agent/runs/E2E-v2/report/vs_E2E-v1.md` |
| Observations | Withdrawn: 6 negated clauses (e.g. "does not contain a stipulation in favour of a Third Party") and 2 off-subject quotes (an assignment restriction as Non-Transferable License; "no further obligations" as Post-Termination Services). Wall-clock latency of this run is not meaningful (cache replay); use EXP-109 latency plus the check's own seconds |

### EXP-111: held-out and long-contract checks of the E2E-v2 agent

| Field | Value |
|---|---|
| Date | 2026-12-18 (1 contract) and 2026-12-19 (the rest) |
| Phase | Stage 2/3 evaluation |
| Question | (a) Does the presence check hold up on contracts it was not designed on? (b) How do RAG and long context compare on long contracts? (c) What does the judge say about long-context answers? |
| Configuration | E2E-v2 configuration unchanged (presence check on, long-context max_revisions 1, G05 generator settings); `gemini-2.5-flash` requested, `gemini-3.5-flash-lite` served; cost at $0.30 / $2.50 per million tokens |
| Data | `E2E-v2-fresh`: the next 5 test contracts in the seeded order (`--skip 5`), 205 decisions per mode, 53 present. `E2E-v2-long`: the 3 longest test contracts (goosehead, harpoon, grantierra; first long-context call 77.0k / 67.0k / 70.8k prompt tokens), 123 decisions per mode, 66 present. Judge: seeded 20-answer sample of E2E-v2 long-context answers |
| Command | `cra agent eval --contracts 5 --skip 5 --modes rag,long_context --split test --seed 20261218 --run E2E-v2-fresh`; `cra agent eval --documents <3 longest> --modes rag,long_context --split test --run E2E-v2-long`; `cra agent judge E2E-v2 --mode long_context --sample 20`; `cra agent score <run>`; `python scripts/agent_report.py experiments/agent/runs/<run>`; `python scripts/latency_audit.py <run> <replay>` |
| Results (a) | Held out, RAG: F1 0.768 (P 0.826, R 0.717), hallucinated-clause rate 0.053. Long context: F1 0.907 (P 0.891, R 0.925), rate 0.039. Presence check: RAG withdrew 10, of which 7 were CUAD-absent and 3 CUAD-present (F1 0.752 → 0.768, rate 0.099 → 0.053, recall 0.774 → 0.717). Long context withdrew 1, which was CUAD-absent (F1 0.899 → 0.907). Risk-flag F1 0.810 / 0.913. Cost $0.0362 / $0.0190 per contract |
| Results (b) | Long contracts: F1 RAG 0.730 (P 0.857, R 0.636) vs long context 0.833 (P 0.833, R 0.833). Hallucinated-clause rate 0.123 vs 0.193. RAG context hit 0.500. Risk-flag F1 0.579 vs 0.750; band agreement 0.00 vs 1.00. Cost **$0.0569 RAG vs $0.0750 long context** (the result flips). The long-context revision ran on all 3 and resent the whole contract, which is $0.0263 of the $0.0750 |
| Results (c) | Long-context judge (n = 18 scored, 14 with correctness, 3 judge-call errors): faithfulness 1.000, unsupported 0.000, relevance 0.931, correctness 0.964 |
| Latency | 2026-12-19: 382 calls, 149 retries, 64 min of backoff (Gemini 503 "high demand"). The cache-replay audit gives medians of wall clock / summed retry waits / summed successful call time: fresh RAG 178 / 523 / 83 s, fresh long context 36 / 60 / 22 s, long RAG 190 / 433 / 121 s, long long-context 217 / 135 / 65 s. E2E-v1 (approximate, from the E2E-v2 replay minus check and revision calls): RAG 165 / 544 / 48 s, long context 6.6 / 0 / 8 s. RAG's latency was mostly rate-limit waiting |
| Observations | The 3 wrong withdrawals: in 2 (ebix IP Ownership Assignment, ideanomics Revenue/Profit Sharing) the extraction's own answer said "No" and quoted a passage other than the expert span. The third (impco Expiration Date) is CUAD's convention that an indefinite term is an Expiration Date clause. The harpoon long-context run failed once (HTTP 503 on all 6 attempts); the record is kept in `E2E-v2-long/failed/` and the contract was run again, successfully. The OpenAI provider was added on 2026-12-18 but not used: the account had no credit (HTTP 429 `insufficient_quota` / `credit_balance_exhausted`) |
| Files | `experiments/agent/runs/{E2E-v2-fresh,E2E-v2-long}/` (records, `scores.json`, `report/summary.md`, `report/latency_audit.md`), `experiments/agent/runs/E2E-v2/judge-long_context.jsonl`, `experiments/agent/runs/E2E-v1/report/latency_audit.md` |
| Next steps | A cheaper long-context revision (send only the excerpts around failed quotes); a presence-check prompt aligned with CUAD's conventions; more contracts with billing |

## Entry template

### EXP-NNN: <short title>

| Field | Value |
|---|---|
| Date | YYYY-MM-DD |
| Phase | |
| Question | What this experiment tests |
| Configuration | Git commit hash; models and versions; key parameters; random seed |
| Data | Dataset, split and sample size (for example, CUAD v1 with N contracts) |
| Metrics | What is measured, and how |
| Command | The exact command to reproduce the run |
| Results | Actual numbers, plus the path to the raw output files |
| Observations | Interpretation, surprises and error analysis |
| Next steps | |
