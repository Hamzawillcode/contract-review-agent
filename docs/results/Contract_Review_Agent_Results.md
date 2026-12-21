# Results Report

<div class="title-page" markdown="1">

<p class="subtitle">Contract Review Agent · results, metrics, achievements and limitations</p>

| | |
|---|---|
| System | LangGraph agent over Gemini, PostgreSQL + pgvector, BM25, a cross-encoder reranker and a code-based quotation verifier, traced in LangSmith |
| Task | Extract 41 CUAD clause types, score risk against a configurable playbook, draft redlines, route them to a lawyer for approval |
| Dataset | CUAD v1: 510 expert-labelled commercial contracts, 41 clause types, contract-level split train 306 / dev 102 / test 102 |
| Retrieval (test, 1,243 queries) | Hybrid BM25 + pgvector + RRF + cross-encoder: Recall@5 **0.685**, MRR@10 **0.597** (baseline 0.538 / 0.463) |
| Generation (dev, 161 questions) | Verifier + self-reflection: quotes verified **1.000**, span hit **0.876** oracle / **0.965** retrieved |
| End to end (5 test contracts, 205 clause decisions) | Clause F1 **0.792** RAG / **0.835** long context; risk-flag F1 **0.923** / **0.919**; every final quote verified |
| RAG vs long context, short contracts | Long context **2.8× cheaper** ($0.0119 vs $0.0332 per contract) and faster (6.6 s vs 165.3 s median wall clock, mostly RAG's free-tier rate-limit waits; model time 8 s vs 48 s summed) |
| RAG vs long context, long contracts (3, 67–77k tokens) | The cost result **flips**: long context $0.0750 vs RAG $0.0569 per contract. Long context stays more accurate: F1 **0.833** vs **0.730** |
| After error-analysis fixes (same 5 contracts, in-sample) | Presence check + long-context revision: clause F1 **0.844** RAG / **0.879** long context; 8 false positives withdrawn, 0 true positives lost |
| Held out (5 fresh test contracts) | Clause F1 **0.768** RAG / **0.907** long context. The presence check cut RAG's hallucinated-clause rate 0.099 → **0.053**, but also withdrew 3 true clauses |
| Tests | 189 automated tests pass |
| Date | 2026-12-19 |

</div>

<div class="toc-page" markdown="1">

[TOC]

</div>

## 1. Summary

Every number in this report was measured. Where something was not run, the report says so.

**What works**

- **Retrieval.** The full pipeline (BM25 + BGE/pgvector, fused by RRF, reranked by a cross-encoder) is the best of the four retrievers on the held-out test split: Recall@5 0.685 [0.647, 0.722] on 1,243 queries. Dev tuning raised it by +0.146 over the baseline.
- **Quotation verifier.** It accepted all 323 harmless variants of 193 expert spans (whitespace, curly quotes, surrounding quote marks). It rejected all 591 altered ones (negation, a changed digit, a deleted or swapped word). It flagged all 289 citations with a wrong or invalid evidence label.
- **Self-reflection.** Enforcing the verifier alone (G04) made answers safer but made the model abstain on clauses it should have answered. Adding a revision step when the verifier finds a problem (G05) recovered those answers: span hit rose by +0.074 (oracle) and +0.093 (retrieved), and wrong abstentions fell by about 0.07. Both changes are significant, and every final quote is verified.
- **Human in the loop.** The graph pauses before finalizing, stores its state in PostgreSQL, and resumes in a new process with the lawyer's decisions (approve, reject or edit). A recorded demo is in Section 9.

**End-to-end agent** on 5 unseen CUAD test contracts, every clause type in each:

| Metric | RAG | Long context |
|---|---:|---:|
| Clause-presence F1 | 0.792 | 0.835 |
| Hallucinated-clause rate (false positives / absent clause types) | 0.093 | 0.062 |
| Risk-flag F1 against the playbook applied to the expert labels | 0.923 | 0.919 |
| Redlines drafted | 17 | 15 |
| Errors on any of the 410 clause decisions | 0 | 0 |

Of the 21 amendment redlines, 20 quote passages that the verifier confirmed are in the contract.

**After the error analysis (E2E-v2, Section 8.2)**

- **Presence check:** one extra call per contract re-checks each clause the agent reports present.
- **Long-context revision:** a revision step for long-context quotes that fail verification.
- **Results on the same 5 contracts (in-sample):** clause F1 rose to 0.844 (RAG) and 0.879 (long context), and the hallucinated-clause rate fell from 0.093 to 0.056 (RAG). All 8 withdrawn clauses are absent in CUAD.
- **Held out (5 fresh test contracts, Section 8.3):** the check still roughly halved RAG's hallucinated-clause rate (0.099 → 0.053) and raised F1 a little (0.752 → 0.768). It also withdrew 3 clauses CUAD marks present, so "0 true positives lost" did not hold out. In long-context mode it made 1 withdrawal, which was correct (F1 0.899 → 0.907).

**What the comparison shows**

- **Short and medium contracts (10 test contracts, up to about 17k tokens):** long context was more accurate and cheaper (2.8× in E2E-v1, 1.9× on the fresh contracts). It was also faster, but most of RAG's wall-clock time was free-tier rate-limit waiting (Section 9).
- **Long contracts (the 3 longest test contracts, 67–77k prompt tokens, Section 8.4):**
    - Long context was still more accurate: F1 0.833 vs 0.730.
    - It cost 1.3× more than RAG: $0.0750 vs $0.0569 per contract. Of that, $0.0263 is the long-context revision call, which resends the whole contract.
    - RAG's weakness on long contracts is retrieval: a relevant chunk reached the model for only half of the present clauses.
- **Latency on long contracts is inconclusive.** On 2026-12-19 Gemini's free tier was overloaded: 149 retries and 64 minutes of backoff in total (Section 9).

**Main weaknesses found** (Section 10):

- **Negated clauses:** 6 of E2E-v1's 25 false positives are answers that say the clause is *absent* (for example "No, no third parties benefit…"). They count as present because they cite a verified quote of the excluding clause.
- **Retrieval misses on long contracts.**

**Main limits:** 13 test contracts in total (no billing, so a 500-request daily quota); a judge from the same model family as the generator; no ground truth for redline quality. Section 11 has the full list.

## 2. Achievements: resume bullets mapped to evidence

| Resume bullet | Implementation | Measured evidence |
|---|---|---|
| Extract 41 clause types from commercial contracts | `config/clause_types.json` (41 CUAD types); `agent/extraction.py`; LangGraph `Send` fan-out, one `extract_clause` per type | 205 clause decisions on 5 test contracts: F1 0.792 RAG / 0.835 long context; macro F1 0.897 / 0.918 |
| Score risks against a configurable playbook | `config/playbook.toml` (18 rules, editable without code); `risk/playbook.py` | Risk-flag F1 0.923 / 0.919; risk-score MAE 2.9 / 1.8 points (0–100); band agreement 0.80 / 1.00 |
| Draft redlines for lawyer approval | `redlines/drafter.py`; `human_review` node with `interrupt()` and `Command(resume=…)` | 32 redlines drafted, 0 errors; 20/21 amendment passages verified as contract text; approve/reject/edit demo |
| Clause-aware chunking | `chunking/clause_chunker.py` (heading and clause boundaries, split long clauses) | 6,437 test chunks; only 36 of 1,243 expert spans cut across chunks |
| Hybrid retrieval with BM25 and pgvector | `retrieval/bm25.py` (bm25s), `retrieval/dense.py` (BGE, pgvector HNSW, PostgreSQL 17) | Test Recall@5: BM25 0.652, dense 0.608, hybrid 0.656 |
| Rank fusion and cross-encoder reranking | `retrieval/fusion.py` (RRF), `retrieval/reranker.py` (MiniLM cross-encoder) | Test Recall@5 0.685, MRR@10 0.597; reranking adds 125 ms median |
| Code-based quotation verifier | `generation/verification.py` (`check_citation`, `enforce`) | 11/11 variant types handled as expected on 193 expert spans; 100% of final agent quotes verified |
| Self-reflection to reduce hallucinated clauses | `generation/generator.py` (verifier-triggered revision, up to 2) | Dev: span hit +0.074\* / +0.093\*, wrong abstentions −0.066\* / −0.067\*. End to end: 14 clause types revised, 1 withdrawn; quotes verified 0.80 → 1.00. Presence check (`agent/presence.py`): hallucinated-clause rate 0.093 → 0.056 (RAG, in-sample); 0.099 → 0.053 held out, with 3 true clauses lost |
| Evaluate on CUAD (510 contracts) | `ingestion/cuad.py`, `evaluation/` (contract-level splits, expert-span ground truth) | Retrieval: 1,243 test queries. Generation: 161 dev questions. Agent: 13 test contracts × 41 types (5 + 5 fresh + 3 longest) |
| Benchmark RAG vs long context on cost and latency | Agent modes `rag` and `long_context`; same verifier, playbook and drafter | Short contracts: $0.0332 vs $0.0119 per contract; 165.3 s vs 6.6 s median (mostly rate-limit waits); 47.8 vs 4 LLM calls. Long contracts: $0.0569 vs $0.0750 (long context costlier); F1 0.730 vs 0.833 |
| Human-in-the-loop workflow | LangGraph `interrupt`, `PostgresSaver` checkpointer, `cra agent approve` | Pause, persist, resume from a new process; decisions recorded in the report |
| LangGraph, Gemini, PostgreSQL, pgvector, BM25, LangSmith | `agent/graph.py`, `generation/llm.py`, `storage/database.py`, `tracing.py` | 223 root traces and 1,091 model-call runs (cache hits included) in LangSmith project `contract-review-agent` over 2026-12-18 and 2026-12-19: evaluation reviews, the HITL demo and standalone judge calls (counted with the LangSmith API on 2026-12-20) |

\* = 95% contract-bootstrap interval excludes zero.

## 3. Architecture

```mermaid
flowchart TD
    A[load_contract<br/>chunks from PostgreSQL] -->|mode = rag| B[retrieve_evidence<br/>41 hybrid searches + rerank]
    A -->|mode = long_context| C[extract_long_context<br/>one call, whole contract]
    B -->|Send x 41| D[extract_clause<br/>generate, verify quotes,<br/>reflect, enforce]
    D --> K[check_presence<br/>one call: does each quote<br/>show the clause type?]
    C --> K
    K --> E[assess_risk<br/>playbook rules]
    E -->|risks with redlines| F[draft_redlines<br/>amend or insert,<br/>quote verified]
    E -->|no redlines| H[finalize<br/>report]
    F --> G[human_review<br/>interrupt: lawyer approves,<br/>rejects or edits]
    G --> H
```

**Data flow (RAG mode)**

1. Retrieval:
    - **Query:** one per clause type, `"<clause type>. <CUAD description>"`.
    - **Candidates:** BM25 over the contract's chunks and pgvector cosine search, each giving its top 50.
    - **Fusion:** Reciprocal Rank Fusion merges the two lists, and the top 20 fused chunks are kept.
    - **Reranking:** the MiniLM cross-encoder re-scores those 20, and the top 5 chunks go to the generator.
2. Generation:
    - The excerpts are labelled E1–E5.
    - Gemini returns a `GroundedAnswer` JSON: answerability, answer, and claims that cite a label and a verbatim quote.
3. Verification and reflection:
    - `check_citation` finds each quote in the cited chunk and maps it to document offsets.
    - If a quote is altered, fabricated or cited to the wrong label, the model is shown the verifier's findings and revises, up to 2 times.
    - `enforce` then removes any citation that still fails. A clause counts as **present** only if a verified quote survives.
4. Presence check (E2E-v2 onwards): one call re-checks each clause reported present from its definition, answer and verified quotes. Clauses whose quotes exclude or deny the clause become absent (Section 8.2).
5. Risk: the playbook turns presence into findings, a 0–100 score and a band.
6. Redlines:
    - Each finding with a redline type is drafted. An amendment must quote the passage it replaces, and that quote is verified.
    - The graph pauses. A lawyer's decision (`approve`, `reject`, or `edit` with new text) resumes it, even days later from another process, because the state is checkpointed in PostgreSQL.

**Long-context mode** replaces steps 1–2 with one call:

- The whole contract goes in, split into labelled excerpts in document order, and the reply covers all 41 types.
- The same verifier, playbook and drafter follow.

**Observability.** With `LANGSMITH_TRACING=true`:

- Each review is a LangSmith trace containing one run per graph node.
- Each Gemini call is an `llm` run carrying token usage.
- Contract text can be hidden from traces with `LANGSMITH_HIDE_INPUTS` / `LANGSMITH_HIDE_OUTPUTS`.

## 4. Evaluation setup

| Item | Setting |
|---|---|
| Ground truth | CUAD v1 expert annotations: for each (contract, clause type), the highlighted spans, or none when the clause is absent |
| Splits | Contract-level: CUAD's official test split (102 contracts), a seeded dev split (102) and train (306). Tuning used dev only; test was scored once per stage |
| Retrieval evaluation | 1,243 test (contract, clause type) queries whose expert span exists. A chunk is relevant if it overlaps an expert span |
| Generation evaluation | `cuad-generation-v1` dev: 161 questions from 78 dev contracts (21 short-answer, 100 clause, 40 unanswerable). Two evidence settings: **oracle** (the relevant chunks) and **retrieved** (pipeline top 5) |
| Agent evaluation | Test split only, all 41 clause types per contract. **E2E-v1 / E2E-v2:** 5 contracts (seed 20261218), 205 decisions per mode, 43 present in CUAD. **E2E-v2-fresh:** the next 5 in the same seeded order, 205 decisions, 53 present. **E2E-v2-long:** the 3 longest test contracts, 123 decisions, 66 present |
| Generator model | `gemini-2.5-flash` requested; Google's free tier served `gemini-3.5-flash-lite` (recorded per call) |
| Judge models | Main: same model (served `gemini-3.5-flash-lite`): all 53 RAG answers of E2E-v1 and a seeded 20-answer sample of E2E-v2 long-context answers. Check: `gemini-3.5-flash` (served `gemini-3.6-flash`) on a seeded 9-clause sample |
| Agent configuration | Retrieval D, top-k 5 from 20 candidates; prompt v1; verifier enforce; reflection up to 2 revisions; max concurrency 4 |
| Cost | Estimated at $0.30 input / $2.50 output per million tokens, the list price of the served model. Billed cost was $0 (free tier) |

**Metric definitions**

- **Clause presence:**
    - A clause type is predicted present when the final answer keeps at least one verified quote.
    - Precision, recall and F1 are computed over (contract, clause type) decisions.
    - **Hallucinated-clause rate** = false positives / clause types absent in CUAD.
- **Span hit:** for clauses found correctly, a verified quote's document offsets overlap an expert span.
- **Context precision / context hit:** these measure context relevance, one leg of the RAG Triad.
    - Precision is the share of chunks shown to the model that overlap an expert span.
    - Hit means at least one shown chunk overlaps an expert span.
- **Risk flags:** the playbook is applied twice, to the agent's presence decisions and to the CUAD labels, and the fired rules are compared. This measures how much extraction error changes the risk output. It does not test whether the policy itself is good legal advice.
- **Judge metrics (model opinion, not ground truth):**
    - Faithfulness: the share of claims the judge finds supported by the excerpts.
    - Answer relevance: a 1–5 score mapped to 0–1.
    - Correctness: agreement with the CUAD expert text, judged only where CUAD has a span.

## 5. Retrieval results (test split)

*1,243 queries; 95% bootstrap intervals in brackets. Configuration tuned on dev.*

{{include experiments/retrieval/report/tables/test_optimized.md}}

**Baseline → optimized** (verbatim CUAD question → category name + description; 30 → 20 rerank candidates):

{{include experiments/retrieval/report/tables/test_baseline_vs_optimized.md}}

**Latency by stage:**

{{include experiments/retrieval/report/tables/test_latency.md}}

**Chunking diagnostics:**

{{include experiments/retrieval/report/tables/test_chunking.md}}

![Recall at k](../../experiments/retrieval/report/figures/test_recall_at_k.svg)

## 6. Quotation verifier

The verifier was tested against controlled edits of real expert spans. Harmless differences must pass and meaning-changing edits must fail.

{{include experiments/generation/report/verifier_check.md}}

All 11 variant types gave the expected outcome on every span.

## 7. Generator, verification and self-reflection (dev)

*161 dev questions. G00: baseline prompt v1. G04: G00 with failed citations removed (enforce). G05: G04 plus a revision step whenever the verifier finds a problem, up to 2 revisions. EM and F1 apply to the 21 short-answer questions.*

**Oracle evidence**

{{include experiments/generation/report/dev_main_oracle.md}}

**Retrieved evidence**

{{include experiments/generation/report/dev_main_retrieved.md}}

**Paired step decisions**

{{include experiments/generation/report/dev_steps.md}}

**Outcomes**

{{include experiments/generation/report/dev_outcomes.md}}

**Cost of each step**

{{include experiments/generation/report/dev_efficiency.md}}

**What the numbers show**

- **Enforce alone (G04) is too blunt.**
    - It guarantees verified quotes (0.872 → 1.000).
    - When the model's only quote was slightly altered, removing it turned a correct answer into an abstention: oracle wrong abstentions rose from 0.107 to 0.174.
    - The decision rules therefore reject G04.
- **Reflection (G05) fixes the quote instead of dropping the answer.**
    - Wrong abstentions return to the baseline (oracle 0.107) or fall below it (retrieved 0.067 → 0.034).
    - Span hit rises to 0.876 / 0.965.
    - Every quote verifies.
    - The cost is 1.14 calls per question and about 30% more tokens.
    - The agent uses G05.
- **The v2 prompt (G01) was not adopted.**
    - It reached only 53 of 161 oracle questions before the quota ran out.
    - On those 53 it was mixed: span hit and quote accuracy improved, while F1 and schema validity dropped.

## 8. End-to-end agent: RAG vs long context (test)

*5 CUAD test contracts, 41 clause types each, both modes on the same contracts.*

{{include experiments/agent/runs/E2E-v1/report/summary.md}}

![RAG vs long context](../../experiments/agent/runs/E2E-v1/report/rag_vs_long_context.svg)

**Judge consistency check** (seeded sample of 9 RAG clauses judged by a second, larger model):

{{include experiments/agent/runs/E2E-v1/report/judge_agreement.md}}

### 8.1 Interpretation

- **Accuracy:**
    - Both modes find 38 of the 43 clauses CUAD marks present (recall 0.884).
    - Long context makes 5 fewer false-positive calls (10 vs 15), which explains its higher precision and F1.
    - With 43 positives, a 5-decision difference is not a statistically established gap.
- **Self-reflection's effect:**
    - RAG's first replies had 20% unverifiable quotes. After reflection and enforcement, none remain.
    - Reflection revised 14 clause types and withdrew 1. The false-positive count moved only from 16 to 15.
    - So the main gain is that every reported clause is backed by a verbatim, located quote. The gain is not a large cut in false positives: false positives quote real contract text, which the verifier cannot reject (Section 10).
- **Long context lost 3 true positives to enforcement:**
    - Its first-reply recall was 0.953. Removing altered quotes cut it to 0.884, because long-context mode has no revision loop.
    - Section 8.2 adds a revision step to long-context mode. It recovered 2 of these 3.
- **Context relevance:**
    - RAG showed the model a relevant chunk for 83.7% of present clauses.
    - Only 23% of the chunks it showed were relevant, because 5 chunks are always sent.
    - Long context always contains the relevant text, but it is diluted (8.8% of excerpts relevant).
- **Risk scoring tracks extraction:**
    - Every risk-flag error traces to an extraction error. RAG's 3 false flags come from false Change Of Control, ROFR and Termination For Convenience detections. Long context's missed "no liability cap" flag comes from a false Cap On Liability detection.
    - Risk-score error is small: 2.9 and 1.8 points on a 0–100 scale.
- **Judge:**
    - Faithfulness 0.986 and correctness 0.908 (on the 38 correctly found clauses).
    - The second model agreed on every unsupported-claim and correctness verdict in the 9-clause sample.
    - Faithfulness is high even for false positives, because those quotes are real contract text. Faithfulness is not correctness.

### 8.2 Fixes after the error analysis (E2E-v2)

The error analysis of E2E-v1 (Section 10) found two fixable error classes:

- negated or off-subject clauses counted as present;
- long-context quotes dropped without a chance to correct them.

Two changes were made, and the same 5 contracts were run again. The extraction replies were replayed from the response cache, so only the new calls ran.

1. **Presence check** (`agent/presence.py`, graph node `check_presence`):
    - One structured call per contract.
    - The input is only the claimed clauses, each with its CUAD definition, the agent's answer and its verified quotes. The whole contract is not sent.
    - The model decides whether each quote shows that the contract contains that clause type.
    - Findings whose quotes exclude or deny the clause, or concern another subject, become absent.
2. **Long-context revision:** when quotes fail verification, one extra call shows the model the verifier's findings for just those clause types, with the same contract text.

{{include experiments/agent/runs/E2E-v2/report/vs_E2E-v1.md}}

**What the check did**

| | RAG | Long context |
|---|---:|---:|
| Clause types checked | 53 | 50 |
| Withdrawn, CUAD agrees the clause is absent | 6 | 2 |
| Withdrawn, CUAD says the clause is present | 0 | 0 |
| Check call, median seconds | 3.4 | 2.8 |

**What was withdrawn**

- **Negated clauses (6):** quotes such as "does not contain a stipulation in favour of a Third Party", counted as Third Party Beneficiary, Joint IP Ownership and Termination For Convenience.
- **Off-subject quotes (2):** a general assignment restriction counted as a Non-Transferable License; "no further obligations" counted as Post-Termination Services.

**What the revision did:** it ran on 2 long-context contracts (3 clause types) and recovered 2 true positives (recall 0.884 → 0.930).

**Cost**

- The check adds one call per contract: RAG $0.0332 → $0.0350.
- Long context goes from $0.0119 to $0.0151, because of the check plus revisions.
- Wall-clock latency of the re-run is not reported, because the replayed calls finish almost instantly. The added time is the check's own call: about 3 s.

**Caveat.** The check targets an error class found on these 5 contracts, so the improvement above is in-sample. Section 8.3 measures it on fresh contracts.

### 8.3 Held-out check on 5 fresh contracts (E2E-v2-fresh)

*The next 5 contracts in the same seeded order of the test split (`--skip 5`). None of them was looked at while designing the fixes. Same configuration as E2E-v2. One contract ran on 2026-12-18 and the other four on 2026-12-19.*

| Metric | RAG, in-sample | RAG, held out | Long context, in-sample | Long context, held out |
|---|---:|---:|---:|---:|
| Clause-presence F1 | 0.844 | 0.768 | 0.879 | 0.907 |
| Precision | 0.809 | 0.826 | 0.833 | 0.891 |
| Recall | 0.884 | 0.717 | 0.930 | 0.925 |
| Hallucinated-clause rate | 0.056 | 0.053 | 0.049 | 0.039 |
| Span hit | 0.816 | 0.947 | 0.875 | 0.898 |
| Context hit | 0.837 | 0.774 | 1.000 | 1.000 |
| Risk-flag F1 | 0.947 | 0.810 | 0.919 | 0.913 |
| Clauses present in CUAD | 43 | 53 | 43 | 53 |

**What the presence check did on fresh contracts**

| | RAG | Long context |
|---|---:|---:|
| Clause types checked | 56 | 56 |
| Withdrawn, CUAD agrees the clause is absent | 7 | 1 |
| Withdrawn, CUAD says the clause is present | 3 | 0 |
| F1 before → after the check | 0.752 → 0.768 | 0.899 → 0.907 |
| Precision before → after | 0.732 → 0.826 | 0.875 → 0.891 |
| Recall before → after | 0.774 → 0.717 | 0.925 → 0.925 |
| Hallucinated-clause rate before → after | 0.099 → 0.053 | 0.046 → 0.039 |

**The 3 wrong withdrawals**

- **The answer itself said the clause was absent (2 cases).**
    - ebix, IP Ownership Assignment: the quote was "all intellectual and proprietary information… shall be and remain the sole and exclusive property of the party".
    - ideanomics, Revenue/Profit Sharing: "No royalty or fees of any kind shall be owed by Licensee".
    - CUAD's span is a different passage in each contract ("eBix shall own… About Customer data"; "profit participation rights… Schedule A6"), and retrieval did not bring it.
    - These counted as true positives before the check only because a verified quote existed. The quotes were not on the expert span.
- **Definition convention (1 case).** impco, Expiration Date: the agreement "shall continue in force and effect for an indefinite term". CUAD labels this sentence as Expiration Date. The check read the category strictly: "does not expire on a specific date".

**Reading**

- **The check generalizes.** It removed most negated or off-subject claims on unseen contracts, roughly halving RAG's hallucinated-clause rate.
- **Its precision is lower than in-sample:** 7 of 10 RAG withdrawals were correct.
- **Held-out RAG recall (0.717) is well below in-sample (0.884).** The main cause is retrieval: for 12 of the 53 present clauses, none of the 5 chunks overlapped the expert span (context hit 0.774).
- **Long context's lead widened:** F1 0.907 vs 0.768 held out, against 0.879 vs 0.844 in-sample.

### 8.4 Long contracts (E2E-v2-long)

*The 3 longest contracts in the test split:*

- *goosehead franchise agreement: the first long-context call sent 77.0k prompt tokens (Gemini's count);*
- *harpoon development agreement: 67.0k;*
- *grantierra transportation contract: 70.8k.*

*123 decisions per mode, 66 present in CUAD.*

| Metric | RAG | Long context |
|---|---:|---:|
| Clause-presence F1 | 0.730 | 0.833 |
| Precision / recall | 0.857 / 0.636 | 0.833 / 0.833 |
| TP / FP / FN | 42 / 7 / 24 | 55 / 11 / 11 |
| Hallucinated-clause rate | 0.123 | 0.193 |
| Span hit | 0.643 | 0.709 |
| Context precision / context hit | 0.130 / 0.500 | 0.006 / 1.000 |
| Risk-flag F1 | 0.579 | 0.750 |
| Risk-score mean absolute error (0–100) | 20.6 | 11.8 |
| Risk band agreement | 0.00 | 1.00 |
| Redlines drafted (amend / insert) | 16 / 1 | 24 / 3 |
| LLM calls per contract | 53.7 | 13.3 |
| Input / output tokens per contract | 64,980 / 14,960 | 153,575 / 11,563 |
| Estimated cost per contract (USD) | 0.0569 | 0.0750 |
| Presence check: withdrawn correctly / wrongly | 2 / 0 | 1 / 0 |

**Reading**

- **Accuracy: long context still wins.**
    - On RAG, retrieval is the bottleneck: for half of the present clauses, none of the 5 chunks overlapped the expert span. Long contracts have many more chunks competing for 5 slots.
    - RAG's extraction errors put the risk band in the wrong band on all 3 contracts (risk-score error 20.6 points vs 11.8).
- **Long context's weakness is false positives.** It reported 11, a hallucinated-clause rate of 0.193. Only 0.6% of the excerpts it reads overlap an expert span.
- **Cost: the result flips.**
    - Long context costs 1.3× more than RAG on these contracts.
    - The revision step ran on all 3 (3 to 10 clause types each) and resent the whole contract, which is $0.0263 of the $0.0750.
    - Without that call, long context would cost $0.0487, below RAG. But the revision is what recovers quotes that fail verification.
    - A revision that sends only the excerpts around the failed quotes would remove most of this cost. It is not implemented.
- **Reliability.**
    - The first long-context attempt on the harpoon contract failed: Gemini returned HTTP 503 ("high demand") on all 6 attempts.
    - The failed record is kept in `E2E-v2-long/failed/`. The contract was run again once and succeeded, and this table uses that run.

### 8.5 Judge on long-context answers

*Seeded sample of 20 long-context answers from E2E-v2, judged by the main judge (served `gemini-3.5-flash-lite`). 3 of the 20 had a judge-call error: 18 have faithfulness and relevance scores, and 14 have a correctness verdict.*

| Judge metric (model opinion) | RAG (E2E-v1, all 53 answers) | Long context (E2E-v2, sample of 20) |
|---|---:|---:|
| Faithfulness (claims supported by the excerpts) | 0.986 | 1.000 |
| Answers with an unsupported claim | 0.038 | 0.000 |
| Answer relevance (1–5 mapped to 0–1) | 0.976 | 0.931 |
| Correctness vs CUAD expert text | 0.908 (n = 38) | 0.964 (n = 14) |

- **The two modes look alike to the judge.** Both are near-perfectly faithful. Correctness is 0.964 vs 0.908, on small samples.
- **The samples differ in run and size,** the judge shares the generator's model family, and long-context answers are judged on their cited excerpts only. Read this as "no faithfulness problem found in either mode", not as a ranking.

## 9. Cost, latency and human-in-the-loop demo

*E2E-v1, 5 test contracts:*

| Per contract (mean of 5) | RAG | Long context | Ratio |
|---|---:|---:|---:|
| Latency, median (s, wall clock incl. rate-limit waits) | 165.3 | 6.6 | 25× |
| Latency, p95 (s) | 221.1 | 10.8 | 20× |
| LLM calls | 47.8 | 4.0 | 12× |
| Input tokens | 49,860 | 8,251 | 6.0× |
| Output tokens | 7,303 | 3,771 | 1.9× |
| Estimated cost (USD) | 0.0332 | 0.0119 | 2.8× |

**Why RAG costs more here**

- **One call per clause type.** RAG makes 41 extraction calls, plus reflection revisions and redlines. Each repeats the instructions and sends 5 chunks.
- **Short contracts.** Long-context mode sends each contract once, and contracts this size fit easily.
- **Latency.**
    - RAG's time is mostly LLM calls run 4 at a time on the free tier, and much of it is waiting after rate-limit errors (below).
    - Local retrieval for all 41 clause types took 1.9–7.2 s per contract.

**How cost scales with contract length**

| Per contract | Short (E2E-v1) RAG | Short (E2E-v1) LC | Fresh RAG | Fresh LC | Long RAG | Long LC |
|---|---:|---:|---:|---:|---:|---:|
| Estimated cost (USD) | 0.0332 | 0.0119 | 0.0362 | 0.0190 | 0.0569 | 0.0750 |
| LLM calls | 47.8 | 4.0 | 47.2 | 6.4 | 53.7 | 13.3 |
| Input tokens | 49,860 | 8,251 | 50,525 | 17,730 | 64,980 | 153,575 |

- **RAG's cost grows slowly with length:** every clause type always gets 5 chunks.
- **Long context's cost grows with length,** and its extraction input doubles when the revision resends the contract.
- **The crossover lies between the fresh contracts (up to about 17k tokens) and the long ones (67–77k).**
- **Contract sizes for reference:** E2E-v1's contracts hold about 240–16,600 tokens (median 4,400; characters ÷ 4). CUAD overall has a mean of about 13,000, a 90th percentile of about 31,000 and a maximum of about 85,000.

**What the latency numbers contain**

The free tier returns rate-limit (429) and overload (503) errors, and the client waits and retries. Each cached reply keeps its retries, retry wait and call time. Replaying a run from the response cache (`scripts/latency_audit.py`, with an invalid API key so nothing reaches the API) therefore splits each contract's latency:

| Median per contract | E2E-v1 RAG | E2E-v1 LC | Fresh RAG | Fresh LC | Long RAG | Long LC |
|---|---:|---:|---:|---:|---:|---:|
| Wall clock (s) | 165.3 | 6.6 | 178 | 36 | 190 | 217 |
| Retry waits, summed over calls (s) | 544 | 0 | 523 | 60 | 433 | 135 |
| Successful call time, summed over calls (s) | 48 | 8 | 83 | 22 | 121 | 65 |

- **RAG's sums can exceed its wall clock,** because it runs 4 calls at a time. Long context is mostly sequential.
- **E2E-v1:** RAG's 165 s was mostly rate-limit waiting, caused by its 12× more calls. In model time, long context was about 6× faster: 8 s vs 48 s summed. The E2E-v1 row is approximate, because its replay comes from E2E-v2 with the presence-check and revision calls subtracted.
- **2026-12-19 was overloaded:** 382 calls needed 149 retries and 64 minutes of backoff in total.
    - Each long-context extraction or revision call on a long contract took 4–21 s once it succeeded.
    - The wall-clock comparison on long contracts (190 s vs 217 s) is therefore mostly a comparison of retry waits.
    - This data cannot say which mode is faster on long contracts without throttling.

**Human-in-the-loop demo** (`cuad-precigen-inc-01-22-2020-ex-99-1-joint-filing-agreement`, thread `demo-hitl-precigen`):

1. `cra agent review … --mode rag` found 4 of 41 clause types and scored risk 14.7 (low).
2. Two insert redlines were drafted, and the graph paused at `human_review`.
3. `cra agent approve demo-hitl-precigen --reject R-no-liability-cap --edit "R-no-governing-law=…laws of the State of Delaware…"` was run as a separate process.
    - It resumed the graph from the PostgreSQL checkpoint.
    - The liability-cap insert was rejected: a cap makes little sense in a joint SEC filing agreement.
    - The governing-law insert was approved with an edit that names the state.
4. The final report records "reviewed by a lawyer (2 decisions, 0 pending)" and each redline's status (`outputs/agent/demo-hitl-precigen/report.md`).

**Caveat:** the reviewer in this demo was the developer acting as the lawyer, not a practising lawyer.

## 10. Error analysis

**False positives** (clause reported, CUAD says absent):

| Mode | Clause types (count) |
|---|---|
| RAG (15) | Third Party Beneficiary 3, Effective Date 2, Post-Termination Services 2, Volume Restriction 2, Agreement Date 1, Change Of Control 1, Joint IP Ownership 1, Non-Transferable License 1, ROFR/ROFO/ROFN 1, Termination For Convenience 1 |
| Long context (10) | Audit Rights 2, Price Restrictions 2, Third Party Beneficiary 2, Agreement Date 1, Cap On Liability 1, Post-Termination Services 1, Volume Restriction 1 |

**False negatives** (clause missed):

| Mode | Clause types (count) |
|---|---|
| RAG (5) | Expiration Date 2, Document Name 1, License Grant 1, Parties 1 |
| Long context (5) | Expiration Date 2, Document Name 1, Notice Period To Terminate Renewal 1, Renewal Term 1 |

**Patterns**

- **Negated clauses counted as present (6 of 25 false positives).**
    - RAG answered "No, no third parties benefit…" and "No one other than the parties… benefits" for Third Party Beneficiary, "No, the agreement does not provide for joint… ownership" for Joint IP Ownership, and "The provided excerpts do not show that a party can terminate…" for Termination For Convenience.
    - Long context quoted "this Agreement does not contain a stipulation in favour of a Third Party" and "Nothing… is intended… to give any person… other than the Parties" as Third Party Beneficiary clauses.
    - Each answer cites a real, verified quote of the clause that *excludes* the category. The presence rule (a verified quote means present) therefore counts it as present.
    - **Fix:** the presence check (Section 8.2) withdrew all 6 of them in E2E-v2.
- **Category stretching (most other false positives).**
    - Each quote is real, but CUAD's annotators did not label it as that clause type.
    - Examples: a fee for exceeding an allocation as Volume Restriction; a duty to pay amounts due after termination as Post-Termination Services; a fixed price list as Price Restrictions; a regulator's inspection right as Audit Rights; "the limitations… in this clause 10 shall apply" as Cap On Liability.
    - The verifier guarantees that the text exists. It cannot decide whether the text fits CUAD's definition.
- **Dates.**
    - Both modes reported "Dated: January 7, 2019" as the Agreement Date of the joint filing agreement, which CUAD does not label. RAG also reported it as the Effective Date.
    - Expiration Date was missed twice in both modes.
- **Retrieval misses limit RAG recall.** For 7 of the 43 present clauses, none of RAG's 5 chunks overlapped the expert span (context hit 0.837).
- **Enforcement without revision costs recall** (long context: 3 true positives lost, Section 8.1).
- **Redlines.** One RAG amendment cited an evidence label that does not exist. It was flagged as `invalid_evidence_id` rather than shown as verified.
- **Presence check on fresh contracts (Section 8.3).**
    - It withdrew 3 true clauses.
    - In 2 of them, the extraction's own answer already said "No" and quoted a passage other than the expert span.
    - The third is CUAD's convention that an indefinite term is an Expiration Date clause.
- **Long contracts (Section 8.4).**
    - RAG lost recall to retrieval: context hit 0.500.
    - Long context over-reported, with 11 false positives in 3 contracts.

## 11. Limitations

1. **Small end-to-end sample.**
    - 13 test contracts in total: 5 (E2E-v1/v2), 5 fresh and the 3 longest.
    - No confidence intervals are reported for the agent runs. Small differences, such as F1 0.792 vs 0.835, should not be read as established.
    - The free tier (500 requests per day, shared by generator and judge; billing not enabled) set the size. About 50 requests per RAG contract plus judging fit in one day.
2. **Few long contracts.** The long-contract comparison (Section 8.4) rests on 3 contracts of 67–77k tokens. Contracts beyond the model's context window, where only RAG would work, do not occur in CUAD (maximum about 85k tokens).
3. **Served model differs from the requested one.** `gemini-2.5-flash` was served as `gemini-3.5-flash-lite` on the free tier. Results describe the served model.
4. **Cost is an estimate.**
    - Token counts are measured, but the prices are the assumed list price of the served model.
    - Billed cost was $0.
    - Latency includes free-tier throttling and depends on `max_concurrency = 4`. On 2026-12-19, retry waits after 503 overload errors dominated wall-clock time (Section 9), so latency is a free-tier measurement, not the model's speed.
5. **Judge bias and coverage.**
    - The main judge is the same served model as the generator, so self-preference is possible.
    - The independent check covers only 9 clauses (5 with a correctness verdict).
    - Long-context answers were judged on a 20-answer sample only (Section 8.5).
    - Correctness is judged only for correctly found clauses, since false positives have no CUAD reference.
6. **No ground truth for redlines.**
    - Redline quality is checked only by the quote verifier (20/21 amendment passages verified) and by one demo review by the developer.
    - No lawyer graded the drafts.
7. **Playbook.**
    - The 18-rule playbook is a generic default written for this project, not a firm's negotiation policy.
    - Risk metrics compare the agent's flags with the same playbook applied to the expert labels. They measure extraction-induced error, not legal soundness.
8. **Incomplete generator experiments.**
    - G01 (v2 prompt) and G02 (schema-constrained output) stopped at 53/161 and 1/161 questions.
    - The full-contract evidence setting is implemented but was not run on the dev set.
    - The 203-question generator test set was not run; the end-to-end test run took its place.
9. **Presence-check validation.**
    - The presence check (Section 8.2) was designed after the error analysis of the 5 E2E-v1 contracts.
    - On 5 fresh contracts (Section 8.3) it withdrew 10 RAG clauses, of which 7 were correct, and 1 long-context clause, which was correct.
    - It trades some recall for precision (RAG recall 0.774 → 0.717) and is not tuned to CUAD's labelling conventions (an indefinite term counts as an Expiration Date).
    - Its prompt was written from the CUAD definitions and was not iterated. It was run once per contract.
10. **Question wording.** The 41 per-clause questions were written for this project from CUAD's category descriptions, not by CUAD's annotators.
11. **Single runs.** Each configuration was run once. Run-to-run variation of the model was not measured.
12. **One contract was re-run after an API failure.** The first long-context attempt on the harpoon contract failed after 6 retries on HTTP 503. That attempt is kept in `E2E-v2-long/failed/`, and the reported numbers use the successful second attempt.

## 12. Reproducibility and tests

- **Tests:** `uv run pytest -q` passes 189 tests. They cover chunking, retrieval, verifier, generator, playbook, redlines, the LangGraph agent (interrupt and resume, auto mode, long-context mode with revision, presence check), the judge's thread safety, and the optional OpenAI client (offline). No result in this report used OpenAI: the account had no credit.
- **Environment:**
    - uv `.venv`, CPython 3.13.
    - PostgreSQL 17.8 + pgvector 0.8.1 in the project's container on port 5434.
    - langgraph 1.3.4, langsmith 0.18.0, google-genai 3.11.1.
    - Secrets live only in the git-ignored `.env`.

**Commands that produced these results**

| Result | Command |
|---|---|
| Retrieval tables | `cra eval run …` per experiment config, then `python scripts/eval_report.py` (Phase 1.2; tables in `experiments/retrieval/report/`) |
| Generator dev runs | `cra gen run experiments/generation/configs/G05_reflection.toml`, then `cra gen score …`, then `python scripts/gen_report.py` |
| Agent evaluation | `cra agent eval --contracts 5 --modes rag,long_context --split test --seed 20261218 --run E2E-v1` |
| Agent scores and judge | `cra agent score E2E-v1`; `cra agent judge E2E-v1 --mode rag`; `cra agent judge E2E-v1 --mode rag --model gemini-3.5-flash --sample 9 --tag check` |
| Agent report tables | `python scripts/agent_report.py experiments/agent/runs/E2E-v1` |
| Fixes after error analysis | `cra agent eval --contracts 5 --modes rag,long_context --split test --seed 20261218 --run E2E-v2`; `cra agent score E2E-v2`; `python scripts/agent_report.py experiments/agent/runs/E2E-v2 --baseline E2E-v1` |
| Held-out and long-contract runs | `cra agent eval --contracts 5 --skip 5 --modes rag,long_context --split test --seed 20261218 --run E2E-v2-fresh`; `cra agent eval --documents <3 longest> --modes rag,long_context --split test --run E2E-v2-long`; then `cra agent score` and `python scripts/agent_report.py` for each |
| Long-context judge sample | `cra agent judge E2E-v2 --mode long_context --sample 20` |
| Latency breakdown | Replay with `GEMINI_API_KEY=invalid LANGSMITH_TRACING=false cra agent eval … --run <replay>`, then `python scripts/latency_audit.py experiments/agent/runs/<run> <replay>` (`--later-config` for E2E-v1) |
| Review one contract | `cra agent review <document_id> --mode rag`, then `cra agent approve <thread> --approve-all` (or `--approve`, `--reject`, `--edit ID=TEXT`) |

**Where the data lives**

- Raw per-contract outputs: `experiments/agent/runs/<run>/<mode>/*.json` for E2E-v1, E2E-v2, E2E-v2-fresh and E2E-v2-long.
- Scores: `scores.json`.
- Judge rows: `judge-rag*.jsonl`.

## Appendix A. Per-clause-type results (end to end)

{{include experiments/agent/runs/E2E-v1/report/per_category.md}}

## Appendix B. Playbook rules and per-rule results

| Rule | Clause type | Trigger | Severity | Mitigated by | Redline |
|---|---|---|---|---|---|
| uncapped-liability | Uncapped Liability | present | high | – | amend |
| no-liability-cap | Cap On Liability | absent | high | – | insert |
| non-compete | Non-Compete | present | high | Competitive Restriction Exception | amend |
| exclusivity | Exclusivity | present | medium | Competitive Restriction Exception | amend |
| ip-assignment | Ip Ownership Assignment | present | high | – | amend |
| liquidated-damages | Liquidated Damages | present | medium | – | amend |
| termination-for-convenience | Termination For Convenience | present | medium | – | amend |
| change-of-control | Change Of Control | present | medium | – | amend |
| anti-assignment | Anti-Assignment | present | low | – | amend |
| most-favored-nation | Most Favored Nation | present | medium | – | amend |
| minimum-commitment | Minimum Commitment | present | medium | – | amend |
| no-solicit-customers | No-Solicit Of Customers | present | medium | – | amend |
| no-solicit-employees | No-Solicit Of Employees | present | low | – | amend |
| covenant-not-to-sue | Covenant Not To Sue | present | medium | – | amend |
| rofr | Rofr/Rofo/Rofn | present | low | – | amend |
| price-restrictions | Price Restrictions | present | low | – | amend |
| no-governing-law | Governing Law | absent | low | – | insert |
| no-insurance | Insurance | absent | low | – | none |

**Scoring**

- Weights: low = 1, medium = 2, high = 3.
- A mitigating clause lowers severity by one level.
- Score = 100 × (sum of the weights of fired rules) / (sum of all rule weights).
- Bands: medium from 20, high from 40.

**Per-rule agreement with the playbook applied to CUAD labels:**

{{include experiments/agent/runs/E2E-v1/report/risk_rules.md}}
