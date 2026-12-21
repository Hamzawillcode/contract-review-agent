# Phase Status

This file records which phases are complete, in progress and authorized.
Rule (master instructions §10): no phase starts until the owner explicitly authorizes it.

_Last updated: 2026-12-19 (held-out and long-contract runs measured; results PDF updated)_

## Current state

- **Rule change (owner, 2026-12-18):** finish the whole project in one day, no teaching, no learning PDFs, no per-phase stops; keep every resume bullet; one results PDF at the end. See the approval log.
- **Completed:** Phase 0, Phase 1.1 (retriever), Phase 1.2 (retriever evaluation).
- **Built, tested and evaluated (2026-12-18, 176 tests pass):** Phase 1.3 steps G04 (enforce) and G05 (self-reflection, retained); risk playbook (`config/playbook.toml`, 18 rules) and scoring (`src/contract_review/risk/`); redline drafter with quote verification (`src/contract_review/redlines/`); LangGraph agent with parallel clause extraction, RAG or long-context mode, risk scoring, redlines and a lawyer-approval interrupt saved in PostgreSQL (`src/contract_review/agent/`, `cra agent ...`); LangSmith tracing (`src/contract_review/tracing.py`); end-to-end evaluation against CUAD labels (`cra agent eval/score/judge`).
- **Results (EXP-108, EXP-109):** G05 on dev; end-to-end run on 5 CUAD test contracts in both modes; LLM judge and consistency check; HITL demo. Results PDF: `docs/results/Contract_Review_Agent_Results.pdf`.
- **Fixes after error analysis (EXP-110, 2026-12-18):** presence check (`src/contract_review/agent/presence.py`) and long-context revision; clause F1 0.792 → 0.844 (RAG) and 0.835 → 0.879 (long context) on the same 5 contracts (in-sample). 181 tests pass.
- **EXP-111 done (2026-12-19):** held-out check on 5 fresh test contracts (presence check: 7 correct and 3 wrong withdrawals in RAG; F1 0.768 RAG / 0.907 long context), the 3 longest test contracts (long context more accurate, F1 0.833 vs 0.730, but costlier, $0.0750 vs $0.0569), and a 20-answer long-context judge sample. A cache-replay latency audit shows most RAG latency is free-tier rate-limit waiting. Results PDF updated (21 pages); 189 tests pass. OpenAI provider added but unused (no credit).
- **Not done (limits of the free tier):** G01 and G02 incomplete; the 203-question generator test set not run; the 161 dev questions not judged; long-context answers judged on a 20-answer sample only. See the PDF's limitations section.
- **Missing input:** the Phase 1.1 instructions refer to a "previously completed Phase 1.0 Evaluation Strategy". No Phase 1.0 document exists in this repository or in the chat history. Phase 1.1 went ahead without it, and Phase 1.2 then defined and documented the evaluation design. See "Phase 1.1 decisions" and "Phase 1.2 decisions" below.

## Phase overview

| Phase | Stage | Scope | Status | Authorized | Completed |
|---|---|---|---|---|---|
| 0 | Before Stage 1 | Repository and environment audit; project setup | Complete | 2026-12-15 (setup plan approved) | 2026-12-15 |
| 1.0 | Stage 1: Components | Evaluation strategy | **No document found.** The Phase 1.1 instructions mention it, but it is not in the repo or the chat. | n/a | n/a |
| 1.1 | Stage 1: Components | Retriever: ingestion, clause-aware chunking, BM25, dense (pgvector), hybrid, RRF, cross-encoder reranking; functional tests; learning PDF | **Complete, awaiting owner review** | 2026-12-15 | 2026-12-16 |
| 1.2 | Stage 1: Components | Retriever evaluation and optimization on CUAD: evaluation dataset, Recall@K / MRR / nDCG@K, four configurations, controlled optimization, learning PDF and evaluation report | **Complete, awaiting owner review** | 2026-12-17 | 2026-12-17 |
| 1.3 | Stage 1: Components | Generator: grounded generation with citations and exact quotations, structured output, code-based quotation verifier, bounded self-reflection; generator evaluation (oracle and retrieved evidence); one learning PDF | **Complete** (G05 retained; G01/G02 incomplete; generator test set not run) | 2026-12-17 | 2026-12-18 |
| 1.4 | Stage 1: Components | Risk assessment and clause classification | **Complete** (playbook, scoring, 41-type extraction) | 2026-12-18 (priority change) | 2026-12-18 |
| 2 | Stage 2: Pipeline | Full RAG pipeline; RAG Triad (context relevance, faithfulness, answer relevance); retrieval-generation interaction; RAG vs long-context | **Complete** (EXP-109, 5 test contracts) | 2026-12-18 (priority change) | 2026-12-18 |
| 3 | Stage 3: Application | Full agent: contract processing, clause extraction, risk scoring, redlines, evidence verification, lawyer approval, end-to-end reliability, latency and cost | **Complete** (EXP-109, HITL demo, results PDF) | 2026-12-18 (priority change) | 2026-12-18 |

Later phases get their numbers when the owner provides each phase's instructions.

## Phase 0 summary (2026-12-15)

- **Repository:** empty when inspected. It had no source code, configuration, dependencies, datasets, evaluation scripts or git history, so there was nothing to keep or refactor.
- **Machine audit:** see `TECH_STACK_NOTES.md`, section "Tools already on this machine".
- **Setup created:** `CLAUDE.md`, `.gitignore`, `PHASE_STATUS.md`, `LEARNING_TRACKER.md`, `TECH_STACK_NOTES.md` and `EXPERIMENT_LOG.md`. Git initialized on branch `main` with no commits.
- **Change outside the repo:** added `"cleanupPeriodDays": 365` to `~/.claude/settings.json`, which keeps Claude Code chat transcripts for 1 year instead of the default 30 days.
- **Not done:** no code written, no dependencies installed, no containers started, no data downloaded.
- **Session approach (owner's decision):** resume the same chat from VS Code's Session History, with auto-compact left on. `CLAUDE.md` and this file keep the project state if the chat is compacted.

## Phase 1.1 summary (2026-12-16)

**Built** (package `src/contract_review/`, command-line tool `cra`):

| Component | Module | Run it on its own |
|---|---|---|
| Document processor (txt, pdf, CUAD JSON; page spans; explicit error types) | `ingestion/loaders.py`, `ingestion/cuad.py`, `ingestion/errors.py` | `uv run cra extract FILE` |
| Clause-aware chunker (v1.1) | `chunking/clause_chunker.py`, `chunking/text_utils.py`, `chunking/tokens.py` | `uv run cra chunk FILE` or `--cuad TITLE` |
| Storage (PostgreSQL 17 + pgvector 0.8.1, HNSW) | `storage/schema.sql`, `storage/database.py` | `uv run cra db init/status` |
| Ingestion pipeline (load, chunk, store, embed, index) | `ingestion/pipeline.py` | `uv run cra ingest cuad/files` |
| BM25 retriever (bm25s, Lucene variant) | `retrieval/bm25.py` | `uv run cra search bm25 "…"` |
| Dense retriever (bge-base-en-v1.5, 768-d, cosine) | `retrieval/embedder.py`, `retrieval/dense.py` | `uv run cra search dense "…"` |
| Rank fusion (RRF, k = 60) | `retrieval/fusion.py` | `uv run cra fuse bm25=a,b dense=b,c` |
| Hybrid retriever | `retrieval/hybrid.py` | `uv run cra search hybrid "…" -v` |
| Cross-encoder reranker (ms-marco-MiniLM-L-6-v2) | `retrieval/reranker.py` | `uv run cra search rerank "…"` and `uv run cra rerank "…" --chunk-ids …` |
| Wiring used by the CLI and later phases | `retrieval/service.py`, `cli.py`, `config.py`, `config/retrieval.toml` | n/a |

**Data state:** all 510 CUAD v1 contracts are ingested into the `contract_review` database as 34,264 chunks, every one embedded (`chunks` table 350 MB, of which the HNSW index is 133 MB), with an up-to-date BM25 index in `data/indexes/bm25/` (19.3 MB). `uv run cra db status` shows this.

**Tests:** functional tests only, in `tests/` (`uv run pytest`); results are in the next section. No retrieval-quality metrics were computed, as Phase 1.1 requires.

**Documentation:** `docs/learning/02_Retriever_Development.md` (source) and `.pdf` (60 pages, the 19 sections of the brief plus a scope section). Build the PDF with `uv run --group docs python scripts/build_docs.py docs/learning/02_Retriever_Development.md`. The build checks that every section is present and that no diagram or formula was left unrendered; the pages with diagrams, formulas, tables and code were also checked visually.

### Phase 1.1 functional test results (2026-12-16)

`HF_HUB_OFFLINE=1 uv run pytest` → **68 passed** (5.1 s). The 5 model tests also pass with network access allowed.

| Group | Files (tests) | Needs | Result |
|---|---|---|---|
| Pure Python | `test_loaders` (11), `test_chunker` (13), `test_cuad` (5), `test_bm25` (9), `test_fusion` (6), `test_hybrid` (3), `test_cli` (4) | nothing | 51 passed |
| Database (`-m db`) | `test_storage_dense` (8), `test_pipeline` (4) | the container; uses a separate `contract_review_test` database that is created and dropped | 12 passed |
| Models (`-m models`) | `test_models` (5) | the two pinned models | 5 passed |

They cover ingestion (txt, pdf, CUAD), text extraction and page spans, chunk generation and offsets, metadata preservation, database insertion, vector retrieval, BM25 (including scores checked against the formula), hybrid retrieval, rank fusion, reranking, and invalid or empty inputs.

**Manual runs on the full CUAD index** (outputs in the git-ignored `data/logs/demo/`; observations, not quality claims):

| Run | Observed |
|---|---|
| `cra ingest cuad` | 510 seen, 510 ingested, 0 failed; 34,264 chunks in 26.7 s; about 49 chunks/s embedded on MPS; HNSW built in 7.2 s; BM25 built in 1.4 s |
| `cra search bm25 "termination for convenience"` | Terms `termin`, `conveni`; 5 ms |
| `cra search dense "Can either party end the agreement early without cause?"` | 201 ms (model load 1.9 s, reported separately) |
| `cra search hybrid "non-compete restriction on competing business" -v` | 86 unique chunks fused (14 by both, 36 BM25 only, 36 dense only); 226 ms |
| `cra search rerank "Which state's law governs this agreement?" --doc LIMEENERGY --candidates 10 --top-k 3 -v` | 10 pairs scored in 109 ms, 0 truncated; same logits as the standalone `cra rerank` |
| `cra search dense … --explain` | HNSW index scan over the corpus (10.2 ms); exact B-tree plan for one contract (0.9 ms) |
| `cra extract` / `cra chunk` on a real CUAD PDF | 10 pages, 54,220 characters, page spans; 49 chunks, largest 374 tokens |
| Error paths | Empty query, unknown or ambiguous contract, `candidates < top_k`, unknown chunk ids: `error: …`, exit 2. A stopword-only query gives a warning and 0 hits, exit 0 |

**Incident during the full ingestion (fixed).** Building the HNSW index failed with `DiskFull: could not resize shared memory segment`: Docker gives containers 64 MB of `/dev/shm`, and PostgreSQL's parallel index build needs about 512 MB of shared memory. Fix: `shm_size: 1gb` in `docker-compose.yml` and the container recreated (data kept in the volume; no other container touched). No work was lost, because the vectors had been committed in batches; `cra embed` then built the index and `cra index bm25` rebuilt the BM25 index.

### Phase 1.1 decisions taken without owner input (please confirm or change)

1. **No Phase 1.0 document.** The phase was implemented without it. The retriever exposes every stage's ranks and scores, CUAD-aligned character offsets and a deterministic chunk order, so any Phase 1.2 evaluation design can use it.
2. **Embedding model: local `BAAI/bge-base-en-v1.5`** (768-d, cosine, pinned revision) instead of a Gemini embedding API. Reasons: no API key or cost, runs on the Apple GPU, 768-d fits under pgvector's 2,000-dimension HNSW limit, and the model is pinned for reproducibility. Changing it later means re-embedding (`cra embed --all`) after a schema change.
3. **CUAD download:** Claude Code downloaded CUAD v1 from Zenodo (record 4595826) and verified its MD5, as the owner asked ("download the CUAD by yourself").

## Phase 1.2 summary (2026-12-17)

**Built** (package `src/contract_review/evaluation/`, commands `cra eval ...`; all work local, nothing committed or pushed):

| Part | Module / file | Run it |
|---|---|---|
| CUAD label parser and validator | `evaluation/cuad_labels.py` | used by `cra eval dataset` |
| Contract-level split (official CUAD test + seeded dev) | `evaluation/splits.py`, `config/eval/cuad_split_v1.json` | `uv run cra eval split` |
| Relevance rule `relevance-v1` | `evaluation/relevance.py` | |
| Evaluation dataset (queries and ground truth in separate files, leak check) | `evaluation/dataset.py` → `data/eval/cuad_retrieval_v1/` (git-ignored, rebuildable) | `uv run cra eval dataset` |
| Metrics, bootstrap intervals | `evaluation/metrics.py`, `evaluation/scoring.py` | |
| Runner (production components, all four systems from one search) | `evaluation/runner.py` | |
| Experiment files, overrides, sweeps, run records | `evaluation/experiment.py`, `experiments/retrieval/configs/E*.toml` | `uv run cra eval run CONFIG.toml` |
| Failure analysis, ANN check | `evaluation/analysis.py`, `evaluation/ann.py` | `uv run cra eval show RUN QUERY`, `uv run cra eval ann` |
| Report tables and figures | `scripts/eval_report.py` → `experiments/retrieval/report/` | `uv run --group docs python scripts/eval_report.py` |

**Changes to existing (Phase 1.1) code:** `retrieval/bm25.py` (explicit stopword options; an unknown value now raises instead of silently meaning "none"); `retrieval/service.py` (`build_bm25_in_memory`, `describe_loaded`); `storage/database.py` (read-only `chunk_offsets`, `document_hashes`); `cli.py` (registers `cra eval`); `config/retrieval.toml` and `config.py` (`rerank.candidates` 30 → 20, from E40); `scripts/build_docs.py` (`{{include}}` and images); `.gitignore` (`data/eval/`); `pyproject.toml` / `uv.lock` (matplotlib in the `docs` group).

**Experiments:** EXP-001 to EXP-012 in `EXPERIMENT_LOG.md` (49 dev runs, 4 test runs, 1 ANN check; every run kept in `experiments/retrieval/runs/`, about 79 MB).

**Headline results (test split, 1,243 queries, contract setting):** with the Phase 1.1 configuration, Recall@5 was A 0.601, B 0.536, C 0.608, D 0.538 (the cross-encoder was worse than hybrid). With the configuration retained after dev tuning, Recall@5 was A 0.652, B 0.608, C 0.656, **D 0.685** (MRR@10 0.597); every system improved significantly. Dev and test agree within 0.02.

**Tests:** `HF_HUB_OFFLINE=1 uv run pytest` → **101 passed** (7.9 s): the 68 Phase 1.1 tests plus 33 new tests (`test_eval_metrics` 9, `test_eval_labels` 10, `test_eval_dataset_runner` 11, `test_eval_integration` 3: runner output identical to `cra search` for all four systems).

**Documentation:** `docs/learning/03_Retriever_Evaluation_and_Optimization.md` / `.pdf` (53 pages; the brief's 8 sections plus tools, mistakes, revision notes, reproducibility) and `docs/evaluation/01_Retriever_Evaluation_Report.md` / `.pdf` (14 pages). Both build with no unrendered diagrams or formulas; pages were checked visually.

### Phase 1.2 decisions taken without owner input (please confirm or change)

1. **Test split = CUAD's official 102 test contracts**, downloaded from the CUAD GitHub repository and verified. **Dev** = 102 contracts drawn from the official training contracts with seed 20261217. **Train** = 306 contracts, unused and reserved for later phases or fresh validation.
2. **Relevance rule:** a chunk is relevant if it overlaps an expert span by at least one character (binary).
3. **Primary metric:** Recall@5 in the contract setting; MRR@10 and nDCG@5 as guards; decision rules fixed before results.
4. **Query text for the agent's clause lookups:** `<category>. <description>` (CUAD's question without its template). This was the largest measured gain.
5. **Cross-encoder kept** (`ms-marco-MiniLM-L-6-v2`); its candidate pool reduced from 30 to 20 for latency.
6. **No re-chunking experiment.** Investigated analytically instead; the protocol for a future experiment is in PDF §5.9.

## Phase 1.3 progress (2026-12-17, not complete)

**Built and tested** (no API needed for tests; 165 tests pass, including the 101 from Phases 1.1–1.2):
`src/contract_review/generation/` (schemas, context preparation, prompts, Gemini client with retry and
cache, parsing, quotation verifier, generator with bounded reflection) and
`src/contract_review/evaluation/generation/` (dataset, runner, judge, metrics, scoring, `cra gen` CLI).

**Run so far:** dataset (EXP-101), verifier check (EXP-102), model probes (EXP-103), G00 baseline on dev
in both evidence settings (EXP-104). G01 is 53/161 (oracle) and 3/161 (retrieved), G02 1/161, both stopped
by the daily quota. A background job resumes G01 and G02 after the reset (13:35 IST, 2026-12-18).

### Phase 1.3 findings and decisions so far

1. **Generator model:** `gemini-2.5-flash` as requested. The API serves it with
   `gemini-3.5-flash-lite` (recorded per call since 2026-12-17). Every free model that answered reliably
   was tried; the paid ones were refused.
2. **Judge:** the owner chose "Free: 2.5-flash judges itself". Since then we have learned that the judge
   and the generator are the same served model and share one 500-request daily quota. See "Open decisions".
3. **Dev decision metric (amendment 1 to `DECISION_RULES.md`):** dev steps are decided by `span_hit`
   (an answer backed by a verified quote of the expert span) and API-free guards. The judge is reserved
   for G00, the retained configuration and the test runs. Written before any G01 score was computed.
4. **Test data:** the generator test split comes from the 306 reserved contracts, not the Phase 1.2 test
   split, as the brief requires.

## Approval log

| Date | What the owner approved | Notes |
|---|---|---|
| 2026-12-15 | Phase 0 setup plan | Not a Stage 1–3 phase. Included keeping chat transcripts for 1 year. |
| 2026-12-15 | Phase 1.1 Retriever Development (pasted phase instructions) | The owner also said "download the CUAD by yourself from the internet". Embedding choice and the missing Phase 1.0 were not answered; defaults are recorded above. |
| 2026-12-17 | Phase 1.2 Retriever Evaluation, Optimization and Technical Documentation (pasted phase instructions) | Work locally only: no commits, pushes, branches, tags or pull requests. Use the existing cross-encoder unless experiments give a strong reason to try another. |
| 2026-12-17 | Phase 1.3 Generator Development, Evaluation and Optimization (pasted phase instructions) | Work locally only: no commits, pushes, branches, tags or pull requests. Do not tune the generator on the Phase 1.2 test split (102 official test contracts). No LangGraph, risk assessment or redlines. One PDF. The owner will paste the LLM API key into `.env`. |
| 2026-12-17 | Phase 1.3 LLM judge: "Free: 2.5-flash judges itself" (answer to a question) | The key is free tier: gemini-4-hydrogen allows 20 requests/day; paid-only judges refused. Judge = gemini-2.5-flash with thinking on; self-preference bias to be measured against a small gemini-4-hydrogen sample and manual inspection. No billing enabled. |
| 2026-12-18 | **Change of priority:** "I want it to be completed in a day and i dont my resume bullet points to be dropped and i dont want you to make pdfs, i just want you to do complete my project without teaching me anything." | Replaces, for the rest of the project, the master instructions' teaching protocol (§5), learning PDFs (§7A), technology explanations (§6) and phase gating (§10): all remaining work (finish Phase 1.3, risk assessment, Stage 2 pipeline, Stage 3 agent) runs back to back without stops. Kept: every resume bullet, measured results only, tests, secrets rules, no commits or pushes. The Phase 1.3 PDF stays as drafted (sections 9 and 10 not written). |
| 2026-12-18 | Final deliverable: "just give me a pdf of the results, limitations, achievements, metrics, scores" at the very end. LangSmith API key added to `.env`. | One results PDF at the end (not a learning PDF). No billing: runs use the free quota (500 requests/day, resets 13:30 IST). |
| 2026-12-21 | "Push this on github" (after `README.md` was added from the project overview) | One initial commit of the whole project, pushed to a new private GitHub repository `contract-review-agent`. `.env`, `data/`, caches and `outputs/` stay git-ignored; files scanned for API keys before the commit (none found). |

## Open decisions

- **Phase 1.3 judge and quota (needs the owner):** at 500 requests per day shared by the generator
  and the judge, the remaining runs take about 8–9 days: roughly 1,950 generation requests (without
  experiment G06) and 1,900 judge requests. Options:
  1. keep the current setup and let it run over several days;
  2. judge with `gemini-3.5-flash`, which has its own free quota and is a different, larger served model
     (`gemini-3.6-flash`) than the generator, but takes 30–70 s per call;
  3. enable billing. At the listed `gemini-3.5-flash-lite` price, the remaining calls are estimated at
     about $6 (measured mean tokens per call times the listed prices; judge calls with thinking cost the most). The price for the requested
     name `gemini-2.5-flash` is not published, and Tier 1 needs a $5 prepayment.

- **Phase 1.0 evaluation strategy:** still no document. Phase 1.2 defined and documented an evaluation design (split, relevance rule, metrics, decision rules). The owner may treat that as replacing Phase 1.0, or ask for a separate document.
- **Embedding model:** `bge-base-en-v1.5` was kept. Phase 1.2 measured it below BM25 on CUAD (test Recall@5 0.608 vs 0.652), but useful in fusion. Changing it is a future experiment, not a default.
- **Phase 1.2 decisions above:** confirm or change.
- **Git:** nothing is committed yet (the owner will commit and push). Suggested: one commit for Phase 0 + 1.1 and one for Phase 1.2. Note that `experiments/retrieval/runs/` is about 79 MB of raw per-query results; the owner may prefer Git LFS or committing only the final runs.

## Design notes for later phases

- Some of CUAD's 41 categories are contract metadata (for example Document Name, Parties, Agreement Date, Governing Law) rather than clauses that carry risk. We extract all 41, but the risk playbook targets the clauses that carry risk.
- Many categories are missing from many contracts, so evaluation must give credit for a correct "not present" answer, not only for matching spans. The CUAD paper reports AUPR and Precision at 80% and 90% Recall.
- pgvector's HNSW index supports at most 2,000 dimensions for the `vector` type. Gemini embeddings default to 3,072 dimensions (check this when the time comes), so we will request a smaller output size or use `halfvec`.
- (Phase 1.2) The cross-encoder helps dates, document names and parties but ranks below hybrid in 22 of 40 test categories. A category-aware reranking policy is a promising hypothesis, but it must be validated on the 306 reserved contracts, because the test split has now been seen.
- (Phase 1.2) Parties and Document Name are found by position (preamble, title), not by content. Stage 2 should pass the preamble chunk for these categories rather than rely on search.
- (Phase 1.2) A very low top cross-encoder score signals that the reranker found nothing answer-like. That signal could feed the self-reflection or "clause absent" logic in Stage 2.
- (Phase 1.2) For the RAG-vs-long-context benchmark: test Recall@5 0.685 and Recall@10 0.776 (D) are the retrieval ceilings at 5 and 10 chunks.

