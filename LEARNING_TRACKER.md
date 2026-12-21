# Learning Tracker

Concepts to understand in each phase (master instructions §8).

**Status values:** Not started → Studied → Can explain. "Can explain" means you can explain it without notes, as you would in an interview.

_Last updated: 2026-12-17 (Phase 1.2)_

## How this file is used

- Claude Code adds the concepts each phase introduces, and where they appear in the code.
- You update the Status column as you study with your mentor and look through the code.

## Phase 0: Repository and environment audit

Phase 0 introduced no project technologies. This background helps before Phase 1:

| Concept | Why it matters for this project | Where it appears | Status |
|---|---|---|---|
| `CLAUDE.md` and Claude Code sessions | How the project instructions carry over across sessions and compaction | `CLAUDE.md` | Not started |
| Context window and compaction | Why long chats get summarized, and why project state is kept in files | `PHASE_STATUS.md` | Not started |
| Git basics (`status`, `diff`, `log`) | How you review exactly what changed in each phase | The `.git/` repository | Not started |

## Phase 1.1: Retriever development

Study guide: `docs/learning/02_Retriever_Development.pdf` (Markdown source next to it). The section numbers below refer to that document.

### Ingestion and chunking

| Concept | Why it matters for this project | Where it appears | Status |
|---|---|---|---|
| CUAD's SQuAD-style labels (`context`, `answer_start`) | Chunk offsets must line up with label offsets, or Phase 1.2 cannot score retrieval | `ingestion/cuad.py`, `models.py` docstring | Not started |
| Character offsets and the "exact slice" rule | Later, the quotation verifier checks quotes against `document.text[start:end]` | `models.Chunk`, `chunking/clause_chunker.py::_emit` | Not started |
| PDF text extraction and page spans | Page numbers for citations; detecting scanned PDFs | `ingestion/loaders.py::load_pdf` | Not started |
| Explicit error types | One bad file must never stop a 510-contract batch | `ingestion/errors.py`, `ingestion/pipeline.py::ingest` | Not started |
| Clause-aware vs fixed-size chunking | Keeps one clause per chunk, so retrieval returns whole clauses | `chunking/clause_chunker.py` docstring, PDF §3 | Not started |
| Boundary detection with regex patterns (line start, 2+ spaces, run-on) | How headings such as "ARTICLE V", "5.2" and "Section 6.1" are found in messy text | `_PATTERNS`, `_RUN_ON_MARKER`, `_find_boundaries` | Not started |
| Sequence-checked numbering (`_continues_numbering`) | Why "U.S. 2.5 Million" or an inline "1. The" list is not a clause boundary | `clause_chunker.py` | Not started |
| Heading path (level stack) | "ARTICLE 5 TERMINATION > 5.2 Notice" context for search and later citations | `_assign_paths` | Not started |
| Hierarchical splitting and overlap inside a clause | Long clauses fit the 512-token model limit without losing context | `_segments`, `_pack` | Not started |
| Token counting with the model's tokenizer | Why max_tokens = 400 (512 limit, minus the query for the cross-encoder) | `chunking/tokens.py`, `config/retrieval.toml` | Not started |
| Index text vs raw text | Search sees cleaned text plus the heading; citations use the exact raw text | `text_utils.IndexTextCleaner`, `Chunk.index_text` | Not started |

### Retrieval

| Concept | Why it matters for this project | Where it appears | Status |
|---|---|---|---|
| BM25 formula (IDF, term-frequency saturation k1, length normalisation b) | Exact keyword matching: "indemnify", "most favored nation", defined terms | `retrieval/bm25.py`, `tests/test_bm25.py::lucene_bm25`, PDF §4 | Not started |
| Analyzer: tokenizing, stopwords, Snowball stemming | Why "terminated" matches "termination", and why "not" is dropped | `Bm25Analyzer` | Not started |
| bm25s eager sparse scoring and `weight_mask` | How BM25 runs in milliseconds; how per-contract filtering works | `Bm25Index.search` | Not started |
| Index freshness (corpus fingerprint) | Stops a BM25 index from silently returning stale chunks | `Bm25Retriever.load`, `ChunkStore.corpus_fingerprint` | Not started |
| Dense embeddings (bi-encoder), normalisation, cosine similarity | Semantic matching: "end the contract early" ≈ "termination for convenience" | `retrieval/embedder.py`, PDF §5 | Not started |
| BGE query instruction (asymmetric query/passage encoding) | Short queries are encoded differently from passages | `Embedder.embed_query`, `config [embedding].query_prefix` | Not started |
| pgvector: `vector(768)`, `<=>`, distance vs similarity | Where the vectors live, and how SQL ranks them | `storage/schema.sql`, `ChunkStore._vector_query` | Not started |
| HNSW index (m, ef_construction, ef_search) and approximate search | Speed vs exactness trade-off; when results can differ from exact search | `schema.sql`, `_apply_search_settings`, PDF §6 | Not started |
| Filtered vector search and iterative scans (pgvector 0.8) | Why per-contract searches still return k rows | `hnsw.iterative_scan = relaxed_order` | Not started |
| `EXPLAIN ANALYZE` | How to prove the HNSW index is actually used | `cra search dense --explain` | Not started |
| Embedding-config consistency check | Never compare query vectors with vectors from another model | `embedder.check_consistency`, `index_settings` table | Not started |
| Reciprocal Rank Fusion (k = 60, weights, ties) | Combines BM25 and dense rankings without mixing raw scores | `retrieval/fusion.py`, `cra fuse`, PDF §8 | Not started |
| Why raw scores are not comparable | BM25 is unbounded, cosine lies in [-1, 1], logits are unbounded | `models.RetrievalHit` docstring | Not started |
| Cross-encoder vs bi-encoder | Precision at the top of the list, at a higher cost per pair | `retrieval/reranker.py`, PDF §9 | Not started |
| Logits, sigmoid and the 512-token pair limit | What `rerank_score` means; truncation counting | `CrossEncoderReranker.score` | Not started |
| Retrieve-then-rerank cascade (candidates → top-K) | Cost control: rerank 30 pairs, not 34,000 | `RetrievalService.search("rerank")` | Not started |

### Engineering and tooling

| Concept | Why it matters for this project | Where it appears | Status |
|---|---|---|---|
| uv, `pyproject.toml`, `uv.lock` | Reproducible, isolated environment | `pyproject.toml`, `TECH_STACK_NOTES.md` | Not started |
| Docker Compose service, named volumes, health checks | Running PostgreSQL + pgvector next to other projects | `docker-compose.yml` | Not started |
| psycopg 3 parameter binding and transactions | SQL-injection safety; all-or-nothing document saves | `storage/database.py` | Not started |
| Secrets in `.env` (git-ignored) | Never commit or log credentials | `.env.example`, `config.DatabaseSettings` | Not started |
| Functional tests vs evaluation | Phase 1.1 checks that components work; Phase 1.2 measures how well they work | `tests/` | Not started |
| Debugging a real failure: Docker `/dev/shm` and parallel index builds | The full ingestion crashed while building HNSW; reading the error led to the fix (`shm_size: 1gb`) | `docker-compose.yml`, PDF §17.1 | Not started |
| Inspecting execution (`-v`, `--json`, `--explain`, `--show-sql`, `--debug`) | How to see every stage's ranks and scores, the SQL plan and the logs | `cli.py`, PDF §16.4 | Not started |

## Phase 1.2: Retriever evaluation and optimization

Study guide: `docs/learning/03_Retriever_Evaluation_and_Optimization.pdf` (Markdown source next to it). Results summary: `docs/evaluation/01_Retriever_Evaluation_Report.pdf`. Section numbers refer to the study guide.

### Data and ground truth

| Concept | Why it matters for this project | Where it appears | Status |
|---|---|---|---|
| CUAD's SQuAD 2.0 format: context, qas, answers, `is_impossible` | The only source of expert ground truth for the 41 clause types | `evaluation/cuad_labels.py`, PDF §1 | Not started |
| Character offsets and half-open intervals `[start, end)` | Answers and chunks share one coordinate system, so relevance needs no text matching | `cuad_labels.AnswerSpan`, `relevance.overlap`, PDF §1.4, §2.5 | Not started |
| Relevance rule (overlap ≥ 1 character, binary) and its edge cases | Defines what "correct" means; split spans, gaps, absent clauses | `evaluation/relevance.py`, PDF §2.5–2.6 | Not started |
| Contract-level train / dev / test split | Prevents tuning on the test set and leakage between correlated queries | `evaluation/splits.py`, `config/eval/cuad_split_v1.json`, PDF §2.2 | Not started |
| Ground-truth isolation | Answers must never reach the retriever | `dataset.load_queries`, `runner.run_query`, PDF §2.7 | Not started |
| Contract setting vs corpus setting | What the agent does (one contract) vs portfolio search | `dataset.build_dataset`, PDF §2.3 | Not started |
| Query formulations, and labelling rewrites as rewrites | Real CUAD questions vs derived queries; the change that mattered | `dataset.FORMULATIONS`, PDF §2.4, §5.2 | Not started |

### Metrics and statistics

| Concept | Why it matters for this project | Where it appears | Status |
|---|---|---|---|
| Recall@K (and Hit@K, Precision@K) | Primary metric: evidence available to a K-chunk generator | `evaluation/metrics.py`, PDF §3.1 | Not started |
| MRR (with cutoff @10) | Position of the first correct chunk; guard metric | `metrics.reciprocal_rank`, PDF §3.2 | Not started |
| nDCG@K with binary relevance | Order quality inside the top K; guard metric | `metrics.ndcg_at_k`, PDF §3.3 | Not started |
| SpanRecall@K | Chunking-independent recall | `metrics.span_recall_at_k`, PDF §3.1 | Not started |
| Random baseline (analytical expectation) | Gives every score a reference point | `scoring.random_expectation`, PDF §3.4 | Not started |
| Cluster bootstrap and paired differences | Honest uncertainty with correlated queries; "significant" means the interval excludes 0 | `metrics.cluster_bootstrap`, `scoring.paired_difference`, PDF §3.5 | Not started |
| Pre-declared decision rules and the winner's curse | Why picking the best of 20 noisy variants is not an improvement | `scoring.py` docstring, `scripts/eval_report.py::check_decisions`, PDF §3.7, §5.3 | Not started |
| Latency measurement: warm vs cold, median vs p95, stage timing | Quality must be weighed against cost | `runner.run_queries`, PDF §3.6, §4.4 | Not started |

### Experiments and findings

| Concept | Why it matters for this project | Where it appears | Status |
|---|---|---|---|
| One-factor-at-a-time experiments with config overrides and sweeps | Reproducible, attributable changes | `evaluation/experiment.py`, `experiments/retrieval/configs/`, PDF §5.1 | Not started |
| Why the cross-encoder failed with the CUAD template, and the query fix | The main result of the phase | PDF §4.3, §5.2 | Not started |
| BM25 k1 and b, stopwords, negations, stemming in practice | What tuning BM25 does (and does not do) on contracts | `retrieval/bm25.py`, PDF §5.3–5.5 | Not started |
| HNSW vs exact search; iterative scan with filters | Whether the vector index loses results | `evaluation/ann.py`, PDF §5.6 | Not started |
| RRF robustness to k, weights, depth | Why defaults were kept | PDF §5.7 | Not started |
| Reranking pool size: quality vs latency | The cost lever of the cascade | PDF §5.8 | Not started |
| Reading failure analyses: outcomes, confusions, per-category splits | Averages hide where a component helps or hurts | `evaluation/analysis.py`, PDF §6.6, §7 | Not started |
| Leakage, generalization and the limits of CUAD | Defending results in an interview | PDF §7.5–7.8, §8 | Not started |


## Phase 1.3: Generator development, evaluation and optimization (in progress)

Study guide: `docs/learning/04_Generator_Development_Evaluation_and_Optimization.pdf` (being written; Markdown
source next to it). Section numbers will be added when the guide is finished.

### Generation and grounding

| Concept | Why it matters for this project | Where it appears | Status |
|---|---|---|---|
| Grounded generation: answer only from supplied evidence, or abstain | A contract answer that is not in the contract is worse than no answer | `generation/prompts.py` (V2_SYSTEM rules) | Not started |
| Evidence labels (E1..En) instead of chunk ids; hiding the document title | The model cannot invent ids, and CUAD titles would leak the Document Name answer | `generation/context.py` | Not started |
| Context preparation: ordering, duplicates, overlap, token budget, no silent truncation | What the model sees decides what it can quote | `context.prepare_context`, `ContextSettings` | Not started |
| Structured output: JSON described in the prompt vs `response_schema` | Schema-constrained decoding vs instructions; parse-error kinds | `generation/schemas.py`, `parsing.py`, `llm.py` | Not started |
| Gemini API: `generate_content`, `GenerateContentConfig`, temperature, seed, max tokens, thinking budget | How the request is built and what comes back (usage, finish reason, serving model) | `generation/llm.py` | Not started |
| Retries, rate limits, daily quotas, response cache | Reproducible runs that survive 503s and 429s; replay without new API calls | `GeminiClient`, `CachedClient`, `RateLimiter` | Not started |
| Model names as aliases (`model_version`) | The model requested is not always the model that answers; record both | `Attempt.model_version`, `run.json` | Not started |

### Verification and self-reflection

| Concept | Why it matters for this project | Where it appears | Status |
|---|---|---|---|
| Three levels: citation validity, exact-quote validity, semantic support | Code checks the first two; only a reader (human or judge) checks the third | `generation/verification.py`, `judge.py` | Not started |
| Quote tiers: exact, whitespace, typography, wrong_chunk, elided, altered, fabricated | Which differences are harmless and which change legal meaning ("shall" vs "shall not") | `verification.locate_quote`, `check_citation` | Not started |
| Normalisation with an index map back to the original text | Lenient matching but exact offsets in the original contract | `verification._normalize_with_map` | Not started |
| Report vs enforce policy | Flag failures, or remove unsupported citations and abstain if nothing remains | `verification.enforce` | Not started |
| Bounded self-reflection (verifier-driven vs critique-driven) | Extra calls only where a problem was found; the original answer is kept | `generator._reflect`, `choose_final` | Not started |

### Evaluation

| Concept | Why it matters for this project | Where it appears | Status |
|---|---|---|---|
| Building QA examples from CUAD; constructed questions; answerable vs unanswerable | Ground truth for generation; labels kept away from the generator | `evaluation/generation/dataset.py`, `questions.py` | Not started |
| Oracle vs retrieved evidence | Separates generator errors from retriever errors | `runner.evidence_ids`, dataset card | Not started |
| Expected behaviour per example (answer vs abstain) and the four outcomes | Credit for a correct "not in the excerpts" | `scoring.example_row`, `metrics.abstention_outcome` | Not started |
| EM and token F1 with answer normalisation (dates, numbers, punctuation) | Short-answer correctness without penalising formatting | `normalize.py`, `metrics.exact_match`, `token_f1` | Not started |
| Span hit, quote on span, span coverage | API-free correctness proxies based on the expert annotations | `metrics.quote_on_span`, `span_coverage`, `scoring` | Not started |
| LLM-as-judge: separate grounding and correctness calls, biases, calibration | Faithfulness and relevance need a reader; the judge is a measurement with error | `evaluation/generation/judge.py` | Not started |
| ALCE-style citation precision and coverage | Are the citations that support each claim correct and sufficient? | `metrics.citation_scores` | Not started |
| Pre-registered decision rules and amending them openly | Why the dev metric changed under the quota, and why the change was written down before results | `experiments/generation/DECISION_RULES.md` | Not started |
