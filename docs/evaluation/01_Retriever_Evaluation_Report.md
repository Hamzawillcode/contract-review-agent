# 01 — Retriever Evaluation Report

<div class="title-page" markdown="1">

<p class="subtitle">Evaluation Report · Phase 1.2 · Contract Review Agent</p>

| | |
|---|---|
| System under test | Phase 1.1 retriever: BM25, BGE + pgvector, RRF, MiniLM cross-encoder |
| Dataset | CUAD v1, 510 contracts, 41 clause categories; contract-level split train 306 / dev 102 / test 102 |
| Primary metric | Recall@5, contract setting |
| Headline (test) | D (hybrid + cross-encoder) Recall@5 **0.538 → 0.685** after dev tuning; MRR@10 0.463 → 0.597 |
| Date | 2026-12-17 |
| Companion | `docs/learning/03_Retriever_Evaluation_and_Optimization.pdf` explains every concept used here |

</div>

<div class="toc-page" markdown="1">

[TOC]

</div>

## 1. Summary

The Phase 1.1 retriever was evaluated against CUAD's expert annotations on 1,243 held-out (contract, clause category) queries.

- **Baseline (verbatim CUAD questions):** hybrid retrieval was best (Recall@5 0.608 on test). The cross-encoder made results **worse** (0.538).
- **Two changes were kept after dev tuning:** (1) the query is CUAD's category name and description without its template words; (2) the cross-encoder re-scores 20 candidates instead of 30.
- **Result on test:** every system improved significantly. The full pipeline reached Recall@5 **0.685** [0.647, 0.722], Hit@5 0.754 and MRR@10 0.597, and became the best of the four systems. Its reranking stage also became faster (median 150 → 125 ms).
- **What did not help:** BM25 k1/b, stopword and negation handling, stemming removal, dropping the BGE query instruction, RRF k, weights and depth, and larger reranking pools. All were within noise or worse on dev, so the Phase 1.1 settings were kept.
- **Main remaining errors:** date categories confused with each other; *Parties* and *Document Name* (answers located by position, not content); and relevant chunks retrieved but ranked below 5. The cross-encoder helps the large date, name and party categories, but on test it ranks below hybrid in 22 of the 40 categories, mostly smaller clause categories.

## 2. Methodology

### 2.1 Evaluation design

| Element | Choice |
|---|---|
| Unit of evaluation | One query per (contract, category) where the clause is present (contract setting); one query per category over a split's 102 contracts (corpus setting, secondary) |
| Query text | Derived from CUAD's own question: verbatim (`cuad_question`) or with template words removed (`category_description`). No human-written or LLM-generated queries |
| Search scope | Contract setting: filtered to the contract under review (`document_ids`). Corpus setting: the split's 102 contracts |
| Systems | A BM25 · B Dense · C Hybrid (RRF of A and B) · D C + cross-encoder; all from one production call per query, so all four see identical inputs |
| Tuning protocol | One factor at a time, dev split only, paired comparison against the current best |
| Decision rule (fixed in advance) | Keep a change iff Recall@5 improves significantly and neither MRR@10 nor nDCG@5 drops significantly. For a latency-only change: keep iff none of the three drops significantly |
| Test protocol | Test split run once (E90, E91, E95, E96) after all decisions |
| Uncertainty | 95% percentile bootstrap, resampling **contracts** (2,000 resamples, seed 0); paired differences for comparisons |

### 2.2 Dataset

CUAD v1 (Hendrycks et al., 2021; CC BY 4.0), downloaded from Zenodo (MD5-verified in Phase 1.1). CUAD's official split comes from `data.zip` in the CUAD GitHub repository (commit `67faa0e6…`, SHA-256 `f8161d18…`). Its `CUADv1.json` is byte-identical to ours, and its test file lists 102 contracts disjoint from the 408 training contracts.

{{include experiments/retrieval/report/tables/dataset.md}}

### 2.3 Ground-truth methodology

- **Source:** CUAD answer spans `(text, answer_start)`. All 13,823 spans satisfy `context[start:start+len(text)] == text`.
- **Chunks:** the 34,264 Phase 1.1 chunks, each with `char_start` and `char_end` into the same CUAD context string. All were verified against the source text at dataset build.
- **Relevance rule `relevance-v1`:** a chunk is relevant to a (contract, category) query iff it overlaps an expert span of that query by ≥ 1 character. Binary.
- **Edge cases:** multiple and overlapping spans are all used. 199 spans (1.4%) cut across chunks make every overlapping chunk relevant. 2 spans in dropped title lines are recorded as unmatched, and the 2 queries left without any relevant chunk are excluded and counted. Absent clauses (14,208 pairs) are not retrieval queries.
- **Isolation:** queries (`queries.jsonl`) and labels (`ground_truth.jsonl`) are separate files. The runner accepts only answer-free query objects. Labels are loaded after retrieval. An automated check confirms that no query contains answer text of ≥ 20 characters.

### 2.4 Splits and leakage control

- **By contract:** test = CUAD's official 102 test contracts; dev = 102 contracts drawn from the official training contracts with `random.Random(20261217)`; train = the remaining 306, unused and reserved. Manifest `config/eval/cuad_split_v1.json`, SHA-256 `d0b5945000…`.
- **Indexes cover all 510 contracts.** No labels enter them. BM25 IDF statistics include test text, which is unsupervised and matches deployment. Embedding and cross-encoder models are frozen public models.

### 2.5 Metrics

| Metric | Definition | Role |
|---|---|---|
| Recall@K (K = 1, 3, 5, 10) | \(\lvert \text{top}_K \cap R \rvert / \lvert R \rvert\) | **Recall@5 primary**: evidence available to a 5-chunk generator |
| MRR@10 | mean of 1 / rank of the first relevant chunk (0 beyond rank 10) | Guard: the best chunk must not drop |
| nDCG@5, @10 | DCG with binary gains and \(1/\log_2(i+1)\) discount, divided by ideal DCG | Guard: order within the top K |
| Hit@1, Hit@5 | 1 if any relevant chunk is in the top K | Share of queries with at least some evidence |
| SpanRecall@5 | share of expert spans touched by the top 5 | Independent of how spans are cut into chunks |
| Precision@1/5/10, Recall@30 | corpus setting | Many relevant chunks per query there |
| Random baseline | expected value of each metric under a uniformly random ranking, computed exactly per query | Reference point |
| Latency | per-stage wall-clock time, median and p95, warm (after 10 warm-up queries); model load time and cold first query separately | Cost |

## 3. Experimental configuration

| Component | Setting (Phase 1.1 baseline; changes in bold) |
|---|---|
| Chunks | Clause-aware chunker `ff2e4ee0e7f9`: max 400 tokens, overlap 50, min 12; 34,264 chunks |
| A BM25 | bm25s 0.3.17, Lucene variant, k1 = 1.2, b = 0.75, English stopwords (33), Snowball English stemmer; top 50 |
| B Dense | `BAAI/bge-base-en-v1.5` @ `a5beb1e3…`, query instruction on, 768-d, cosine; pgvector 0.8.1 HNSW (m = 16, ef_construction = 64, ef_search = 100, iterative scan `relaxed_order`); top 50 |
| C Hybrid | RRF, k = 60, weights 1 / 1 |
| D Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2` @ `233902d2…`, max length 512; re-scores the first **20** (baseline 30) fused candidates |
| Query | **`category_description`** (baseline `cuad_question`) |
| Software | Python 3.13.18, torch 2.15.0 (MPS), sentence-transformers 6.3.0, transformers 5.27.1, PostgreSQL 17.8 |
| Hardware | Apple M4, 10 cores, 17.2 GB; models on the Apple GPU (MPS); PostgreSQL in Docker on the same machine |
| Code | `code_sha256` `22f22dce116b606c…` for the final runs (no git commits yet) |

## 4. Baselines

{{include experiments/retrieval/report/tables/test_baseline.md}}

<p class="caption">E90 — Phase 1.1 configuration on the test split, 1,243 queries.</p>

The same pattern appeared on dev (E00): BM25 0.593, dense 0.539, hybrid 0.617, cross-encoder 0.554 Recall@5. With CUAD's templated question, the cross-encoder is significantly worse than hybrid: dev −0.063 [−0.091, −0.032].

## 5. Optimization on dev

{{include experiments/retrieval/report/tables/dev_steps.md}}

<p class="caption">Every tuning decision, dev split, 1,372 queries. Δ = paired change against the starting point, with 95% contract-bootstrap interval; * = significant.</p>

Supporting sweeps, all on dev: the BM25 k1 × b grid (20 runs; range of Recall@5 about 0.015), RRF k ∈ {1, 10, 30, 100}, dense weight ∈ {0.5, 0.75, 1.5}, candidate depth (9 combinations), and pool size ∈ {5, 10, 20, 30, 50}. Exact vector search (E21) gave identical ranked lists in the contract setting. The ANN check (E97) measured HNSW recall@10 of 0.962 for unfiltered whole-corpus search and 1.000 for search filtered to 102 contracts. Full tables are in the companion PDF, Section 5.

## 6. Results on the test split

### 6.1 Contract setting

{{include experiments/retrieval/report/tables/test_optimized.md}}

<p class="caption">E91 — optimized configuration on the test split.</p>

{{include experiments/retrieval/report/tables/test_baseline_vs_optimized.md}}

<p class="caption">Paired change E90 → E91 on the same 1,243 queries. All significant.</p>

{{include experiments/retrieval/report/tables/test_system_differences.md}}

<p class="caption">Paired differences between systems, E91.</p>

{{include experiments/retrieval/report/tables/dev_vs_test.md}}

<p class="caption">Recall@5 on dev and test for identical configurations.</p>

### 6.2 Latency

{{include experiments/retrieval/report/tables/test_latency.md}}

![Quality and latency](../../experiments/retrieval/report/figures/test_quality_latency.svg)

### 6.3 Corpus setting (secondary)

{{include experiments/retrieval/report/tables/test_corpus_baseline_vs_optimized.md}}

<p class="caption">E95 → E96, 40 category queries over the 102 test contracts. D's list length equals its pool (30 / 20), so its Recall@30 (in the full tables of the companion PDF) is capped.</p>

## 7. Interpretation

1. **Query wording was the bottleneck, not the retrieval algorithms.** The CUAD template, identical for all 41 categories, misled the MS MARCO cross-encoder. Removing it raised D's test Recall@5 by 0.146 and turned the cross-encoder from a liability into the best system.
2. **BM25 is a strong baseline on contracts.** It beats dense retrieval significantly (test −0.044 Recall@5 for dense). Fusion improves ordering (MRR@10 +0.030 over BM25) more reliably than recall (+0.005 on test, not significant; +0.025 on dev, significant).
3. **The cross-encoder's average gain is concentrated.** It helps dates, document names and parties, which are large categories, and hurts many smaller clause categories. Averages alone would hide this.
4. **Phase 1.1 defaults were well chosen.** Fifteen tuning decisions kept only two changes. Rejected variants differed by less than 0.01 or were significantly worse.
5. **The results generalize within CUAD.** Dev and test Recall@5 agree within 0.02 for every system and both configurations.

## 8. Error analysis

{{include experiments/retrieval/report/tables/test_failure_outcomes.md}}

{{include experiments/retrieval/report/tables/test_failure_confusions.md}}

{{include experiments/retrieval/report/tables/test_chunking.md}}

- **Ranking, not recall, dominates misses:** C retrieves a relevant chunk for 98% of queries but ranks it in the top 5 for 72%.
- **Date categories confuse one another** (Agreement → Expiration Date is the most frequent confusion for every system). These categories overlap by design: CUAD groups them.
- **Parties and Document Name** stay near random for A, B and C. The query words ("parties", "agreement") occur in boilerplate everywhere, while the answer sits in the preamble or title.
- **Chunking is not a major error source:** queries whose answer span was split across chunks have Hit@5 0.778, against 0.753 for the rest. Relevant chunks are longer than average (median 183 vs 113 tokens), a bias of chunk-level relevance.
- **Cross-encoder demotions** happen when its best score is very low (example in the companion PDF, Section 6.9): it finds no answer-like text and its ordering is close to arbitrary.

## 9. Limitations

- Chunk-level binary relevance depends on the chunker and favors long chunks; SpanRecall@5 is reported as a check.
- CUAD labels can be incomplete, so scores are lower bounds. Contracts are English SEC filings with templated questions. Absent clauses are not scored.
- The corpus setting has 40 queries: intervals are about ±0.1.
- Latency comes from one laptop (Apple M4 / MPS) and varies between runs (dense median 18–30 ms across identical runs).
- Test results have been viewed. Any further idea inspired by them (for example category-aware reranking) needs fresh evaluation data: the 306 reserved contracts.
- Pre-training exposure of BGE and MiniLM to EDGAR contracts cannot be checked.
- Retrieval metrics measure evidence availability, not answer correctness; that is evaluated in Stage 2.

## 10. Artifacts

| What | Where |
|---|---|
| Experiment definitions | `experiments/retrieval/configs/E*.toml` |
| Raw per-query results (ranked ids + scores), per-query metrics, summaries, run records | `experiments/retrieval/runs/<run>/` (`retrieval.jsonl.gz`, `metrics_per_query.csv`, `per_category.csv`, `summary.json`, `run.json`) |
| ANN check | `experiments/retrieval/runs/E97-ann-check__all-corpus/ann.json` |
| Tables, figures, all reported numbers | `experiments/retrieval/report/` (`tables/*.md`, `figures/*.svg`, `report.json`) |
| Dataset card | `experiments/retrieval/dataset_card.json` (the dataset itself is rebuilt with `cra eval dataset`) |
| Split | `config/eval/cuad_split_v1.json` |
| Run logs | `data/logs/eval/` (ids and counts only) |
