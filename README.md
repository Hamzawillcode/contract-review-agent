# Contract Review Agent

The Contract Review Agent reads a commercial contract and works through it in five steps:

1. It finds 41 types of clauses.
2. It scores the contract's risk against a configurable playbook.
3. It drafts redlines (proposed edits).
4. It pauses for a lawyer to approve, edit or reject each one.
5. It finishes the review.

Every clause the agent reports must be backed by a quote that code has checked, character for character, against the contract text.

The system was evaluated on **CUAD**, a public set of 510 commercial contracts labelled by lawyers. It was also compared with a **long-context** approach that sends the whole contract to the model in one call.

Every number in this file was measured. The full results, with confidence intervals and error analysis, are in [docs/results/Contract_Review_Agent_Results.pdf](docs/results/Contract_Review_Agent_Results.pdf).

| Headline result | Value |
|---|---|
| Retrieval, 1,243 test queries | Recall@5 **0.685** for hybrid + reranker, against 0.538 before tuning |
| Quotation verifier | Accepted all 323 harmless variants of real clauses; rejected all 591 altered ones |
| Self-reflection on the dev set | Quotes verified 0.872 → **1.000**; clauses whose quote overlaps the lawyers' highlighted text 0.802 → **0.876** |
| End to end, 5 test contracts × 41 clause types | Clause F1 **0.792** (RAG) / **0.835** (long context); risk-flag F1 0.923 / 0.919 |
| Held out, 5 more test contracts | Clause F1 **0.768** (RAG) / **0.907** (long context) |
| RAG vs long context, cost | Long context was 2.8× cheaper on short contracts. RAG was cheaper on the 3 longest contracts (67–77k tokens) |
| Tests | 189 automated tests pass |

---

## Contents

1. [What happens to one contract](#1-what-happens-to-one-contract)
2. [Technologies and where each is used](#2-technologies-and-where-each-is-used)
3. [Architecture](#3-architecture)
4. [Data: CUAD and the splits](#4-data-cuad-and-the-splits)
5. [Clause-aware chunking](#5-clause-aware-chunking)
6. [Retrieval: BM25, pgvector, RRF and the cross-encoder](#6-retrieval-bm25-pgvector-rrf-and-the-cross-encoder)
7. [Generation, the quotation verifier and self-reflection](#7-generation-the-quotation-verifier-and-self-reflection)
8. [Risk scoring with the playbook](#8-risk-scoring-with-the-playbook)
9. [Redlines and the lawyer approval step](#9-redlines-and-the-lawyer-approval-step)
10. [How LangGraph is used](#10-how-langgraph-is-used)
11. [Where LangSmith is used](#11-where-langsmith-is-used)
12. [How Gemini is called](#12-how-gemini-is-called)
13. [Evaluation methodology](#13-evaluation-methodology)
14. [Results](#14-results)
15. [Limitations](#15-limitations)
16. [Repository map and commands](#16-repository-map-and-commands)
17. [Interview questions and short answers](#17-interview-questions-and-short-answers)

---

## 1. What happens to one contract

Take a supply agreement under review in RAG mode:

1. **Load.** The contract was split earlier into clause-sized chunks, stored in PostgreSQL with their embeddings.
2. **Retrieve.** The agent asks one question per clause type, 41 in all. For "Cap On Liability", for example, the query is the clause type's name plus CUAD's description of it. Hybrid search returns the 5 most relevant chunks of *this* contract.
3. **Extract.** Gemini reads the 5 chunks, labelled E1–E5, and returns JSON: is the clause there, what does it say, and verbatim quotes, each tied to an excerpt label.
4. **Verify.** Code checks that every quote really appears in the excerpt it cites.
    - If a quote fails, the model is shown the problem and revises its answer.
    - A quote that still fails is removed.
    - A clause counts as present only if a verified quote survives.
5. **Presence check.** One extra call re-reads every clause reported present. It catches cases like "No third party benefits from this Agreement" being counted as a *Third Party Beneficiary* clause.
6. **Score risk.** The playbook rules fire. For example, "Cap On Liability is absent" is a high-severity finding. The findings become a 0–100 risk score and a band (low, medium or high).
7. **Draft redlines.** A risky clause gets an *amendment*, which quotes the passage to replace; a missing protection gets an *insert*, such as a new liability-cap clause.
8. **Lawyer review.** The run pauses and saves its state in PostgreSQL. A lawyer approves, edits or rejects each redline, even days later from another process, and the run finishes with a report.

In **long-context mode**, steps 2–3 become a single call: the whole contract goes in, and one reply covers all 41 clause types. Steps 4–8 are the same.

---

## 2. Technologies and where each is used

| Technology | Version | Role in this project | Code |
|---|---|---|---|
| **LangGraph** | 1.3.4 | The agent's workflow: nodes, conditional routing, parallel fan-out over 41 clause types, pause and resume for the lawyer | [agent/graph.py](src/contract_review/agent/graph.py) |
| **Gemini** (google-genai SDK) | SDK 3.11.1 | Clause extraction, self-reflection revisions, the presence check, redline drafting, and the evaluation judge | [generation/llm.py](src/contract_review/generation/llm.py) |
| **PostgreSQL + pgvector** | 17.8 + 0.8.1, Docker on port 5434 | Stores contracts, chunks and 768-dimension embeddings; HNSW index for vector search; also stores LangGraph checkpoints | [storage/schema.sql](src/contract_review/storage/schema.sql), [storage/database.py](src/contract_review/storage/database.py) |
| **BM25** (bm25s, PyStemmer) | 0.3.17 | Keyword retrieval | [retrieval/bm25.py](src/contract_review/retrieval/bm25.py) |
| **BGE embeddings** (`BAAI/bge-base-en-v1.5`, sentence-transformers) | pinned revision | Turns chunks and queries into vectors for semantic search | [retrieval/embedder.py](src/contract_review/retrieval/embedder.py), [retrieval/dense.py](src/contract_review/retrieval/dense.py) |
| **Reciprocal Rank Fusion** | own code | Merges the BM25 and vector rankings | [retrieval/fusion.py](src/contract_review/retrieval/fusion.py) |
| **Cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | pinned revision | Re-scores the fused candidates and keeps the best 5 | [retrieval/reranker.py](src/contract_review/retrieval/reranker.py) |
| **LangSmith** | 0.18.0 | Tracing: one trace per review, a run per graph node, every model call with prompt, reply, tokens and time | [tracing.py](src/contract_review/tracing.py) |
| **Pydantic** | 2.14 | The answer schemas (`GroundedAnswer`, `Claim`, `Citation`), also sent to Gemini as the structured-output schema | [generation/schemas.py](src/contract_review/generation/schemas.py) |
| **langgraph-checkpoint-postgres** | 3.3.0 | `PostgresSaver`: saves graph state so a paused review can resume | [agent/cli.py](src/contract_review/agent/cli.py) |
| **uv, Python 3.13, pytest** | | Isolated environment and lockfile; 189 tests | [pyproject.toml](pyproject.toml), [tests/](tests/) |
| OpenAI SDK (optional) | 3.73.0 | A second provider behind the same interface. Built and tested offline, but **not used for any result** | [generation/llm.py](src/contract_review/generation/llm.py) |

---

## 3. Architecture

```mermaid
flowchart TD
    A[load_contract<br/>chunks from PostgreSQL] -->|mode = rag| B[retrieve_evidence<br/>41 hybrid searches + rerank]
    A -->|mode = long_context| C[extract_long_context<br/>one call, whole contract]
    B -->|Send x 41, in parallel| D[extract_clause<br/>generate, verify quotes,<br/>reflect, enforce]
    D --> K[check_presence<br/>one call re-checks<br/>every clause found]
    C --> K
    K --> E[assess_risk<br/>playbook rules]
    E -->|risks need redlines| F[draft_redlines<br/>amend or insert,<br/>quote verified]
    E -->|no redlines| H[finalize<br/>report]
    F --> G[human_review<br/>interrupt: lawyer approves,<br/>edits or rejects]
    G --> H
```

**Data flow between components**

```
CLI (cra agent review)
  └─ LangGraph graph.invoke(state, config={thread_id})
       ├─ load_contract ──────── SQL ───────────────► PostgreSQL (chunks table)
       ├─ retrieve_evidence ──── BM25 index (local files)
       │                     └── SQL  ORDER BY embedding <=> query ► pgvector HNSW
       │                     └── cross-encoder (local model)
       ├─ extract_clause ×41 ─── HTTPS JSON ─────────► Gemini API ──► GroundedAnswer JSON
       │                     └── verifier (pure Python, no model)
       ├─ check_presence ─────── HTTPS ──────────────► Gemini
       ├─ assess_risk ────────── config/playbook.toml (pure Python)
       ├─ draft_redlines ─────── HTTPS ──────────────► Gemini  + verifier
       └─ human_review ───────── interrupt() ────────► state saved by PostgresSaver
  every node and model call ──── traces ─────────────► LangSmith
```

---

## 4. Data: CUAD and the splits

- **CUAD v1:** 510 commercial contracts (licence, supply, franchise, joint venture and so on) taken from SEC filings.
    - Lawyers highlighted the text of 41 clause types in each contract: 13,823 highlighted passages, called *expert spans*.
    - When a clause type is absent, there is no span. This gives the ground truth for presence ("is there a non-compete?") and for location ("where is it?").
- **Splits are by contract, never by question.**
    - **Test:** CUAD's official 102 test contracts.
    - **Dev:** a seeded 102 contracts.
    - **Train:** the remaining 306.
    - Every choice was tuned on dev. Each test result was measured once, after tuning ended. Splitting by contract stops the same contract's text from leaking from tuning into testing.
- **Code:** [ingestion/cuad.py](src/contract_review/ingestion/cuad.py) loads CUAD's SQuAD-style JSON and checks that every span's character offsets match the text. [evaluation/splits.py](src/contract_review/evaluation/splits.py) builds the splits, and the split is saved in [config/eval/cuad_split_v1.json](config/eval/cuad_split_v1.json).

---

## 5. Clause-aware chunking

**Why:** lawyers, and CUAD's labels, think in clauses: "the termination clause", "the non-compete in 8.2". Fixed-size windows cut a clause in half or glue two unrelated clauses together, and both hurt retrieval.

**How** ([chunking/clause_chunker.py](src/contract_review/chunking/clause_chunker.py)):

1. Find clause boundaries: `EXHIBIT`, `ARTICLE`, `Section N`, numbered headings (`1.`, `1.1`, `2.2.2`) and ALL-CAPS heading lines.
    - Many CUAD texts put a whole page on one line, so markers are also detected mid-line.
    - A mid-line number counts only if it continues the clause numbering (after 3.4: 3.4.1, 3.5 or 4). This rejects lists, amounts and cross-references.
2. Turn each span between boundaries into a unit with a heading path, such as `ARTICLE 5 TERMINATION > 5.2 Notice`.
3. Merge units that are only a heading, or under 12 tokens, into the next unit.
4. Split units over **400 tokens**: at paragraph breaks first, then (a)/(i) items, then sentences, semicolons and finally words. Consecutive parts of one clause overlap by 50 tokens. Overlap is never applied across clause boundaries.
5. Store each chunk with exact character offsets (`document_text[char_start:char_end] == chunk.text`), page numbers when the source is a PDF, and the heading path prepended to the text that BM25 and the embedder read.

**Why 400 tokens:** both neural models read at most 512 tokens, and the cross-encoder must fit the query *and* the chunk into those 512.

**Result:** 34,264 chunks across 510 contracts. On the test split, only 36 of 1,243 expert spans are cut across two chunks.

---

## 6. Retrieval: BM25, pgvector, RRF and the cross-encoder

The production retriever, called **System D**, works in four stages for one clause type in one contract:

```
query = "<clause type>. <CUAD description>"
  ├─ BM25 top 50  ─┐
  │                ├─► RRF fusion ─► top 20 ─► cross-encoder ─► top 5 chunks to the model
  └─ pgvector top 50 ┘
```

Search is filtered to the contract under review.

### 6.1 BM25 (keyword search)

- **What:** a score for how well a chunk's words match the query's words, weighting rare words more.
- **Formula** (Lucene variant, as in Elasticsearch):

  `score(q, d) = Σ over query terms t of IDF(t) · f(t,d)·(k1+1) / ( f(t,d) + k1·(1 − b + b·|d|/avgdl) )`

    - `f(t,d)` is how often term t appears in chunk d.
    - `|d|/avgdl` is the chunk's length relative to the average chunk length.
    - `IDF(t) = ln(1 + (N − n_t + 0.5)/(n_t + 0.5))`: a term that appears in few chunks scores higher.
    - **k1 = 1.2** controls how fast repeats of a word stop adding score.
    - **b = 0.75** controls how much long chunks are penalized.
- **Text processing:** a Snowball English stemmer maps terminate, termination and terminated to `termin`. English stopwords are removed.
- **Strength:** exact legal terms such as "indemnify", "most favored nation" and "Delaware".
- **Weakness:** synonyms. "May end this agreement at any time" shares few words with "termination for convenience".

### 6.2 Dense retrieval with pgvector (semantic search)

- **Embedding model:** `BAAI/bge-base-en-v1.5`, which produces 768-dimension vectors normalized to length 1.
    - Queries get BGE's instruction prefix, "Represent this sentence for searching relevant passages: ". Chunks do not.
    - The model is pinned to an exact Hugging Face revision, so every run uses the same weights.
- **Storage:** an `embedding vector(768)` column in the `chunks` table.
- **Index:** HNSW (Hierarchical Navigable Small World), a graph of vectors searched greedily from coarse layers to fine ones. It is approximate but fast.
    - Build settings: `m = 16` links per node and `ef_construction = 64`.
    - Query setting: `hnsw.ef_search = 100`, the size of the candidate list.
- **Query:** `ORDER BY embedding <=> $query LIMIT k`, where `<=>` is pgvector's cosine-distance operator (0 means the same direction).
    - The search is filtered to one contract, so pgvector 0.8's `hnsw.iterative_scan = relaxed_order` keeps scanning until enough matching rows are found.
- **Measured approximation error:**
    - Over the whole corpus, HNSW found 0.962 of the exact top 10 at ef_search 100, in about 4 ms against 76 ms for exact search.
    - Filtered to one contract, PostgreSQL chose an exact plan.
- **Strength:** meaning over wording. **Weakness:** can miss exact terms and numbers.

### 6.3 Reciprocal Rank Fusion (RRF)

- **Formula:** `RRF(chunk) = Σ over lists L of 1 / (k + rank_L(chunk))`, with **k = 60**, the value from the original paper (Cormack et al., 2009).
- **Why ranks rather than scores:** a BM25 score of 14.2 and a cosine similarity of 0.83 are on unrelated scales, but "1st in BM25" and "3rd in dense" can be compared.
- **Worked example:** BM25 ranks A, B, C and dense ranks C, A, D.
    - A gets 1/61 + 1/62 = 0.0325.
    - C gets 1/63 + 1/61 = 0.0323.
    - The fused order is A, C, B, D.
    - A chunk both retrievers like rises to the top.

### 6.4 Cross-encoder reranking

- **Bi-encoder versus cross-encoder:**
    - A **bi-encoder** (BGE) embeds query and chunk *separately* and compares two vectors. It is fast, because chunk vectors are precomputed.
    - A **cross-encoder** reads query and chunk *together* (`[CLS] query [SEP] chunk [SEP]`), so every query word attends to every chunk word. It is more precise, but it must run once per pair, so it only re-scores the top 20 fused candidates.
- **Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`. It adds about 125 ms per query (median).

### 6.5 Retrieval results (test split, 1,243 queries, 95% bootstrap intervals)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@5 | Median latency |
|---|---:|---:|---:|---:|---:|---:|
| Random ranking | 0.047 | 0.164 | 0.279 | 0.118 | 0.110 | – |
| A: BM25 | 0.379 | 0.652 | 0.728 | 0.565 | 0.557 | 5.5 ms |
| B: Dense (BGE + pgvector) | 0.357 | 0.608 | 0.712 | 0.530 | 0.517 | 19.8 ms |
| C: Hybrid (RRF) | 0.406 | 0.656 | 0.763 | 0.595 | 0.575 | 25.7 ms |
| **D: Hybrid + cross-encoder** | **0.406** | **0.685** [0.647, 0.722] | **0.776** | **0.597** | **0.587** | 151.8 ms |

**Tuning on dev.** The biggest gain came from rewriting the query: the verbatim CUAD question became `"<clause type>. <CUAD description>"`. That raised System D's Recall@5 from 0.538 to 0.685 on test (+0.146, interval [+0.125, +0.167]). Reranking 20 candidates instead of 30 changed no metric significantly and cut the rerank stage's median time on dev from 138 ms to 121 ms.

**Reading.**
- BM25 beats dense search alone on contracts, because legal language repeats exact terms.
- Fusion helps most at deeper ranks (Recall@10 0.763 against 0.728).
- The reranker improves the top 5, which is exactly what the model sees.

---

## 7. Generation, the quotation verifier and self-reflection

### 7.1 The grounded answer

The model must return a `GroundedAnswer` ([generation/schemas.py](src/contract_review/generation/schemas.py)):

```jsonc
{
  "answerability": "answered",          // or "insufficient_evidence"
  "short_answer": "Yes",
  "answer": "Either party may terminate on 90 days' written notice ...",
  "claims": [
    {"statement": "Either party may terminate for convenience",
     "kind": "explicit",
     "citations": [{"evidence_id": "E2", "quote": "either party may terminate this Agreement upon ninety (90) days"}]}
  ],
  "uncertainty": null
}
```

### 7.2 The code-based quotation verifier

[generation/verification.py](src/contract_review/generation/verification.py) runs pure Python, with no model involved. For every citation it checks two things:

1. **The label exists.** A citation to an excerpt the model was never shown, such as E99, is flagged `invalid_evidence_id`.
2. **The quote is in that excerpt.** Checks go from strictest to loosest:
    - **exact:** the quote is a substring of the excerpt.
    - **whitespace:** they match after collapsing runs of spaces.
    - **typography:** they match after mapping curly quotes, dashes and ellipses to plain ASCII.
    - Otherwise the verifier looks for the quote in *another* excerpt (`wrong_chunk`), then for "..." joins of real passages (`elided`). It then grades how much of the quote appears in order:
        - `altered` when word-sequence similarity is at least 0.75 (for example, a "not" was added);
        - `fabricated` below that.

Every verified quote is mapped back to character offsets in the contract, so it can be compared with the lawyers' spans.

**Test of the verifier:** controlled edits of 193 real expert spans.

| Variant | Expected | Result |
|---|---|---|
| Unchanged, whitespace collapsed, curly quotes, wrapped in quote marks (323 variants) | verified | 323/323 |
| "shall" → "shall not", "may" → "shall", a digit changed, a word deleted, two words swapped (591 variants) | rejected | 591/591 |
| Correct quote cited to the wrong excerpt, or to a label that does not exist (289) | flagged | 289/289 |

**What it cannot do:** it proves the text *exists*; it cannot tell whether the text *supports the claim*. A real quote of "no third party shall benefit" can still be cited as a Third Party Beneficiary clause. The presence check (7.4) and the LLM judge (13) cover that gap.

### 7.3 Self-reflection

**Policies compared on the dev set** (161 questions):
- **G00, baseline:** the model's answer as generated.
- **G04, enforce:** quotes that fail verification are deleted. An answer with no verified quote left becomes "insufficient evidence".
- **G05, reflection** (the configuration that was kept): when the verifier finds a problem, the model is shown the verifier's findings and the same excerpts, and revises, up to 2 times. Enforcement then removes anything that still fails.

| Dev results (oracle evidence / retrieved evidence) | G00 baseline | G04 enforce | G05 reflection |
|---|---:|---:|---:|
| Quotes verified | 0.872 / 0.896 | 1.000 / 1.000 | **1.000 / 1.000** |
| Span hit: a verified quote overlaps the expert span | 0.802 / 0.872 | 0.802 / 0.872 | **0.876 / 0.965** |
| Wrong abstentions | 0.107 / 0.067 | 0.174 / 0.101 | **0.107 / 0.034** |
| Tokens per question (oracle) | 1,055 | 1,055 | 1,414 |

**Lesson:** enforcement alone is too blunt. When a correct answer's only quote is slightly off, deleting the quote turns the answer into an abstention. Reflection *fixes the quote* instead, for 1.14 calls per question and about 30% more tokens.

**Note on G01/G02:** these were alternative prompts and schema-constrained output. They could not be completed within the free quota, so they were not adopted.

### 7.4 Presence check

**The problem:** the end-to-end error analysis found answers such as "No, no third parties benefit from this Agreement" counted as a *Third Party Beneficiary* clause. They had a verified quote, but it was the clause that excludes the category.

**The fix:** [agent/presence.py](src/contract_review/agent/presence.py) makes **one structured call per contract**.
- It sends each claimed clause with its CUAD definition, the answer and the verified quotes, never the whole contract.
- It asks whether each quote shows that the contract contains that clause type. Findings judged "does not contain" become absent.
- If the call fails, the decisions are left unchanged and the error is recorded.

**Results:**
- **In-sample, on the 5 contracts the fix was designed on:** 8 false clauses withdrawn and 0 true ones lost.
- **Held out, on 5 fresh contracts:** RAG's hallucinated-clause rate fell 0.099 → 0.053, but 3 true clauses were withdrawn. It trades a little recall for precision.

### 7.5 Long-context mode

- **What is sent:** the whole contract, split into labelled excerpts in document order, with all 41 clause types.
- **What comes back:** one reply covering every clause type, checked by the same verifier.
- **Revision:** when quotes fail, one revision call shows the model the verifier's findings for just those clause types.
- **Limits:** up to 250k input tokens and 32,768 output tokens. The longest CUAD contract is about 85k tokens.

---

## 8. Risk scoring with the playbook

[config/playbook.toml](config/playbook.toml) holds 18 rules. A firm can edit them without touching code.

| Example rule | Fires when | Severity | Redline |
|---|---|---|---|
| uncapped-liability | Uncapped Liability is present | high | amend |
| no-liability-cap | Cap On Liability is absent | high | insert |
| non-compete | Non-Compete is present; lowered one level if a Competitive Restriction Exception exists | high | amend |
| change-of-control | Change Of Control is present | medium | amend |
| no-governing-law | Governing Law is absent | low | insert |

**Score formula** ([risk/playbook.py](src/contract_review/risk/playbook.py)):

`score = 100 × (sum of fired rule weights) / (sum of all rule weights)`

- Weights: low = 1, medium = 2, high = 3.
- A mitigating clause lowers a rule's severity by one level.
- Bands: medium from 20, high from 40.

**How risk is evaluated:** the same playbook is applied twice, once to the agent's clause decisions and once to CUAD's labels, and the fired rules are compared.
- This measures how much extraction errors change the risk output.
- It does not test whether the playbook is good legal policy.

---

## 9. Redlines and the lawyer approval step

**Drafting** ([redlines/drafter.py](src/contract_review/redlines/drafter.py)):
- **amend:** the model returns the exact passage to replace and new text that moves it to the playbook's position.
    - The passage goes through the same quotation verifier.
    - If it is not found, the model gets one revision; if it still fails, the redline is marked *unverified* so the lawyer can see it.
- **insert:** for a missing protection, the model drafts a clause to add.

**Approval:**
- Every redline starts as `pending`. Only a lawyer's decision changes it.
- `human_review` calls LangGraph's `interrupt()`. The graph stops, and `PostgresSaver` stores the full state under a `thread_id`.
- `cra agent approve <thread> --reject R-no-liability-cap --edit "R-no-governing-law=..."` runs as a new process and resumes the graph with `Command(resume=decisions)`. It then finalizes the report.

**Recorded demo:** a joint filing agreement got 2 insert redlines. One was rejected, because a liability cap makes no sense in a joint SEC filing. The other was approved with an edit naming the governing state. The reviewer in the demo was the developer, not a practising lawyer.

---

## 10. How LangGraph is used

| LangGraph feature | How the project uses it |
|---|---|
| `StateGraph(ReviewState)` | The state is a `TypedDict`: document id, mode, evidence, extractions, risk, redlines, decisions, report, timings and errors. Each node returns only the keys it changes |
| Reducers via `Annotated[...]` | 41 parallel branches all write `extractions`. The custom reducer `merge_by_category` merges them by clause type, and a later record replaces an earlier one (the presence check uses this). `timings` and `errors` use `operator.add`, so the lists concatenate |
| `add_conditional_edges` | `route_mode` chooses RAG or long context. `route_redlines` skips drafting when no rule needs a redline |
| `Send` (map-reduce fan-out) | `fan_out` returns 41 `Send("extract_clause", {...})` objects, one per clause type, run with `max_concurrency = 4` |
| `interrupt()` + `Command(resume=...)` | Human in the loop (Section 9) |
| Checkpointer | `graph.compile(checkpointer=PostgresSaver(...))` saves state after every step, so a paused review survives a restart |
| `review_mode = "auto"` | Evaluation runs skip the interrupt and keep every redline pending, so they never wait for a person |

**Inspecting the graph:** `cra agent graph` prints the graph as a Mermaid diagram.

---

## 11. Where LangSmith is used

LangSmith is used for **tracing and debugging**, not for scoring.

- **How it is switched on:** `.env` sets `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT=contract-review-agent`. [tracing.py](src/contract_review/tracing.py) reads them at start-up, and the CLI prints whether tracing is on.
- **What is traced automatically:** LangGraph reports one **trace per review** to LangSmith, with a child run per node (`load_contract`, `retrieve_evidence`, each `extract_clause`, `check_presence` and so on).
- **What needed code:** the model calls use the google-genai SDK directly, not LangChain, so LangSmith would not see them. `TracedClient` wraps the client with LangSmith's `@traceable(run_type="llm")`. Each Gemini call then appears *inside* the node that made it, with:
    - the prompt and the reply;
    - the model name, sent as `ls_model_name`, with `ls_provider = google_genai`;
    - token usage (`usage_metadata`), the model version that actually served the call, whether it came from the local cache, and the time taken.
- **What was recorded:** 223 traces and 1,091 model-call runs over 2026-12-18 and 2026-12-19. They cover the evaluation reviews, the approval demo and the judge's calls. Counted with the LangSmith API on 2026-12-20.
- **What it was used for:**
    - seeing which nodes ran and in what order;
    - reading the exact prompt and reply when an answer looked wrong;
    - finding slow or failing calls;
    - checking token counts.
- **Confidential contracts:** set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true`. Traces then keep the structure, timings and token counts but not the text. CUAD is public, so the hiding was not switched on here.
- **What it was not used for:** LangSmith datasets and evaluation experiments. All metrics come from the project's own scorers against CUAD labels (Section 13). The retrieval and generator experiments ran before tracing was added.

---

## 12. How Gemini is called

[generation/llm.py](src/contract_review/generation/llm.py) has one small `LLMClient` interface with four implementations: Gemini, OpenAI, a fake client for tests, and a cache.

| Setting | Value and reason |
|---|---|
| Model | `gemini-2.5-flash` requested. The free tier served `gemini-3.5-flash-lite`, and the served version is recorded on every call |
| Temperature | 0.2: a grounded answer should be the most likely reading of the evidence, not a creative one |
| Max output tokens | 2,048 per clause answer; 32,768 for the long-context reply |
| Thinking | Off for the generator (`thinking_budget = 0`); dynamic (−1) for the judge, which should reason before its verdict |
| Structured output | Prompt-described JSON parsed with Pydantic, for the generator. Schema-constrained decoding for the presence check, the redlines and the judge |
| Retries | Up to 6 attempts on 408, 429 and 5xx errors, with exponential backoff, or the server's suggested retry delay when it gives one |
| Cache | Responses are stored under a hash of the full request. Re-running an evaluation replays them for free, and only new or changed calls reach the API |

**Cost** is estimated from measured token counts at the served model's list price: $0.30 per million input tokens and $2.50 per million output tokens. The billed cost was $0, because everything ran on the free tier.

---

## 13. Evaluation methodology

The system was evaluated at three levels, matching how a RAG system can fail.

| Level | Question | Data | Metrics |
|---|---|---|---|
| Retriever | Does the right clause reach the model? | 1,243 test queries (contract × clause type with an expert span) | Recall@k, MRR@10, nDCG@k, latency |
| Generator | Given evidence, is the answer correct and grounded? | 161 dev questions (21 short-answer, 100 clause, 40 unanswerable), with oracle and retrieved evidence | Span hit, quotes verified, correct and wrong abstention, EM and F1, judge scores |
| Agent, end to end | Does the full review match the lawyers' labels? | 13 test contracts × 41 clause types | Clause P/R/F1, hallucinated-clause rate, risk-flag F1, cost, latency |

### Key metric definitions

- **Relevant chunk:** a chunk that overlaps an expert span for that clause type.
- **Recall@k:** the share of a query's relevant chunks found in the top k, averaged over queries. **MRR:** 1 / rank of the first relevant chunk, averaged over queries. **nDCG@k:** rewards relevant chunks near the top of the ranking.
- **Clause presence:** a clause type is predicted present when the final answer keeps at least one verified quote. Precision, recall and F1 are computed over (contract, clause type) decisions.
- **Hallucinated-clause rate:** false positives divided by the clause types that are absent in CUAD.
- **Span hit:** for a correctly found clause, does a verified quote overlap the expert span?
- **Risk-flag F1:** compares the playbook rules fired from the agent's decisions with those fired from CUAD's labels.

### The RAG Triad

| Triad leg | Measured by |
|---|---|
| **Context relevance** | Context precision: the share of chunks shown that overlap an expert span. Context hit: at least one shown chunk does. Both use the labels, not a model |
| **Groundedness / faithfulness** | The code verifier: is each quote real? The LLM judge: does each claim follow from the excerpts? |
| **Answer relevance** | The LLM judge's 1–5 relevance score, mapped to 0–1 |

Answer correctness against CUAD's expert text is judged separately.

### LLM-as-a-judge

[evaluation/generation/judge.py](src/contract_review/evaluation/generation/judge.py) makes two separate calls per answer, so the reference cannot bias the grounding check:

1. **Grounding (no reference shown).** The judge splits the answer into claims and labels each one supported, partly supported or not supported by the excerpts. It also rates relevance.
2. **Correctness (no excerpts shown).** The judge compares the answer with CUAD's expert text.

**Safeguards:**
- temperature 0, a fixed rubric and structured output;
- a second, larger model re-judged a 9-clause sample, and it agreed on every unsupported-claim and correctness verdict.

**Known bias:** the main judge is the same model family as the generator, so it may prefer that model's answers.

### Statistics and rigour

- **Confidence intervals:** 95% intervals come from a **contract-cluster bootstrap** (2,000 resamples). Questions from the same contract are resampled together, because they are not independent.
- **Comparisons:** paired differences on the same queries.
- **Decision rules:** the rules for adopting a change were written before seeing its results ([experiments/generation/DECISION_RULES.md](experiments/generation/DECISION_RULES.md)).
- **Run records:** every run saves a fingerprint of its settings, prompt hashes, dataset hashes and package versions in `run.json`.

---

## 14. Results

### End to end on 5 test contracts (E2E-v1)

| Metric | RAG | Long context |
|---|---:|---:|
| Clause-presence F1 | 0.792 | 0.835 |
| Hallucinated-clause rate | 0.093 | 0.062 |
| Risk-flag F1 | 0.923 | 0.919 |
| Risk-score error (0–100 scale, mean absolute) | 2.9 | 1.8 |
| Judge faithfulness / correctness (RAG, 53 answers) | 0.986 / 0.908 | – |
| LLM calls per contract | 47.8 | 4.0 |
| Estimated cost per contract | $0.0332 | $0.0119 |
| Median wall-clock time per contract | 165.3 s | 6.6 s |

After adding the presence check and the long-context revision (E2E-v2, same contracts, so in-sample), F1 rose to **0.844** (RAG) and **0.879** (long context).

### Held-out and long contracts

| Metric | Fresh 5: RAG | Fresh 5: Long context | Longest 3: RAG | Longest 3: Long context |
|---|---:|---:|---:|---:|
| Clause-presence F1 | 0.768 | 0.907 | 0.730 | 0.833 |
| Hallucinated-clause rate | 0.053 | 0.039 | 0.123 | 0.193 |
| Context hit (a relevant chunk was shown) | 0.774 | 1.000 | 0.500 | 1.000 |
| Estimated cost per contract | $0.0362 | $0.0190 | $0.0569 | $0.0750 |

### RAG versus long context: what the comparison shows

- **Accuracy.** Long context was more accurate on every set. RAG's main weakness is retrieval: on the longest contracts, a relevant chunk reached the model for only half the present clauses, because many more chunks compete for 5 slots.
- **Cost depends on contract length.**
    - RAG always sends 41 × 5 chunks, so its cost grows slowly with length.
    - Long context sends the whole contract, so its cost grows with length. Its revision call resends the contract, which is $0.0263 of the $0.0750 on the longest contracts.
    - The crossover lies between about 17k and 67k tokens.
- **Latency needs care.** On the free tier, RAG's wall-clock time was mostly waiting after rate-limit errors, because it makes 12× more calls.
    - A cache-replay audit ([scripts/latency_audit.py](scripts/latency_audit.py)) separated the waiting from model time. Long context's model time was about 6× faster (8 s against 48 s summed per contract), not the 25× the wall clock suggests.
    - On 2026-12-19 the API was overloaded, so the long-contract latency comparison is inconclusive.
- **Long-context judge sample** (20 answers): faithfulness 1.000 and correctness 0.964. The judge found no faithfulness problem in either mode.

---

## 15. Limitations

1. **Small end-to-end sample.** 13 test contracts, set by the free API quota of 500 requests per day. Small differences, such as F1 0.792 against 0.835, are not statistically established.
2. **Served model differs from the requested one.** The results describe `gemini-3.5-flash-lite`.
3. **Cost is an estimate.** Token counts are measured, but prices are assumed list prices. Latency includes free-tier throttling.
4. **Judge bias.** Same model family as the generator; the independent check covers only 9 clauses.
5. **No ground truth for redlines.** They are checked by the verifier and one demo review, but no lawyer graded the drafts.
6. **Generic playbook.** The 18 rules are a default written for this project, not a firm's policy.
7. **The presence check was designed on 5 contracts.** It removed 3 true clauses on fresh ones.
8. **Single runs.** Run-to-run variation of the model was not measured.

---

## 16. Repository map and commands

```
config/            retrieval.toml, generation.toml, agent.toml, playbook.toml, clause_types.json (41 types)
src/contract_review/
  ingestion/       CUAD loader, .txt/.pdf loaders (pypdf), ingestion pipeline
  chunking/        clause-aware chunker, token counting
  storage/         PostgreSQL + pgvector schema and queries
  retrieval/       bm25.py, embedder.py, dense.py, fusion.py (RRF), hybrid.py, reranker.py, service.py
  generation/      llm.py (clients, retries, cache), prompts, schemas, verification.py, generator.py (reflection)
  risk/            playbook.py (rules, score, bands)
  redlines/        drafter.py (amend / insert, verified passages)
  agent/           graph.py (LangGraph), extraction.py, presence.py, evaluate.py, cli.py
  evaluation/      retrieval metrics, bootstrap, CUAD labels, generator dataset, judge, scoring
  tracing.py       LangSmith integration
experiments/       configs, runs and report tables for retrieval, generation and the agent
docs/results/      the full results report (Markdown source and PDF)
tests/             189 tests (pytest)
```

| Task | Command |
|---|---|
| Start the database | `docker compose up -d` (container `contract-review-postgres`, port 5434) |
| Create tables and indexes | `uv run cra db init` |
| Ingest CUAD (chunk, store, embed, build HNSW and BM25) | `uv run cra ingest cuad` |
| Review one contract | `uv run cra agent review <document_id> --mode rag` (or `--mode long_context`) |
| Lawyer decisions | `uv run cra agent approve <thread> --approve-all` (or `--approve`, `--reject`, `--edit ID=TEXT`) |
| End-to-end evaluation | `uv run cra agent eval --contracts 5 --modes rag,long_context --split test --seed 20261218 --run E2E-v1`, then `cra agent score E2E-v1` and `cra agent judge E2E-v1 --mode rag` |
| Tests | `uv run pytest -q` |

API keys live only in a git-ignored `.env`; see [.env.example](.env.example).

---

## 17. Interview questions and short answers

**Why hybrid retrieval rather than vector search alone?**
Contracts repeat exact legal terms, so BM25 alone beat dense search (Recall@5 0.652 against 0.608). Dense search catches paraphrases BM25 misses. Fusing them and reranking gave the best result, 0.685.

**Why RRF instead of averaging the scores?**
BM25 scores and cosine similarities are on unrelated scales. RRF uses only ranks, so it needs no normalization or tuning; k = 60 is the standard value.

**Why rerank only 20 candidates?**
A cross-encoder runs the model once per (query, chunk) pair, so cost grows with the candidate count. On dev, 20 candidates instead of 30 changed no metric significantly and was faster.

**Why clause-aware chunking? Why 400 tokens?**
Clauses are the unit lawyers and CUAD's labels use. Fixed windows split or merge them. 400 tokens leaves room for the query inside the cross-encoder's 512-token limit. Only 36 of 1,243 test spans were cut across chunks.

**What does HNSW trade off, and what is `ef_search`?**
HNSW is an approximate nearest-neighbour graph: much faster than exact search, but it can miss neighbours. `ef_search` is the candidate list size at query time; higher means more accurate but slower. At 100, it found 0.962 of the exact top 10 over the whole corpus.

**How does the quotation verifier work, and what can't it catch?**
It checks in code that each quote exists in the excerpt it cites. Exact, whitespace and typography matching are allowed; anything else is classified as wrong_chunk, elided, altered or fabricated. It cannot judge meaning: a real quote that *excludes* a clause still passes. That is why there is a presence check and an LLM judge.

**Why self-reflection instead of just deleting bad quotes?**
Deleting a slightly-off quote turned correct answers into abstentions: wrong abstentions rose from 0.107 to 0.174 on dev. Showing the model the verifier's findings let it repair the quote. All quotes then verified, and span hit rose to 0.876.

**How did you avoid data leakage?**
Splits are by contract. All tuning used dev only. Test was scored once per stage. The 5 "fresh" contracts were never looked at while designing the later fixes.

**RAG or long context: which would you ship?**
It depends on contract length and cost.
- **Short and medium contracts:** long context was both more accurate and cheaper.
- **The longest contracts (67–77k tokens):** long context was still more accurate but cost 1.3× more.
- **Beyond the context window:** only RAG works.

A practical design routes by contract length, and improves RAG's retrieval for long contracts.

**Why did long context get more expensive on long contracts?**
Input cost scales with contract length, and the revision call resent the whole contract. Sending only the excerpts around failed quotes would remove most of that cost.

**How does the human-in-the-loop step work technically?**
`interrupt()` stops the graph, and the Postgres checkpointer saves the state under a thread id. A later process calls the graph with `Command(resume=decisions)` on the same thread, and execution continues from `human_review`.

**How do 41 parallel branches write to one state safely?**
Each branch returns a partial update. A reducer declared with `Annotated` (`merge_by_category`) merges the updates by clause type instead of overwriting the list.

**Where did you use LangSmith?**
For tracing: one trace per review with a run per node, and every Gemini call as an `llm` run with prompt, reply, tokens and time. Model calls bypass LangChain, so they are wrapped with `@traceable`. Scoring was done with my own scripts against CUAD, not with LangSmith's evaluation features.

**How do you know the LLM judge is trustworthy?**
Not fully, and the report says so. The mitigations:
- the reference is hidden from the grounding call;
- temperature 0, a fixed rubric and structured output;
- a larger model re-checked a sample.

The main metrics (F1, recall, span hit) come from lawyer labels, not from the judge.

**How did you measure latency honestly on a rate-limited API?**
Every cached reply records its retries, retry wait and call time. Replaying a run from the cache, with an invalid key so nothing reaches the API, splits each contract's latency into waiting and model time. That showed the "25× faster" wall-clock figure was mostly rate-limit waiting.

**What would you improve next?**
- Better retrieval for long contracts: more chunks, or retrieval by section.
- A cheaper long-context revision.
- Tuning the presence-check prompt to CUAD's labelling conventions.
- A larger evaluation on a paid tier, with an independent judge model.
- Lawyer grading of redlines.
