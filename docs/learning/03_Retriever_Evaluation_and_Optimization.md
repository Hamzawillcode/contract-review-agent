# 03 — Retriever Evaluation and Optimization

<div class="title-page" markdown="1">

<p class="subtitle">Learning and Revision Notes · Phase 1.2 · Contract Review Agent</p>

| | |
|---|---|
| Phase | 1.2, Stage 1 (component evaluation) |
| Date | 2026-12-17 |
| Code | `src/contract_review/evaluation/` (new), command group `cra eval` |
| Ground truth | CUAD v1 expert answer spans (510 contracts, 41 clause categories) |
| Split | By contract: train 306 / dev 102 / test 102 (test = CUAD's official test contracts) |
| Systems compared | A BM25 · B Dense (BGE + pgvector) · C Hybrid (RRF) · D Hybrid + cross-encoder |
| Primary metric | Recall@5, contract setting, decided on dev, reported once on test |
| Results | Every number in the tables and charts is produced by `scripts/eval_report.py` from saved runs |

</div>

<div class="toc-page" markdown="1">

[TOC]

</div>

## 0. Scope of this phase

**What Phase 1.2 did.** It measured how well the Phase 1.1 retriever finds the clauses that CUAD's lawyers marked, and then tried to improve it. It added three things:

1. **An evaluation dataset** built from CUAD's own questions and expert answer spans. Every answer span is mapped onto the chunks stored in PostgreSQL, using character offsets only.
2. **An evaluation harness** (`cra eval ...`). It runs the production retriever on every query and scores the ranked lists against the ground truth. It records latency and saves every per-query result.
3. **A tuning study.** Each experiment changed one factor at a time and was judged on a development split only. The chosen configuration was then run once on a held-out test split.

**What it did not do.** It built no generator, no LLM calls and no RAG pipeline. Those belong to later phases. It did not re-chunk the corpus; Section 5.9 explains why.

**Decisions made without your input.** The brief asked for documented decisions rather than questions. Please confirm or change these (they are also in `PHASE_STATUS.md`):

| Decision | What was done | Why |
|---|---|---|
| Test split | CUAD's official 102 test contracts, downloaded from the CUAD GitHub repository and verified | Comparable with published CUAD work; nobody can say we picked an easy test set |
| Dev split | 102 contracts drawn from the official training contracts with seed 20261217; the other 306 are reserved | Same size as test, so dev and test numbers have similar uncertainty |
| Relevance rule | A chunk is relevant if it overlaps at least one character of an expert span | Uses CUAD's offsets only; adds no judgement of ours (Section 2.5) |
| Primary metric | Recall@5 in the contract setting; MRR@10 and nDCG@5 as guard metrics | The generator will read about 5 chunks per clause type (Section 3.9) |
| Query text | `<category>. <description>` (CUAD's question without its template words) | Measured improvement on dev (Section 5.2). It is a rule-based rewrite of CUAD's question, not a human-written query |
| Cross-encoder | Kept `ms-marco-MiniLM-L-6-v2`, re-scoring 20 candidates instead of 30 | No experiment gave a strong reason to change the model; 20 candidates cost less with no significant loss (Section 5.8) |

**How to read this document.** Sections 1–8 follow the order of the Phase 1.2 brief. Sections 9–12 cover tools and commands, common mistakes, revision notes and the reproducibility record. Every result table is pasted in by the build script from files the report script generated; none was typed by hand. Numbers quoted in the prose come from the same files (`experiments/retrieval/report/report.json`).

## 1. Understanding CUAD

### 1.1 What CUAD is

The **Contract Understanding Atticus Dataset (CUAD) v1** is a public dataset of **510 commercial contracts** with **more than 13,000 expert labels**. It is curated by The Atticus Project and described in Hendrycks et al., *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review* (NeurIPS 2021, arXiv 2103.06268). It is licensed CC BY 4.0.

- **Where the contracts come from.** All 510 come from SEC EDGAR. US public companies must file certain material contracts there, so they are real, publicly available agreements: licences, distribution, supply, services, joint-venture and similar contracts.
- **What was labelled.** For each contract, annotators marked the text that belongs to each of **41 clause categories** that lawyers check during due diligence. Examples are *Governing Law*, *Non-Compete*, *Cap On Liability* and *Change Of Control*.
- **Who labelled it.** According to the CUAD README, trained law students labelled each contract. They then ran keyword searches to catch missed clauses, and experienced attorneys reviewed the labels category by category. A final pass reviewed clauses that a commercial AI tool flagged but humans had not labelled. This is why we call the labels *expert annotations*.

**Why CUAD fits this project.** It is the dataset named in the project scope. Its 41 categories are exactly the clause types the agent must extract. Its answers are **character spans in the contract text**, so they can be matched to our chunks exactly, with no fuzzy text matching.

### 1.2 How a contract appears in the dataset

CUAD ships several formats (PDFs, TXT files, a CSV and Excel reports). We use the **SQuAD 2.0-style JSON** (`CUAD_v1.json`), because it is the only one that gives character offsets. Its structure, measured on our copy:

```mermaid
flowchart LR
    F["CUAD_v1.json<br/>version: aok_v1.0"] --> D["data: 510 entries<br/>(one per contract)"]
    D --> T["title<br/>contract file name"]
    D --> P["paragraphs: exactly 1"]
    P --> C["context<br/>the full contract text, one string"]
    P --> Q["qas: exactly 41<br/>(one per category)"]
    Q --> QI["id = title + '__' + category"]
    Q --> QQ["question (template + description)"]
    Q --> QM["is_impossible: true if no answer"]
    Q --> QA["answers: 0 to 55 spans"]
    QA --> AT["text"]
    QA --> AS["answer_start<br/>(character offset into context)"]
```

Every contract is **one** paragraph: the whole contract is one `context` string. Its length ranges from 645 to 338,211 characters (median 33,143). The 41 questions all point into that one string.

A real record (dev contract `ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT`, 26,346 characters; long answer text shortened with "…"):

```json
{
  "id": "ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT__Governing Law",
  "question": "Highlight the parts (if any) of this contract related to \"Governing Law\" that should be reviewed by a lawyer. Details: Which state/country's law governs the interpretation of the contract?",
  "is_impossible": false,
  "answers": [
    {"text": "This Agreement and any claim, controversy or dispute arising out of or related to this Agreement, any of the transaction…",
     "answer_start": 21980}
  ]
}
```

The same contract has no non-compete clause, and CUAD records that as an empty answer list:

```json
{
  "id": "ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT__Non-Compete",
  "question": "Highlight the parts (if any) of this contract related to \"Non-Compete\" that should be reviewed by a lawyer. Details: Is there a restriction on the ability of a party to compete with the counterparty or operate in a certain geography or business or technology sector? ",
  "is_impossible": true,
  "answers": []
}
```

### 1.3 Clause categories and questions

The 41 categories cover dates and parties, term and renewal, restrictions on competition, IP and licensing, liability, and assignment and control. The CUAD README says that **33 categories are Yes/No** ("is there such a clause?"). The other **8** ask for an entity, a date or a place: *Document Name*, *Parties*, *Agreement Date*, *Effective Date*, *Expiration Date*, *Renewal Term*, *Notice Period To Terminate Renewal* and *Governing Law*. For retrieval the distinction does not matter: in both cases the answer is a span of text we must find.

Every question in the file follows **one template**, which our parser checks (`cuad_labels.parse_question`):

```text
Highlight the parts (if any) of this contract related to "<Category>" that should be reviewed by a lawyer. Details: <description>
```

So CUAD gives us **real, expert-written questions**, but they are templated. The only part that differs between categories is the category name and the description. That fact becomes important in Section 5.2.

Categories are not independent. The README groups related ones: *Agreement Date*, *Effective Date* and *Expiration Date* often point at the same sentence, and a *License Grant* may also be a *Non-Transferable License*. One chunk can therefore be correct for several categories. This explains some of the "confusions" in Section 7.

### 1.4 Expert annotations and character offsets

An **annotation** is one answer span: the `text` an expert highlighted and `answer_start`, the position of its first character in `context`. Positions count characters from 0, so the span covers the half-open range

$$[\,\text{start},\ \text{end}\,) \quad\text{with}\quad \text{end} = \text{start} + \text{len(text)}$$

"Half-open" means `start` is included and `end` is not, exactly like Python slicing. Every annotation must therefore satisfy one equation, which the parser checks for every span:

```python
context[answer_start : answer_start + len(text)] == text
```

For the Governing Law span above: `answer_start = 21980`, the text has 739 characters, so the span is [21980, 22719). The characters just before it are `"7.2 Governing Law. "`: the expert highlighted the sentence, not the heading.

**What we measured on all 510 contracts** (`cuad_labels.parse_entries`, also covered by tests):

| Fact | Value |
|---|---:|
| Contracts × categories (question records) | 20,910 |
| Records with at least one answer (the clause is present) | 6,702 |
| Records with no answer (`is_impossible = true`) | 14,208 |
| Answer spans | 13,823 |
| Spans whose offset reproduces the text exactly | 13,823 (100%) |
| Most spans for one question | 55 |
| Questions with overlapping spans | 264 |

Three details a naive parser gets wrong:

1. **Multiple spans.** A *Parties* answer often has 5–10 spans (each name and each defined term). Our worked contract has 6 *Parties* spans, all in the preamble.
2. **Overlapping spans.** In the same contract, span [640, 673) contains span [663, 673). We keep both but never count a character twice (`merge_spans`).
3. **Unordered spans.** CUAD does not always list spans in document order. We sort them before use.

### 1.5 The relationship: contract, question, answer, annotation

```mermaid
flowchart LR
    K["Contract<br/>(title, context string)"] -->|"41 per contract"| Q["Question<br/>(one per category)"]
    Q -->|"0 = clause absent"| N["is_impossible = true"]
    Q -->|"1 or more"| A["Answer spans<br/>(text, answer_start)"]
    A -->|"offsets into"| K
    A -->|"Phase 1.2: overlap with"| CH["Stored chunks<br/>(char_start, char_end)"]
    CH -->|"split from"| K
```

- A **contract** is a `context` string with a `title`.
- A **question** is a (contract, category) pair with expert-written wording.
- An **answer** is zero or more spans, each located by character offsets in that same contract.
- An **annotation** is the expert's decision that a span answers the question. It is our ground truth.

The key property, which Phase 1.1 built in deliberately, is that our chunks live in **the same coordinate system**: every stored chunk records `char_start` and `char_end` into the same CUAD `context` string. Section 2.5 uses that property.

### 1.6 CUAD's official train/test split

The CUAD authors published a split in the `data.zip` file of their GitHub repository (`train_separate_questions.json`, 408 contracts; `test.json`, 102 contracts). We downloaded it (`data/raw/cuad_official_split/`, with `provenance.json` recording the URL, repository commit and hashes) and verified it:

- The two files cover **disjoint** contracts, and together they cover all 510.
- The `CUADv1.json` inside that zip is **byte-identical** to our Zenodo copy.
- Spans in the split files match ours except for the order of answers in 382 questions (point 3 above).

We use the official **test** contracts as our test split. Section 2.2 explains how dev was drawn from the official training contracts.

## 2. Constructing the evaluation dataset

### 2.1 The flow

```mermaid
flowchart TB
    subgraph SRC["Inputs (read-only)"]
        J["CUAD_v1.json<br/>510 contracts, 20,910 questions"]
        OS["Official split<br/>test.json (102 titles)"]
        DB[("PostgreSQL chunks<br/>34,264 rows: chunk_id,<br/>document_id, char_start, char_end")]
    end
    J --> PARSE["cuad_labels.parse_entries<br/>check template, offsets, flags"]
    OS --> SPLIT["splits.make_split<br/>(seed 20261217)"]
    J --> SPLIT
    SPLIT --> MAN["config/eval/cuad_split_v1.json<br/>train 306 / dev 102 / test 102"]
    DB --> VERIFY["dataset.verify_chunk_offsets<br/>chunk text == context[start:end]"]
    PARSE --> BUILD["dataset.build_dataset"]
    MAN --> BUILD
    VERIFY --> BUILD
    BUILD --> QF["queries.jsonl<br/>query_id, split, category,<br/>document_ids, question, description"]
    BUILD --> GF["ground_truth.jsonl<br/>relevant_chunk_ids, spans,<br/>n_candidates, ..."]
    BUILD --> CARD["dataset_card.json<br/>statistics, hashes, rule"]
    QF --> RUN["runner: retrieval only"]
    RUN --> RES["retrieval.jsonl.gz<br/>ranked chunk ids + scores"]
    RES --> SCORE["scoring: the ONLY place<br/>results meet ground truth"]
    GF --> SCORE
    SCORE --> OUT["metrics_per_query.csv<br/>summary.json, per_category.csv"]
```

Command: `uv run cra eval split` (once) and `uv run cra eval dataset`. The dataset build reads every chunk from PostgreSQL and checks that its stored text equals `context[char_start:char_end]`. All 34,264 matched. If someone re-chunked the corpus later, the build would fail instead of producing wrong labels.

### 2.2 The evaluation split: by contract, not by question

**Why split at all?** Section 5 tries many configurations and keeps the best ones. If we chose the configuration on the same queries we report, the result would be optimistic: we would partly be measuring our own choice. The standard remedy is a **development (dev) split** for all tuning and a **test split** that is touched **once**, at the end.

**Why by contract?** The 41 questions of one contract share drafting style, defined terms and chunk boundaries. If *Governing Law* of contract X sat in dev and *Non-Compete* of X sat in test, we would tune on X's style and test on it again. So every contract, with all its questions, belongs to exactly one split.

The algorithm (`splits.make_split`, deterministic):

1. `test` = the 102 titles in CUAD's official `test.json`.
2. Sort the other 408 titles alphabetically, shuffle them with `random.Random(20261217)` and take the first 102 as `dev`.
3. The remaining 306 are `train`. Phase 1.2 does not use them; they are reserved for later phases that may need training or few-shot examples.

The manifest `config/eval/cuad_split_v1.json` stores the three title lists, the seed and a SHA-256 of the assignment (`d0b5945000…`). `load_manifest` recomputes the hash, so a hand edit is detected, and it rejects a contract assigned to two splits. A test re-runs the algorithm and checks it reproduces the committed manifest exactly.

### 2.3 Two retrieval settings

The same labels support two different questions, and we report both, clearly labelled.

**Contract setting (primary).** *"In this one contract, where is its Governing Law clause?"* One query per **present** (contract, category) pair. The search is filtered to that contract's chunks (`document_ids = [contract]`). This is what the Contract Review Agent does: a lawyer uploads one contract, and the agent looks for each of the 41 clause types in it. Queries for absent clauses are not included, because recall is undefined when nothing is relevant. Detecting absent clauses is a generator and self-reflection problem for Stage 2.

**Corpus setting (secondary).** *"Across a portfolio of 102 contracts, find Governing Law clauses."* One query per category (41 per split), searching all chunks of that split's 102 contracts at once. Every chunk overlapping any Governing Law span in any of them is relevant (90 chunks in 83 test contracts for Governing Law). This setting uses the HNSW index and the global BM25 statistics in earnest, so it tests the retrievers under harder conditions. It is reported, but it was **not used for tuning**.

### 2.4 Where the evaluation questions come from

Every query is derived from CUAD's own question for that (contract, category). We never wrote questions by hand, and we never used an LLM to generate them. Three **formulations** of the same question exist (`dataset.FORMULATIONS`):

| Formulation | Text for our Governing Law example | Origin |
|---|---|---|
| `cuad_question` | `Highlight the parts (if any) of this contract related to "Governing Law" that should be reviewed by a lawyer. Details: Which state/country's law governs the interpretation of the contract?` | CUAD's question, verbatim |
| `category_description` | `Governing Law. Which state/country's law governs the interpretation of the contract?` | Rule-based rewrite of CUAD's question: template words removed |
| `category_name` | `Governing Law` | Rule-based rewrite: category name only |

The rewrites are **labelled as rewrites** in the dataset card and in every run record. They are deterministic string operations on CUAD's text. They are not human-authored queries, and the ground truth does not depend on which formulation is used.

### 2.5 How chunks are matched to expert answer spans

Phase 1.1 stores, for every chunk, the character range `[char_start, char_end)` it covers in the CUAD `context`. An answer span is also a character range in the same string. Deciding whether a chunk "contains the answer" is therefore a comparison of two intervals:

$$\text{overlap}(a, b) = \max\big(0,\ \min(a_\text{end}, b_\text{end}) - \max(a_\text{start}, b_\text{start})\big)$$

```python
def overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Characters shared by [a_start, a_end) and [b_start, b_end). Touching ranges share 0."""
    return max(0, min(a_end, b_end) - max(a_start, b_start))
```

**The relevance rule (`relevance-v1`, binary).** A chunk is **relevant** to a (contract, category) query if it overlaps **at least one character** of at least one expert span of that query. Every other chunk is not relevant.

Worked example with our Governing Law query. The contract has 36 chunks. Chunk `c0027` (heading path `7. Notices > 7.2 Governing Law`) covers [21961, 22719). The span is [21980, 22719).

$$\text{overlap} = \min(22719, 22719) - \max(21961, 21980) = 22719 - 21980 = 739 > 0$$

So `c0027` is relevant. It also **contains** the whole span, since 21961 ≤ 21980 and 22719 ≤ 22719. The other 35 chunks overlap by 0, so the query has exactly one relevant chunk out of 36 candidates.

```mermaid
flowchart LR
    subgraph doc["Contract text (character positions)"]
        direction LR
        c26["c0026<br/>[.., 21961)"] --- c27["c0027<br/>[21961, 22719)<br/>7.2 Governing Law"] --- c28["c0028<br/>[22719, ..)"]
    end
    S["Expert span<br/>[21980, 22719)"] -.->|"overlap 739 chars: relevant"| c27
    S -.->|"overlap 0: not relevant"| c26
    S -.->|"overlap 0 (touching is not overlapping)"| c28
```

**Why "at least one character" and not "contains the whole span".** Measured on all 13,823 spans: **98.5%** lie wholly inside one chunk, so the two rules almost always agree. For the **1.4%** (199 spans) that Phase 1.1's chunker cut across two chunks, containment would make *no* chunk relevant, even though a reader of either chunk sees part of the clause. Requiring more than one character would change almost nothing: only 6 of 549 partial overlaps are shorter than 10 characters. Chunks are trimmed of whitespace, so a one-character overlap always includes a real character of the answer.

**Why binary.** CUAD marks spans; it does not grade them. Any grade we invented, such as "contains the whole span = 2, partial = 1", would be our judgement, not the experts'.

### 2.6 Edge cases, handled explicitly

| Case | How often | What we do |
|---|---:|---|
| Several spans for one question | common (up to 55) | All chunks overlapping any span are relevant |
| Overlapping spans | 264 questions | Kept; `merge_spans` avoids double counting |
| A span cut across 2+ chunks | 199 spans (1.4%) | Every overlapping chunk is relevant; flagged as `split_across_chunks` |
| A span in text the chunker dropped | 2 spans (both document-title lines Phase 1.1 drops as noise) | Recorded as `unmatched_spans`; never silently dropped |
| A query left with no relevant chunk | 2 queries (1 train, 1 test) | Marked not evaluable, excluded from metrics, counted in every run record |
| Clause absent (`is_impossible`) | 14,208 pairs | Not a query in the contract setting (recall undefined) |
| Mismatched offset, wrong template, duplicate category | 0 found | The parser raises `AnnotationError`; the build stops |

### 2.7 Why ground truth must be isolated from the retriever

The danger is subtle. If the retriever could see an answer, even indirectly, its score would mean nothing. Examples: a query string containing the answer text, a filter built from the chunk ids that are known to be relevant, or a cache keyed by the relevant chunk. The defences are structural, so a mistake cannot slip in quietly:

1. **Two files.** `queries.jsonl` holds only what a real user could know: the contract to search and CUAD's question. `ground_truth.jsonl` holds the relevant chunk ids and spans. `load_queries()` opens only the first file.
2. **Types.** The runner accepts only `EvalQuery` objects, which have no answer fields, and raises `TypeError` for anything else. A test checks that the runner's source code never mentions ground-truth names.
3. **Order of operations.** `run_experiment` loads the ground truth only **after** all retrieval has finished. `scoring.py` is the only module that sees both.
4. **Leak check.** `assert_no_answer_text_in_queries` verifies that no query contains any expert answer text of 20 or more characters.
5. **The contract filter is legitimate.** `document_ids` restricts the search to the contract under review, which the real agent also knows. It reveals nothing about *where* in the contract the clause is.

### 2.8 How the documents were indexed

The evaluation reuses the Phase 1.1 indexes **unchanged**. All 510 contracts were already chunked (34,264 chunks; chunker fingerprint `ff2e4ee0e7f9`), embedded with BGE into pgvector, and indexed by BM25. Every run records the corpus fingerprint (`34264:63798ca4…`, a hash of all chunk ids and offsets). The run refuses to start if the database no longer matches the dataset.

**Leakage when the whole corpus is indexed.** The BM25 index and the HNSW graph contain all 510 contracts, including test contracts. Is that leakage? No, for three reasons:

- **No labels enter any index.** BM25 statistics (document frequencies, average length) and embeddings are computed from contract *text* only. A real deployment also indexes the contracts it will be asked about.
- **The embedding model and the cross-encoder were never trained on our data.** They are frozen public models.
- **Tuning used dev labels only.** The test labels were read once, after every decision had been made (Section 6).

The one real effect is that BM25's IDF statistics include the test contracts' words. That is unsupervised and is also what production would do, but it is worth stating in an interview.

### 2.9 What the dataset contains

{{include experiments/retrieval/report/tables/dataset.md}}

Most contract-setting queries have **exactly one** relevant chunk. That makes Recall@K and Hit@K nearly the same number for most queries, and it explains why Recall@5 can be high while Precision@5 must be low: with one relevant chunk, at most 1 of 5 returned chunks can be relevant.

## 3. Understanding evaluation metrics

### 3.0 Setting the scene

For each query a system returns a **ranked list** of chunk ids, best first. The ground truth gives the **set of relevant chunks** \(R\). A metric turns (ranked list, \(R\)) into a number between 0 and 1. A system's score is the **mean over all queries**. Unlike a classifier, a retriever has no fixed decision threshold, so ranking metrics are evaluated at a **cutoff K**: "what if the next component reads the top K chunks?"

**One running example**, used for every metric (also in `tests/test_eval_metrics.py`). A contract has two relevant chunks for *Cap On Liability*, \(R = \{a, b\}\). The system returns `[x, a, y, b, z]`, where `x`, `y` and `z` are irrelevant.

| Rank | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Chunk | x | **a** | y | **b** | z |
| Relevant? | 0 | 1 | 0 | 1 | 0 |

### 3.1 Recall@K

**Intuition.** "Of all the evidence that exists, how much is in the top K?" A lawyer reviewing a cap-on-liability clause needs every chunk containing it, not just one.

**Formula.**

$$\text{Recall@}K = \frac{|\,\text{top}_K \cap R\,|}{|R|}$$

- \(\text{top}_K\) is the first K chunks of the ranked list.
- \(R\) is the set of relevant chunks for this query (never empty: queries with no relevant chunk are excluded).
- \(|\cdot|\) means "number of elements".

**Worked example.** Recall@1 = 0/2 = **0**. Recall@3 = |{a}|/2 = **0.5**. Recall@5 = |{a, b}|/2 = **1.0**.

**High vs low.** A Recall@5 of 0.70 means that on average 70% of each query's relevant chunks are in the top 5. A value of 1.0 means everything relevant is in the top 5. Recall rises with K, and Recall@N (the whole contract) is 1.0 for any system, so **a recall number without its K means nothing**.

**Limitations.** It ignores order *within* the top K: `[a, b, x, y, z]` and `[x, y, z, a, b]` both have Recall@5 = 1. It depends on how the chunker cut the text: if one clause is split into two chunks, finding one of them gives only 0.5. It says nothing about irrelevant chunks in the top K.

**In our agent.** The generator (Stage 2) will read about 5 chunks per clause type. A clause missing from those 5 cannot be extracted, risk-scored or verified, however good the generator is. So **Recall@5 is the primary metric**: it is the ceiling on what the later stages can achieve. We also report K = 1, 3 and 10, to show what a smaller or larger context budget would buy.

**Relatives we also report.**
- **Hit@K** (also called Success@K) is 1 if *any* relevant chunk is in the top K, otherwise 0. Example: Hit@1 = 0 and Hit@3 = 1. It answers "did the generator get at least some evidence?"
- **Precision@K** is \(|\text{top}_K \cap R| / K\). Example: Precision@5 = 2/5 = 0.4. It is used in the corpus setting, where queries have dozens of relevant chunks. In the contract setting it is not informative: with one relevant chunk, Precision@5 can never exceed 0.2.
- **SpanRecall@5** is the fraction of expert *spans* touched by the top 5. It does not change when a span is split into two chunks, so it is the fairer number when chunkers are compared.

### 3.2 MRR (Mean Reciprocal Rank)

**Intuition.** "How far down does the reader have to go to find the first piece of correct evidence?" Finding it at rank 1 is much better than at rank 2, which is somewhat better than at rank 3, and so on.

**Formula.** For one query, the **reciprocal rank** is

$$\text{RR} = \frac{1}{\text{rank of the first relevant chunk}}, \qquad \text{RR} = 0 \ \text{if none is retrieved (within the cutoff)}$$

and **MRR** is the mean of RR over the \(|Q|\) queries:

$$\text{MRR} = \frac{1}{|Q|}\sum_{q \in Q} \text{RR}_q$$

We use **MRR@10**: a first relevant chunk beyond rank 10 counts as 0. Without a cutoff, a system that returns 50 chunks could earn credit for rank 40 while a system that returns 20 could not, so the comparison would be unfair.

**Worked example.** The first relevant chunk, `a`, is at rank 2, so RR = **1/2 = 0.5**. Suppose three queries have their first relevant chunk at ranks 1, 2 and "not found": MRR = (1 + 0.5 + 0) / 3 = **0.5**.

**High vs low.** An MRR of 0.6 means the first correct chunk is, roughly, often at rank 1 and sometimes at ranks 2–3. An MRR of 0.25 means it is typically around rank 4 or lower. The scale is very non-linear: moving from rank 1 to 2 costs 0.5, while moving from rank 9 to 10 costs 0.011.

**Limitations.** Only the *first* relevant chunk counts. If a clause spans three chunks, MRR does not care whether the other two are found. It is also harsh on rank 2, which barely matters when the generator reads 5 chunks anyway.

**In our agent.** MRR matters wherever only the top chunk is used, for example a quick "show me the governing-law clause" view, or a quotation verifier that checks the first citation. We use it as a **guard metric**: a change that raises Recall@5 by pushing the best chunk from rank 1 to rank 4 is not an improvement.

### 3.3 nDCG@K (normalized Discounted Cumulative Gain)

**Intuition.** Reward every relevant chunk in the top K, but give less credit the lower it sits. Then divide by the best possible score, so 1.0 means "perfect order".

**Formulas** (binary relevance: \(\text{rel}_i = 1\) if the chunk at rank \(i\) is relevant, else 0):

$$\text{DCG@}K = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i+1)}$$

$$\text{IDCG@}K = \sum_{i=1}^{\min(K,\,|R|)} \frac{1}{\log_2(i+1)}, \qquad \text{nDCG@}K = \frac{\text{DCG@}K}{\text{IDCG@}K}$$

- \(i\) is the rank (1 = top). The **discount** \(1/\log_2(i+1)\) is 1 at rank 1, 0.631 at rank 2, 0.5 at rank 3 and 0.431 at rank 4.
- **IDCG** is the DCG of the *ideal* list, with all relevant chunks first. Dividing by it makes queries with 1 and with 10 relevant chunks comparable.

**Worked example.** Relevant chunks sit at ranks 2 and 4:

$$\text{DCG@}5 = \frac{1}{\log_2 3} + \frac{1}{\log_2 5} = 0.6309 + 0.4307 = 1.0616$$

$$\text{IDCG@}5 = \frac{1}{\log_2 2} + \frac{1}{\log_2 3} = 1 + 0.6309 = 1.6309, \qquad \text{nDCG@}5 = \frac{1.0616}{1.6309} = 0.651$$

**Why binary relevance.** nDCG was designed for *graded* relevance (for example 0 = bad, 1 = fair, 2 = perfect). CUAD gives only "this span is part of the answer". Inventing grades, such as "a chunk containing the whole span is worth 2", would put our judgement into the ground truth. With binary gains, nDCG still differs from Recall@K in one useful way: it **rewards order**.

**High vs low.** nDCG@5 = 1 means all relevant chunks (up to 5) occupy the top ranks. A list with the same Recall@5 but relevant chunks at ranks 4 and 5 scores much lower.

**Limitations.** The log discount is a convention, not a measured model of how lawyers or LLMs read. With mostly one relevant chunk per query, nDCG@5 behaves much like a softened MRR. It is harder to explain to a non-specialist than recall.

**In our agent.** LLMs pay more attention to the start of their context. nDCG@5 checks that evidence is not only present but **near the top**. It is the second guard metric.

### 3.4 The random baseline: what a score of "nothing learned" looks like

A metric value is meaningless without a reference point. If a contract has 36 chunks and one is relevant, a system that returns chunks in random order has Recall@5 = 5/36 ≈ 0.14 on average. We compute this **expected random score analytically** for every query, from its \(n\) searchable chunks and \(r\) relevant ones (`scoring.random_expectation`, checked against a simulation in the tests):

$$E[\text{Recall@}K] = \frac{\min(K,n)}{n}, \qquad E[\text{Hit@}K] = 1 - \frac{\binom{n-r}{K}}{\binom{n}{K}}, \qquad E[\text{RR}] = \sum_{i=1}^{\min(10,\,n-r+1)} \frac{1}{i}\cdot\frac{\binom{n-i}{r-1}}{\binom{n}{r}}$$

Every table shows this "Random ranking (expected)" row. A system near that row has learned nothing for that category.

### 3.5 How sure are we? Confidence intervals and paired tests

The dev split has 1,372 queries, but they come from only 102 contracts, and queries of the same contract are **correlated**: same drafter, same chunking, same defined terms. Treating 1,372 queries as independent would make the intervals far too narrow.

**Contract-cluster bootstrap** (`metrics.cluster_bootstrap`):

1. Draw 102 contracts **with replacement** from the 102 (some twice, some not at all).
2. Recompute the mean metric over all queries of the drawn contracts.
3. Repeat 2,000 times (seed 0) and take the 2.5th and 97.5th percentiles as the **95% interval**.

**Paired comparison** (`scoring.paired_difference`). Two configurations run on the **same queries**, so we bootstrap the per-query **difference** (B − A). Easy and hard contracts then cancel out, and a small but consistent improvement can be detected. A difference is called **significant** when its 95% interval excludes 0. Tables mark it with `*`.

Every table cell `0.706 [0.673, 0.739]` reads: mean 0.706, 95% contract-bootstrap interval 0.673 to 0.739.

### 3.6 Latency metrics

| Measure | Definition |
|---|---|
| Stage latency | Wall-clock time of each stage per query: BM25, dense (embedding the query + SQL), RRF, cross-encoder |
| System latency | A = BM25; B = dense; C = BM25 + dense + RRF; D = C + cross-encoder |
| Median, p95 | The typical query and the slow tail (95% of queries are faster) |
| Warm | After 10 unrecorded warm-up queries: models loaded, GPU kernels compiled, database caches filled |
| Cold | Model load time + the first query (recorded separately) |
| Candidates | Mean chunks returned by BM25 and dense, fused by RRF, found by both, re-scored by the cross-encoder; truncated (query, chunk) pairs |

All timings are from one machine (Apple M4, 10 CPU cores, Metal GPU via PyTorch MPS, PostgreSQL in Docker on the same machine). They are comparable **within a run**. Between runs the same stage varied: dense median 18–30 ms across otherwise identical runs, because of thermal state and background load. So we compare latencies between runs only when the difference is large or comes with an explained mechanism (for example "40% fewer pairs re-scored").

### 3.7 The decision rules, fixed before tuning

The primary and guard metrics were written into the docstring of `scoring.py` before the first result was seen. The latency rule was set before the cross-encoder pool sweep (E40) ran:

- **Primary metric:** Recall@5, contract setting, dev split.
- **Guard metrics:** MRR@10 and nDCG@5.
- **Quality rule:** keep a change only if Recall@5 improves **significantly** (paired 95% interval above 0) **and** neither guard metric drops significantly.
- **Latency rule:** a change whose only purpose is to cut cost is kept if **none** of Recall@5, MRR@10 and nDCG@5 drops significantly.

`scripts/eval_report.py` (`check_decisions`) re-checks every recorded decision against these rules and refuses to build the report if one contradicts them.

Why demand significance? Each dev comparison has noise. Over 20+ comparisons, some configuration will look better by chance. Keeping only significant changes, and keeping the Phase 1.1 default whenever the evidence is unclear, protects us from fitting the dev split's noise.

## 4. Baseline experiments

### 4.1 The four retrieval configurations

The baseline is the **Phase 1.1 retriever exactly as built**, with the settings in `config/retrieval.toml` at the start of this phase. It is measured as four configurations, so that each component's contribution can be seen:

| | Configuration | What it does | Question it answers |
|---|---|---|---|
| A | **BM25** | Keyword ranking (bm25s, Lucene variant, k1 = 1.2, b = 0.75, Snowball stemming, English stopwords); top 50 | How far does exact wording get us? Legal drafting reuses fixed phrases ("governed by the laws of") |
| B | **Dense** | BGE base v1.5 query embedding (with BGE's query instruction) → pgvector cosine search; top 50 | Does semantic similarity find clauses phrased in unexpected words? |
| C | **Hybrid (RRF)** | A's and B's lists fused by Reciprocal Rank Fusion (k = 60, equal weights) | Do the two retrievers make *different* mistakes, so that combining them helps? |
| D | **Hybrid + cross-encoder** | C's first 30 candidates re-scored by `ms-marco-MiniLM-L-6-v2` | Is reading query and chunk *together* worth roughly 6× the latency? |

**Why each one is necessary.** Without A and B alone, we could not tell whether C's score comes from fusion or from one strong retriever. Without C, we could not tell whether D's score comes from the cross-encoder or from the candidates it was given. And without the **random baseline**, we could not tell whether any of them is good. The brief also warned against assuming the most complex system is best; the baseline shows why that warning matters.

### 4.2 How one evaluation run executes

```mermaid
sequenceDiagram
    participant U as cra eval run E00_baseline_dev.toml
    participant X as experiment.run_experiment
    participant S as RetrievalService (Phase 1.1)
    participant H as HybridRetriever
    participant B as BM25 index (memory)
    participant P as PostgreSQL + pgvector
    participant C as CrossEncoderReranker
    participant G as scoring (ground truth)
    U->>X: config (split, setting, formulation, systems, overrides)
    X->>X: check dataset card vs database fingerprint
    X->>S: load BM25 index, BGE, cross-encoder (timed)
    X->>S: 10 warm-up queries (not recorded)
    loop 1,372 dev queries (EvalQuery only, no answers)
        X->>H: search(query text, 100, [contract id])
        H->>B: top 50 by BM25 within contract
        H->>P: embed query, top 50 by cosine within contract
        H->>H: RRF fuse → ranked list (C), keep A and B lists
        X->>C: rerank(query, first 30 fused) → ranked list (D)
        X->>X: QueryResult: 4 ranked lists + stage timings + counts
    end
    X->>X: write retrieval.jsonl.gz (ids and scores only)
    X->>G: NOW load ground_truth.jsonl, score every list
    G->>X: metrics_per_query.csv, per_category.csv, summary.json
    X->>X: run.json (settings, versions, hashes, hardware, timings)
```

The core of the runner (`evaluation/runner.py::run_query`, abridged):

```python
def run_query(service, query: EvalQuery, systems, formulation) -> QueryResult:
    if not isinstance(query, EvalQuery):
        raise TypeError("the runner accepts EvalQuery objects only (no ground truth)")
    text = query.text(formulation)                 # CUAD question or its rewrite
    document_ids = list(query.document_ids)        # the contract under review
    ...
    everything = hybrid_settings.bm25_top_k + hybrid_settings.dense_top_k
    fused, trace = service.hybrid.search(text, everything, document_ids)   # production code
    bm25_hits, dense_hits = trace.bm25_hits, trace.dense_hits              # A and B: C's own inputs
    result.lists["hybrid"] = [(h.chunk_id, h.rrf_score) for h in fused]
    pool = fused[: service.settings.rerank.candidates]
    reranked = service.reranker.rerank(text, pool, top_k=len(pool))        # D re-orders C's head
    result.lists["rerank"] = [(h.chunk_id, h.rerank_score) for h in reranked]
```

Three design points:

1. **One search feeds all four systems.** A and B are the exact lists that C fused, and D re-scores C's first candidates. Differences between A, B, C and D are therefore caused by the components, not by different inputs. A unit test checks this with a fake service.
2. **It runs the production components.** There is no separate "evaluation retriever". An integration test runs 6 dev queries through the runner and through `RetrievalService.search` (what `cra search` uses) and checks that the ranked lists are identical for all four systems.
3. **It records more than ranks.** Each query stores per-stage timings, the number of candidates at each stage and the number of (query, chunk) pairs the cross-encoder had to truncate at 512 tokens.

A real traced query from the baseline run (`cra eval show <run> <query_id> --n 4`): *Effective Date* in our worked contract. The relevant chunk is the preamble (`c0000`, which contains "November 1, 2019"):

```text
--- bm25 (top 4)          1. c0027 [7.2 Governing Law]   2. c0007 [2.2 Terms of Payment]   3. c0034 [7.9 Amendment]   4. c0010 [3.1 Termination]
--- dense (top 4)         1. c0010 [3.1 Termination]     2. c0029 [7.4 Specific Perf.]     3. c0016 [3.6]             4. c0032 [7.7 Construction]
--- hybrid (top 4)        1. c0010                       2. c0016                          3. REL c0000 (bm25 #8, dense #5)
--- rerank (top 4)        1. c0010                       2. REL c0000                      3. c0007                    4. c0011
```

Neither retriever ranked the preamble in its top 4 (BM25 had it at 8, dense at 5). RRF still lifted it to rank 3 because **both** lists had it fairly high. The cross-encoder then moved it to rank 2. This is fusion and reranking working as intended. Section 4.3 shows that on average the cross-encoder did the opposite.

### 4.3 Baseline results on dev (verbatim CUAD questions)

{{include experiments/retrieval/report/tables/dev_baseline.md}}

<p class="caption">E00, dev split, contract setting, 1,372 queries, query = CUAD's question verbatim. Mean with 95% contract-bootstrap interval. Latency is warm, per query, for the whole configuration.</p>

**What the baseline tells us.**

- **All four configurations are far above random.** Recall@5 is 0.54–0.62 against 0.14 for random ranking. The Phase 1.1 retriever works.
- **BM25 beats dense retrieval.** Recall@5 is 0.593 vs 0.539, a paired difference of −0.055 [−0.076, −0.034] for dense. Contracts reuse precise legal phrases, and CUAD's descriptions use many of the same words as the clauses.
- **Fusion helps.** Hybrid beats BM25 by +0.023 [+0.006, +0.041] on Recall@5 and +0.026 on MRR@10, both significant. The two retrievers make partly different mistakes.
- **The cross-encoder makes things worse.** D is **below** C on every metric: Recall@5 −0.063 [−0.091, −0.032]. It is worse on 258 queries and better on 118. Its 6× latency (171 ms vs 25 ms median) buys a loss.
- **Two categories are at random level for every system:** *Parties* and *Document Name*. Section 7 explains why. Their relevant chunks are mostly preambles and title lines, which share no words with the question.

The cross-encoder's damage is concentrated in a few categories:

{{include experiments/retrieval/report/tables/dev_baseline_rerank_effect.md}}

<p class="caption">Recall@5 per configuration for the five categories where the cross-encoder helped most and the five where it hurt most (E00, dev).</p>

It helps a lot on dates, which hybrid retrieval finds poorly: a date sentence shares few words with "The date of the contract". It badly hurts clauses that BM25 finds easily (*Joint IP Ownership*, *Revenue/Profit Sharing*, *Covenant Not To Sue*, *Minimum Commitment*).

**A hypothesis, tested in Section 5.2.** The verbatim CUAD question is mostly template: `Highlight the parts (if any) of this contract related to "…" that should be reviewed by a lawyer. Details: …`. The cross-encoder was trained on MS MARCO, which pairs short web-search queries with passages. To this model, "parts of this contract that should be reviewed by a lawyer" describes almost every chunk equally well, so the template may drown out the category-specific words. BM25 is protected because it weights terms by rarity (IDF), and the template words occur in every query and in many chunks.

### 4.4 Baseline latency and cold start

{{include experiments/retrieval/report/tables/dev_latency.md}}

<p class="caption">Per-stage latency (median / p95 in ms, warm), mean number of (query, chunk) pairs re-scored, model load time and the first query after loading. Each row is one run of 1,372 dev queries.</p>

- **The cross-encoder dominates.** It accounts for about 85% of D's latency, because it runs a transformer over every (query, chunk) pair, up to 512 tokens each. BM25 (in memory) and RRF (a dictionary merge) are negligible. Dense retrieval costs one query embedding on the GPU plus one SQL query.
- **Fewer pairs than candidates.** Re-scoring "30 candidates" averaged 27 pairs, because 191 of the 510 contracts have 30 chunks or fewer.
- **No truncation.** No (query, chunk) pair exceeded the cross-encoder's 512-token limit. Phase 1.1 chunks are at most 400 tokens (counted with BGE's tokenizer), which leaves room for the query within 512.
- **Cold start.** Loading BGE takes about 3 s and the cross-encoder about 2 s. The first query after loading took about 0.3 s, against 0.17 s warm, because of GPU kernel compilation and database cache. A long-running service pays this once.
- **Exact search inside a contract.** With the contract filter, PostgreSQL used the B-tree index on `document_id` and compared the query with every one of the contract's vectors (between 1 and 554 chunks per contract, median 42). HNSW was not used (Phase 1.1, Section 14.3), and E21 confirmed it. So B's quality in the contract setting is *exact* nearest-neighbour quality.

## 5. Retrieval optimization

### 5.1 Method

The protocol, applied to every change:

1. **State the problem** the change could solve, and why it might work, before running anything.
2. **Change one factor**, starting from the current best configuration. All settings are overridden from an experiment file (`experiments/retrieval/configs/E*.toml`), never by editing code between runs.
3. **Run on dev only** (1,372 queries). The test split was not loaded until Section 6.
4. **Compare paired**, on the same queries, with the contract-bootstrap interval (Section 3.5).
5. **Apply the rule** (Section 3.7): keep a change only if Recall@5 rises significantly and neither guard metric falls significantly. Otherwise keep the existing setting.
6. **Record negative results too.** Every run directory is kept, including those of rejected changes, and runs are never overwritten (`cra eval run` refuses an existing run directory).

An experiment file looks like this (E12):

```toml
[experiment]
id = "E12"
name = "bm25-no-stemming"
question = "Does Snowball stemming help BM25 on contract clauses?"

[eval]
split = "dev"
setting = "contract"
formulation = "category_description"   # the current best query text (after E01)
systems = ["bm25"]
warmup = 5

[overrides.bm25]
stemmer = ""                            # the ONE factor changed
```

A `[sweep]` table expands into one run per value (for example `"rerank.candidates" = [5, 10, 20, 50]`). Overrides can change BM25, embedding, dense, hybrid and rerank settings. Chunking cannot be overridden, because changing it would change the chunk ids that the ground truth refers to (Section 5.9).

**All decisions at a glance.** Each row compares one change with its starting point on dev. `*` means the 95% interval excludes 0.

{{include experiments/retrieval/report/tables/dev_steps.md}}

![Paired change in Recall@5 for every tuning step](../../experiments/retrieval/report/figures/dev_steps.svg)

<p class="caption">Each line is a 95% contract-bootstrap interval for the change in Recall@5 (dev). Blue = kept. An interval crossing the vertical zero line means the data cannot tell the change apart from no change.</p>

**Of the 15 decisions, two changes were kept:** the query rewrite (E01) and a smaller cross-encoder pool (E40, for latency). Every other change was within noise or significantly worse. The Phase 1.1 defaults were already close to the best values we could measure.

### 5.2 Query formulation (E01, E02): the change that mattered

**Problem.** In the baseline, the cross-encoder made results worse (Section 4.3). Our hypothesis was that the CUAD template, which is identical in every question, drowns the useful words.

**Why this change.** The template words carry no information about *which* clause is wanted, because they are the same for all 41 categories. Removing them leaves CUAD's own category name and description, so nothing is invented. A real user of the agent would also ask "Governing Law. Which state's law governs the contract?", not "Highlight the parts (if any) of this contract…".

**Code.** No retriever code changed; the evaluation chooses the query text. `EvalQuery.text()` builds the rewrite deterministically from the parsed CUAD question:

```python
def text(self, formulation: str) -> str:
    if formulation == "cuad_question":
        return self.question                                  # verbatim
    if formulation == "category_description":
        return f"{self.category}. {self.description}"         # template words removed
    if formulation == "category_name":
        return self.category
    raise ValueError(f"unknown query formulation {formulation!r}; ...")
```

**Previous configuration:** `formulation = "cuad_question"` (E00). **New:** `formulation = "category_description"` (E01). Everything else is unchanged.

{{include experiments/retrieval/report/tables/dev_formulation.md}}

<p class="caption">E01, dev, rewritten query. Compare with the E00 table in Section 4.3.</p>

**What happened.** Every configuration improved significantly, and D improved most: Recall@5 rose from 0.554 to 0.706 (+0.152 [+0.131, +0.175]). With the rewritten query the cross-encoder **does** help, going from below hybrid to above it. Within E01, D beats C by +0.039 [+0.019, +0.061] on Recall@5 and +0.020 on nDCG@5, both significant. Its MRR@10 gain (+0.010) is not significant, so the cross-encoder mainly brings relevant chunks *into* the top 5 rather than to rank 1.

{{include experiments/retrieval/report/tables/dev_formulation_rerank_effect.md}}

<p class="caption">Where the cross-encoder helps and hurts after the query rewrite (E01, dev). Compare with Section 4.3: the losses on Joint IP Ownership, Revenue/Profit Sharing and Covenant Not To Sue are much smaller, but not gone.</p>

**E02, category name only** (`"Governing Law"`), tests whether the description matters. It does not help: D's Recall@5 fell by −0.021 [−0.041, −0.001] against E01, and C's MRR@10 fell significantly. The description carries useful words ("state/country's law", "restriction on the ability … to compete"). **Rejected.**

{{include experiments/retrieval/report/tables/dev_formulation_name.md}}

**Decision: keep `category_description`.** **Trade-off:** none in latency. In this evaluation, the agent's queries are now *derived from* CUAD's questions rather than identical to them. This is disclosed in every run record (`formulation_description`). For the agent itself, the lesson is concrete: query text should state the clause type and its legal meaning, without instructions addressed to a human reviewer.

### 5.3 BM25 parameters k1 and b (E10)

**Problem.** BM25 has two free parameters (Phase 1.1 document, Section 4.2):

- **k1** controls **term-frequency saturation**: how much the 5th occurrence of "terminate" adds compared with the 1st. A low k1 means one mention is almost as good as many.
- **b** controls **length normalization**: how much a long chunk is penalized for having more words. b = 0 means none; b = 1 means full normalization.

The defaults (1.2, 0.75) were tuned on web and news text. Contract clauses repeat defined terms ("Licensed Product", "Territory") and vary widely in length, so other values might fit better.

**What we ran.** A grid of 5 × 4 = 20 runs, BM25 only, with the E01 query (`[sweep] "bm25.k1" = [0.5, 0.9, 1.2, 1.6, 2.0]`, `"bm25.b" = [0.25, 0.5, 0.75, 1.0]`). Each run rebuilds the BM25 index in memory with the new parameters (`RetrievalService.build_bm25_in_memory`), because bm25s computes the scores when it builds the index.

{{include experiments/retrieval/report/tables/dev_bm25_grid.md}}

<p class="caption">Mean BM25 Recall@5 on dev, MRR@10 in brackets. ◆ = Phase 1.1 default; bold = highest Recall@5.</p>

**What happened.** The whole grid spans only about 0.015 of Recall@5. The best cell (k1 = 0.5, b = 1.0) beats the default by +0.003, which is not significant, and its MRR@10 is significantly *lower* (−0.008). **Decision: keep k1 = 1.2, b = 0.75.** **Trade-off:** none. **What we learned:** BM25 is insensitive to its parameters on this task. Picking the grid's best cell would have been fitting dev noise. Scanning 20 cells and keeping the maximum is exactly the situation where a "+0.003 improvement" appears by chance.

### 5.4 Stopwords and negations (E11, E13)

**Problem.** The BM25 analyzer removes 33 English stopwords before indexing (bm25s's list). That list contains **"no" and "not"**, which matter in contracts: "shall **not** compete" and "shall compete" are opposite obligations. Other legally important function words, namely *except*, *unless*, *nor* and *without*, are **not** on the list, so they were already indexed.

**Code modified** (`retrieval/bm25.py`). The analyzer accepted only `"en"`; any other value silently meant "no stopwords", which was a hidden trap. It now has explicit options and rejects unknown names:

```python
NEGATIONS = frozenset({"no", "not"})
STOPWORD_OPTIONS = ("en", "en_keep_negations", "")

def stopword_list(name: str) -> frozenset[str]:
    from bm25s.stopwords import STOPWORDS_EN
    if name == "en":
        return frozenset(STOPWORDS_EN)
    if name == "en_keep_negations":
        return frozenset(STOPWORDS_EN) - NEGATIONS
    if name == "":
        return frozenset()
    raise ValueError(f"bm25.stopwords must be one of {STOPWORD_OPTIONS}, got {name!r}")
```

{{include experiments/retrieval/report/tables/dev_bm25_text.md}}

<p class="caption">BM25 only, dev, E01 query. Δ is the paired change against the default analyzer.</p>

**What happened.**

- **Keeping negations** changed the ranking of only 5 of 1,372 queries, and the change is not significant. CUAD's descriptions rarely contain "no" or "not", so negations seldom reach the query. **Rejected.**
- **Removing no stopwords** gave BM25 a small but significant gain (Recall@5 about +0.013). Under our rule, a change must help **the system we deploy**, so E13 re-ran the whole pipeline with it.

{{include experiments/retrieval/report/tables/dev_stopwords_pipeline.md}}

<p class="caption">E13: the same change seen through C (hybrid) and D (cross-encoder), dev.</p>

- In the pipeline, the gain disappears: C changes by about −0.002 and D by about +0.001, neither significant. RRF uses only ranks, and the cross-encoder re-reads the text, so a small reordering inside BM25's list barely reaches the final top 5. **Decision: keep `stopwords = "en"`.** This is recorded as a *component-only* improvement. **Trade-off:** none; the default also keeps the index smaller.

**Why the negation question still matters.** BM25 is a bag of words: even with "not" indexed, it cannot tell "shall not compete" from "not … shall compete". Whether a clause *restricts* or *permits* something is a job for the generator and the self-reflection step (Stage 2), not for the retriever.

### 5.5 Stemming (E12)

**Problem.** Snowball stemming maps *terminate*, *termination* and *terminated* to `termin`. That merges useful word forms, but it can also merge legally different words: *assign*, *assignment* and *assignee* all become `assign`.

**What happened** (table in 5.4): without stemming, BM25's Recall@5 fell by about −0.039, which is significant. In CUAD, word-form variation between question and clause ("terminate" in the description, "termination" in the clause) matters more than the occasional false merge. **Rejected; stemming stays.**

### 5.6 Dense retrieval: the query instruction and exact vs approximate search (E20, E21, E97)

**The BGE query instruction (E20).** BGE v1.5 was trained to prefix *queries*, not passages, with `Represent this sentence for searching relevant passages: `. The model card says the prefix is optional for v1.5. We tested removing it.

{{include experiments/retrieval/report/tables/dev_dense.md}}

<p class="caption">Dense only, dev, E01 query.</p>

Without the instruction, dense Recall@5 fell by about −0.017, which is significant. **Rejected; the instruction stays.** The model card's "optional" means it still works without the prefix, not that the prefix has no effect.

**Exact vs approximate search (E21).** HNSW is approximate: it can miss true nearest neighbours (Phase 1.1, Section 6.4). E21 forced exact search (`dense.exact_search = true`). All 1,372 ranked lists were **identical** to the default run. In the contract setting PostgreSQL already searches exactly, because the `document_id` filter selects a few dozen rows and the planner prefers the B-tree index plus an exact sort over the HNSW graph. **No change; nothing to tune in the contract setting.**

**Where HNSW does matter: the corpus setting (E97).** `cra eval ann` compares HNSW with exact search for the 41 dev category queries at three filter scopes: the whole corpus, one split (102 contracts) and one contract. It reports how many of the exact top-k neighbours HNSW also returns ("ANN recall"). It also records which plan PostgreSQL chose. This measures the *index*, not relevance, so it uses no labels.

{{include experiments/retrieval/report/tables/ann_check.md}}

{{include experiments/retrieval/report/tables/ann_plans.md}}

<p class="caption">E97 (`cra eval ann`): 123 distinct query texts (the 41 dev category queries in all three formulations). "ANN recall@k" = share of the exact top k that HNSW also returned. Times include Python and the database round trip.</p>

**What this shows.**

- **Unfiltered, HNSW is an approximation you can measure.** At our setting (`ef_search = 100`), HNSW returns 96.2% of the exact top 10 and is about 20× faster than an exact scan (3.8 vs 76 ms). 23 of the 123 queries lose at least one true top-10 neighbour. Raising `ef_search` to 200 recovers most of that (97.9%) for about 1 ms more.
- **Filtered to 102 contracts, HNSW lost nothing.** PostgreSQL still chose the HNSW index, but only about 20% of the vectors pass the filter. pgvector's *iterative scan* (`hnsw.iterative_scan = relaxed_order`, set in Phase 1.1) therefore keeps walking the graph until 50 rows pass. The plan shows the effect: for one query the scan visited 379 entries and discarded 329 that belonged to other contracts. That much wider search found the exact top 50 for every query and at every `ef_search`, and took about as long as an exact scan.
- **One contract: exact.** The planner uses the `document_id` index and computes every distance (Section 4.4).

**Decision:** keep `ef_search = 100`. The only scope where the approximation costs anything, an unfiltered search of all 34,264 chunks, is not used by the agent or by either evaluation setting. **What we learned:** in this project, dense retrieval errors in both settings come from the embedding model, not from the index.

### 5.7 Rank fusion: RRF k, weights and candidate depth (E30, E31, E32)

**Problem.** Hybrid (C) depends on three choices:

- the RRF constant **k** in \(\text{score}(d) = \sum_i w_i / (k + \text{rank}_i(d))\). A small k makes rank 1 dominate; a large k flattens the curve.
- the **weights** \(w_\text{BM25}, w_\text{dense}\). After E01, BM25 was still stronger than dense (Recall@5 0.642 vs 0.603), so down-weighting dense might help.
- the **depth**: how many candidates each retriever contributes (50 each by default).

{{include experiments/retrieval/report/tables/dev_fusion.md}}

<p class="caption">Hybrid (C) only, dev, E01 query. Each variant changes one setting from the default (first row).</p>

**What happened.** Fifteen variants, and none is significantly better than the default. The best ones (k = 10, dense weight 0.5, depth 10 / 100) gain less than 0.01 with intervals that include 0. Only extreme settings hurt, such as k = 1 (rank 1 dominates) or very shallow depth. **Decision: keep k = 60, weights 1 / 1, depth 50 / 50.** **Trade-off:** none. RRF is robust to its parameters, which is the reason it is popular. In the contract setting, a depth of 50 already covers most of a contract, so changing it moves little.

### 5.8 Cross-encoder candidate pool (E40)

**Problem.** The cross-encoder is about 85% of D's latency, and its cost grows linearly with the number of (query, chunk) pairs. How many fused candidates must it re-score?

**Code/config modified.** One value in `config/retrieval.toml`:

```toml
[rerank]
# Phase 1.2 (E40, dev): 20 instead of the Phase 1.1 value 30. Recall@5, MRR@10 and nDCG@5 did not
# change significantly; the cross-encoder scores ~31% fewer pairs (rerank stage median 121 ms instead of 138 ms).
candidates = 20
```

The dataclass default in `config.py` was changed to match. Experiment files that represent the Phase 1.1 baseline (E00, E01, E02, E13, E90, E95) now pin `candidates = 30` explicitly, so re-running them reproduces the recorded runs. A check confirmed that their settings equal the ones stored in each `run.json`.

{{include experiments/retrieval/report/tables/dev_rerank_pool.md}}

![Cross-encoder pool size: quality and latency](../../experiments/retrieval/report/figures/dev_rerank_pool.svg)

<p class="caption">Left: D's Recall@5 and MRR@10 on dev by pool size; the dashed line is C without reranking. Right: median cross-encoder time per query. 30 = E01; the others are the E40 sweep.</p>

**What happened.**

- **5 candidates** can only reorder C's top 5, so Recall@5 equals C's by construction. That pool buys MRR (rank order) but no recall.
- **10 candidates:** Recall@5 fell by −0.013 [−0.026, −0.002] against 30, which is significant. **Rejected** under the latency rule.
- **20 candidates:** Recall@5 −0.004, MRR@10 +0.001 and nDCG@5 +0.000 against 30, none significant. The cross-encoder scores 18.7 pairs instead of 27.1 per query on average. The rerank stage's median time fell from 138 to 121 ms, and its p95 from 189 to 154 ms. **Kept** under the latency rule.
- **50 candidates:** +0.003 Recall@5 (not significant) for about 60% more cross-encoder time. **Rejected.**

**Trade-off.** We accept a statistically invisible loss: Recall@5 −0.004 and Recall@10 −0.007 on dev, neither significant, in exchange for a predictable cut in the slowest stage. The latency comparison crosses two runs (E01 and E40). Between-run noise in other stages was about ±3 ms, much smaller than the 17 ms cut, and the cut follows directly from scoring 31% fewer pairs. On the test split, where both configurations ran (Section 6.5), the stage median fell from 150 to 125 ms.

### 5.9 Chunking: investigated, not changed

**Why not simply try a different chunker?** Changing the chunker changes the chunks, so every chunk id, the relevant-chunk labels, the BM25 index and all 34,264 embeddings change with it. A fair comparison would need:

1. a **separate** database and index (to avoid destroying the Phase 1.1 corpus that all other results refer to),
2. ground truth rebuilt for the new chunks with the same relevance rule,
3. a metric that does not reward smaller chunks for free. With smaller chunks, any top-5 covers less text, and a span split in two changes Recall@K. **SpanRecall@K at an equal token budget** is the right yardstick.

That is a project of its own. It also risks the property the quotation verifier depends on: chunks must keep exact character offsets into the source. So Phase 1.2 **measured** how the current chunking affects retrieval (Section 7.3) instead of changing it, and left the experiment as a recommended next step with the protocol above.

### 5.10 What was kept, in one place

| Setting | Phase 1.1 | After Phase 1.2 | Evidence |
|---|---|---|---|
| Query text | CUAD question verbatim | `<category>. <description>` | E01: significant gain for A, B, C and D |
| `rerank.candidates` | 30 | **20** | E40: no significant loss, about 31% fewer pairs |
| BM25 k1, b | 1.2, 0.75 | unchanged | E10: no significant gain anywhere in the grid |
| BM25 stopwords, stemming | `en`, Snowball | unchanged | E11–E13: component-only gain did not reach the pipeline; stemming helps |
| BGE query instruction | on | unchanged | E20: removing it hurts |
| HNSW / exact | HNSW, ef_search 100 | unchanged | E21: identical lists in the contract setting |
| RRF k, weights, depth | 60, 1 / 1, 50 / 50 | unchanged | E30–E32: nothing significant |
| Cross-encoder model | MiniLM-L-6 (MS MARCO) | unchanged | With the rewritten query it helps significantly; no experiment gave a strong reason to switch |

**Code changes in this phase** (all local, nothing committed):

- New package `src/contract_review/evaluation/` (`cuad_labels`, `splits`, `relevance`, `dataset`, `metrics`, `runner`, `scoring`, `experiment`, `analysis`, `ann`, `cli`) and the `cra eval` commands.
- `retrieval/bm25.py`: explicit stopword options (`en`, `en_keep_negations`, none), and an error for unknown values instead of a silent fallback.
- `retrieval/service.py`: `build_bm25_in_memory()` (BM25 with overridden parameters, without touching the index on disk) and `describe_loaded()` (devices and index manifest for run records).
- `storage/database.py`: `ChunkStore.chunk_offsets()` and `document_hashes()`, read-only helpers for the dataset build.
- `config/retrieval.toml` and `config.py`: `rerank.candidates` 30 → 20.
- `scripts/eval_report.py` (tables and figures) and `scripts/build_docs.py` (`{{include}}` and images).

## 6. Results and analysis

### 6.1 How the test split was used

After the last dev decision (E40), four runs were made on the **test split**, each exactly once:

| Run | Setting | Configuration | Command |
|---|---|---|---|
| E90 | contract | Phase 1.1 baseline (verbatim question, 30 candidates) | `uv run cra eval run experiments/retrieval/configs/E90_baseline_test.toml` |
| E91 | contract | Optimized (rewritten query, 20 candidates) | `... E91_optimized_test.toml` |
| E95 | corpus | Phase 1.1 baseline | `... E95_corpus-baseline_test.toml` |
| E96 | corpus | Optimized | `... E96_corpus-optimized_test.toml` |

The test split has 1,244 contract-setting queries. One has no relevant chunk, because its only span lies in a title line the chunker dropped (Section 2.6), so **1,243 are scored**. In the corpus setting, 40 of the 41 categories occur in at least one test contract; *Price Restrictions* occurs in none, so its query is not scored.

### 6.2 The headline result (contract setting, test)

{{include experiments/retrieval/report/tables/test_baseline.md}}

<p class="caption">E90: the Phase 1.1 retriever on the test split.</p>

{{include experiments/retrieval/report/tables/test_optimized.md}}

<p class="caption">E91: the configuration retained after dev tuning, on the test split.</p>

{{include experiments/retrieval/report/tables/test_baseline_vs_optimized.md}}

<p class="caption">Paired change, baseline → optimized, on the same 1,243 test queries (95% contract-bootstrap interval). Every change is significant.</p>

**In plain language.**

- **The tuned configuration generalizes.** Every system improves on the untouched test split, and the full pipeline (D) improves most: Recall@5 rose from 0.538 to **0.685** (+0.146 [+0.125, +0.167]). MRR@10 rose from 0.463 to 0.597. On dev the same two changes moved D from 0.554 to 0.703 (+0.149), so the test gain matches what dev predicted.
- **Recall@5 = 0.685 means** that for a typical clause in a contract under review, about 69% of the chunks that contain the lawyers' answer are among the five chunks D hands to the generator. Hit@5 is 0.754, so for **three queries in four, at least one correct chunk** is in the top 5. For one in four, the generator will see no correct evidence, which is why Stage 2 needs a way to say "not found".
- **The order of the systems changed.** In the baseline, D was the *worst* hybrid-based system. After the query fix, D is the best: +0.028 [+0.010, +0.048] Recall@5 over C on test. The most complex system was the best only once its input was right.

{{include experiments/retrieval/report/tables/test_optimized_hits.md}}

<p class="caption">E91, test: Hit@1, Hit@5 and SpanRecall@5 (share of expert spans touched by the top 5).</p>

### 6.3 Recall at different cutoffs

![Recall@K on the test split](../../experiments/retrieval/report/figures/test_recall_at_k.svg)

<p class="caption">Recall@K for K = 1, 3, 5 and 10, test split, optimized configuration. The dashed line is the expected score of a random ranking.</p>

- **At K = 1, D does not beat C** (0.406 vs 0.406). The cross-encoder's benefit is in ranks 2–5, pulling relevant chunks into the top 5 from further down, not in choosing the single best chunk.
- **From K = 5 to K = 10**, D's recall rises from 0.685 to 0.776. A generator that reads 10 chunks would see about 9 percentage points more of the relevant chunks, at roughly twice the context cost. This is the main lever for Stage 2's RAG-vs-long-context benchmark.
- **All systems are about 4× above random** at K = 5 (0.61–0.69 vs 0.16), and the gap to random narrows as K grows, as it must: Recall@N = 1 for everyone.

### 6.4 Comparing the four systems

{{include experiments/retrieval/report/tables/test_system_differences.md}}

<p class="caption">Paired differences between systems on the same test queries (optimized configuration). * = 95% interval excludes 0.</p>

**BM25 vs dense (B − A).** Dense retrieval is significantly worse on every metric (Recall@5 −0.044). Contract clauses are drafted with fixed legal phrases, and CUAD's category descriptions share many of those words, which is BM25's home ground. Dense wins in specific categories where wording varies: *Expiration Date* (0.96 vs 0.88), *Termination For Convenience* and *Non-Compete* (Section 6.6).

**Hybrid vs BM25 (C − A).** On test, fusion **did not** significantly raise Recall@5 (+0.005), but it did raise MRR@10 (+0.030) and nDCG@5 (+0.017) significantly. On dev it also raised Recall@5 (+0.025). The honest summary: fusion reliably improves *ordering*, and its recall benefit is small and not stable across splits. It also costs about 20 ms more than BM25 alone, mostly for the query embedding.

**Cross-encoder vs hybrid (D − C).** Significantly better Recall@5 (+0.028) but not better MRR@10 (+0.002). It costs about 6× C's latency. Section 6.6 shows that this average hides a split by category.

### 6.5 Quality vs latency

![Quality and latency, baseline vs optimized](../../experiments/retrieval/report/figures/test_quality_latency.svg)

<p class="caption">Each arrow goes from the Phase 1.1 baseline (hollow) to the optimized configuration (filled), test split. Latency is the warm median per query; log scale.</p>

{{include experiments/retrieval/report/tables/test_latency.md}}

<p class="caption">Stage latencies on the test split (warm; median / p95 ms). The cross-encoder pool fell from 30 to 20, so 18.7 instead of 26.6 pairs were scored on average.</p>

**Reading the chart.** Arrows pointing straight up are free gains, from the query rewrite. D's arrow points **up and to the left**: better *and* faster, because of the smaller pool (rerank stage median 150 → 125 ms, p95 222 → 156 ms). For an interactive agent that looks up 41 clause types per contract, D costs about 41 × 0.15 s ≈ 6 s of retrieval per contract on this laptop, while C costs about 1 s. That is a real product trade-off, quantified in Section 8.

### 6.6 Per-category results

![Recall@5 per category](../../experiments/retrieval/report/figures/test_per_category.svg)

<p class="caption">Recall@5 per category on the test split, optimized configuration; the gray tick is the random ranking. Categories are sorted by D's score; the number of test queries is in brackets. The full table is in Section 12.3.</p>

**What the categories tell us.**

- **Easy, formulaic clauses** (*Governing Law*, *Expiration Date*, *Renewal Term*, *Notice Period To Terminate Renewal*, *Uncapped Liability*) reach 0.9–1.0 with every system. Their wording is standard ("governed by the laws of the State of…").
- **Dates, names and parties are where the cross-encoder earns its cost.** *Agreement Date*: C 0.45 → D 0.74. *Document Name*: 0.36 → 0.56. *Parties*: 0.27 → 0.37. These are frequent categories (about 100 queries each), so they dominate the average.
- **The cross-encoder loses in many smaller categories.** On test, D is below C in **22 of the 40** categories that occur there and above in 15. On dev the split is 23 vs 13 of 41. Losses include *Revenue/Profit Sharing* (0.38 → 0.20), *Change Of Control* (0.86 → 0.67) and *Volume Restriction* (0.26 → 0.12). BM25 alone is the best system, or tied for best, in 16 of 40 test categories.
- **Parties and Document Name stay near random** for A, B and C. Section 7.3 explains why.

**What this means for the design** (a hypothesis, not a tested result): a category-aware policy, for example "use the cross-encoder for dates, names and parties and keep C's order elsewhere", could beat both C and D. It was **not** tried in this phase. The observation came partly from the test split, so a fair test now needs data that has not been looked at: the 306 reserved training contracts (Section 11).

### 6.7 Dev vs test: did the tuning generalize?

{{include experiments/retrieval/report/tables/dev_vs_test.md}}

<p class="caption">Recall@5 on dev and test for the same configurations. "Dev, optimized" uses E01 for A, B and C (the pool size does not affect them) and E40 with 20 candidates for D, which is exactly the configuration E91 ran on test.</p>

Dev and test agree to within about 0.02 for every system and both configurations, and every conclusion holds on both: BM25 > dense, D < C before the rewrite and D > C after it. Two features of the protocol explain why: only **two** changes were kept, and both were large or structural rather than "best of 20" picks. Small, unstable gains (BM25 grid, RRF k, weights) were rejected, so there was little dev noise to carry over.

### 6.8 The corpus setting (secondary)

{{include experiments/retrieval/report/tables/test_corpus_baseline.md}}

<p class="caption">E95: Phase 1.1 configuration, corpus setting, 40 category queries, each searching all 6,437 chunks of the 102 test contracts.</p>

{{include experiments/retrieval/report/tables/test_corpus_optimized.md}}

<p class="caption">E96: optimized configuration, corpus setting. D returns only its 20 re-scored candidates (30 in E95), so D's Recall@30 is capped by the pool size and should not be compared with the other systems.</p>

{{include experiments/retrieval/report/tables/test_corpus_baseline_vs_optimized.md}}

<p class="caption">Paired change E95 → E96. With 40 queries the intervals are wide; each query is its own cluster.</p>

**In plain language.** In a portfolio search ("find indemnity-cap clauses across 102 contracts"), the optimized D puts a correct clause first for 68% of categories (Precision@1 0.675), and about half of its top 5 are correct (Precision@5 0.535). The query rewrite helped D most here too (Precision@1 +0.275). Precision is the meaningful metric in this setting: a category such as *Governing Law* has 90 relevant chunks across 83 contracts, so Recall@30 cannot exceed 30/90. With only 40 queries, differences smaller than about 0.1 cannot be distinguished. This setting was not used for any decision.

### 6.9 Per-query examples

All three are from E91 (test, optimized configuration), shown with `cra eval show <run> <query_id> --n 3`. Chunk previews are shortened.

**1. The cross-encoder rescues a date.** *Agreement Date* in an endorsement agreement (31 chunks; the relevant chunk is the preamble, "…is made and entered into as of August 24, 1995, by and among…").

```text
          rank 1                  rank 2                rank 3              relevant chunk at
bm25      c0030 Addendum          c0029 Miscellaneous   c0002 Grant         13
dense     c0027 No Waiver         c0014 Labeling        c0029 Misc.          4
hybrid    c0029 Miscellaneous     c0027 No Waiver       c0017 Records        7
rerank    REL c0000 Preamble      c0023 Remedies        c0030 Addendum       1
          (score -0.44)           (-3.58)               (-4.44)
```

The query "Agreement Date. The date of the contract" shares almost no words with "made and entered into as of August 24, 1995". BM25 is lost. Dense retrieval sees *some* similarity (rank 4), and RRF averages it down to rank 7. The cross-encoder reads the query and the preamble **together** and recognizes that the sentence states the contract date. It scores the preamble more than 3 points (in log-odds) above every other chunk.

**2. The cross-encoder demotes a correct answer.** *Revenue/Profit Sharing* in another endorsement agreement (28 chunks; relevant: "Schedule A > 1. Royalty").

```text
          rank 1                  rank 2                rank 3              relevant chunk at
hybrid    REL c0025 Royalty       c0009 Restricted      c0010 Reps and       1  (bm25 #3, dense #1)
                                  Stock                 Warranties
rerank    c0018 Assignability     c0019 Waiver          c0021 Integration   14
          (score -8.81)           (-9.73)               (-10.14)
```

Both first-stage retrievers found the royalty clause, and fusion ranked it first. The cross-encoder's scores are all very low (−8.8 and below): it found **nothing** that looked like an answer, so its ordering among the "non-answers" is close to arbitrary. It was trained on web search questions (MS MARCO). Recognizing that a royalty paid in warrants is a form of revenue sharing is a legal judgement it was never taught. A useful signal for later stages: when the best cross-encoder score is very low, the reranker's order is not trustworthy.

**3. Everyone fails on Parties.** *Parties* in a supply agreement (45 chunks; relevant: the preamble, "ODM - SUPPLY AGREEMENT BETWEEN: ORGANIC PREPARATIONS INC. … 'the Manufacturer' -- AND -- AGAPE ATP I…").

```text
          rank 1                                relevant chunk at
bm25      c0035 14.2 Entire Agreement           not in its list
dense     c0035 14.2 Entire Agreement           42
hybrid    c0035                                 42
rerank    c0035                                 not in its 20 candidates
          ("...the entire understanding of the parties with respect to...")
```

The query "Parties. The two or more parties who signed the contract" matches the **word** "parties", which appears in boilerplate everywhere ("the entire understanding of the parties"). The actual parties are named in the preamble without that word. This is a structural failure, discussed in Section 7.3.

## 7. Failure analysis and limitations

### 7.1 Where the misses are

Every query of every system is classified by `evaluation/analysis.py` into one of three outcomes. **Hit**: a relevant chunk is in the top 5. **Below rank 5**: the system returned a relevant chunk, but lower. **Not in the returned list**: no relevant chunk at all.

{{include experiments/retrieval/report/tables/test_failure_outcomes.md}}

![Failure outcomes per system](../../experiments/retrieval/report/figures/test_failure_outcomes.svg)

<p class="caption">Test split, optimized configuration, 1,243 queries. For D, "not in the returned list" means the relevant chunk was not among the 20 candidates the cross-encoder re-scored.</p>

**What the breakdown says.**

- **Most misses are ranking misses, not recall misses.** C has a relevant chunk somewhere in its list for 98% of queries (all but 26), but in the top 5 for only 72%. The evidence is usually *retrieved* and then *ranked too low*. That is good news: better ranking, not wider search, is the lever.
- **The cross-encoder trades the two kinds of miss.** It promotes 104 queries into the top 5 and demotes 66 out of it (net +38). It also cannot recover the 131 queries whose relevant chunk sits below C's 20th rank. Those are a hard ceiling for D at this pool size.
- **BM25 misses outright more often** (127 queries with no relevant chunk in its top 50). These are clauses that share no stemmed word with the query, such as dates and names. Dense retrieval almost always finds *something* (only 48 outright misses) but ranks it lower. This is the complementarity that makes fusion work.
- **Split spans and many-relevant queries are not the problem.** Only 8 of D's 306 misses involve a span the chunker cut in two, and only 1 involves a query with more than 5 relevant chunks.

### 7.2 What the top-ranked wrong chunk is

When D's top-1 chunk is wrong (644 of 1,243 queries), what is it?

{{include experiments/retrieval/report/tables/test_failure_confusions.md}}

<p class="caption">"Another category's clause" = the top-1 chunk overlaps an expert span of a different category in the same contract. "Unlabelled" = it overlaps no expert span at all.</p>

- **The date categories confuse each other.** *Agreement Date → Expiration Date* is the most frequent confusion for every system. CUAD's README puts *Agreement Date*, *Effective Date* and *Expiration Date* in one group because they often share a sentence (an illustrative example: "This Agreement, effective as of January 1, 2019, shall remain in force for three years"). A chunk that is right for *Expiration Date* is often a near miss for *Agreement Date*. Distinguishing them is a reading task for the generator, not a retrieval task.
- **Most wrong top-1 chunks are unlabelled** (408 of D's 644). Some of these are genuinely irrelevant boilerplate. Others may be relevant text that the annotators did not mark (hypothetically, a second governing-law sentence in an exhibit). Our metric counts those as errors. We cannot tell the two cases apart without re-annotating, which we did not do (Section 7.5).

### 7.3 Structurally hard categories: Parties and Document Name

These two categories have about 100 queries each and sit at random level for A, B and C (Section 6.6). The reason is structural, not a tuning problem:

- **The query words are everywhere, the answer words are nowhere.** "Parties. The two or more parties who signed the contract" matches boilerplate that uses the word "parties" ("the entire understanding of the parties"). The actual answer, the company names in the preamble, does not use the word (example 3 in Section 6.9). "Document Name. The name of the contract" matches any chunk that says "this Agreement".
- **The answer is located by position, not by content.** The contract's name and its parties are almost always at the top. A lawyer finds them by looking at page 1, not by searching.
- **Phase 1.1 drops some title lines.** Short title lines are dropped as noise, which caused the 2 unmatched spans.

The cross-encoder helps somewhat (Document Name 0.36 → 0.56), because it can recognize a preamble when it reads one. The natural fix is **structural**: always give the generator the preamble chunk for these categories. That is a design recommendation for Stage 2, not a measured result.

### 7.4 What the chunking does to retrieval

{{include experiments/retrieval/report/tables/test_chunking.md}}

<p class="caption">Measured from chunk metadata in PostgreSQL and the E91 run (test split). `clause_part` = a piece of a clause the chunker split because it was too long.</p>

- **Relevant chunks are longer than average** (median 183 vs 113 tokens). A longer chunk covers more text and so is more likely to overlap some expert span. This is a **bias in chunk-level relevance**: a 400-token chunk that contains a 10-character date counts as fully relevant. It is one reason SpanRecall@K at an equal token budget is the right yardstick for comparing chunkers (Section 5.9).
- **Split clauses are slightly over-represented among relevant chunks** (26.5% vs 21.7%). Long clauses, such as licence grants and liability caps, are exactly the ones lawyers care about.
- **Spans cut across chunks did not hurt.** D's Hit@5 is 0.778 for the 36 queries with a split span and 0.753 for the rest. Phase 1.1's clause-aware chunking keeps 98.5% of spans inside one chunk, and split spans give two chances to be found.

**Verdict on chunking:** no evidence that chunking is a major source of retrieval error in this setup. The dominant errors are vocabulary mismatch (dates, parties, names) and ranking (relevant chunk retrieved but placed below 5).

### 7.5 Limitations of CUAD and its annotations

- **Missing labels.** CUAD's own process included an extra review pass for clauses the humans had missed, which shows that misses happen. A missing label turns a correct retrieval into a counted error. Our scores are therefore **lower bounds** in that respect.
- **Label boundaries vary.** One annotator highlights a sentence, another a whole section. Chunk-level overlap absorbs most of this variation, which is one reason we chose it.
- **One document source.** All contracts are US SEC filings in English. The 302 titles that contain a filing date range from 1994 to 2020. Scanned contracts, other jurisdictions, other languages and private (unfiled) contracts may behave differently.
- **Templated questions.** All 41 questions share one template. CUAD tests *finding clause types*, not answering free-form questions such as "can we terminate if they are acquired?".
- **Absent clauses are not evaluated here.** 68% of (contract, category) pairs have no clause. Retrieval cannot be scored on them, and the agent's ability to say "no such clause" is a Stage 2 question.

### 7.6 Limitations of the relevance definition

- **Binary and chunk-level.** A chunk with one sentence of the answer and 300 tokens of something else counts the same as a chunk that is the answer.
- **Tied to the chunker.** Recall@K and nDCG@K change if the chunker changes, even with the same retriever. Comparisons are valid only within one chunking (fingerprint `ff2e4ee0e7f9`). SpanRecall@5 is reported as a chunking-independent check.
- **One chunk can be right for several categories.** This is not an error in the labels, but it makes "confusions" between related categories partly unavoidable.

### 7.7 Data leakage: what was prevented and what remains

**Prevented, by construction:** answers never reach the retriever (two files, typed inputs, scoring last, an automated leak check); every contract belongs to exactly one split; tuning used dev only; the test split was run once after all decisions; every run is recorded, including rejected ones.

**What remains, stated openly:**

1. **We have now seen test results.** Any *new* idea inspired by them, such as the category-aware reranking in Section 6.6, must be validated on data not yet looked at. The 306 reserved training contracts exist for that.
2. **Corpus statistics include test contracts.** BM25's IDF is computed over all 510 contracts. This uses no labels and is what a deployed system would do, but it is not a strict "unseen corpus" setup.
3. **Pre-training exposure is unknown.** SEC contracts are public web text. BGE and the MS MARCO cross-encoder may have seen some of these documents during pre-training. Their training data is not published in enough detail to check. This would affect any evaluation on CUAD with these models.

### 7.8 Generalization to unseen contracts

- **Within CUAD: good evidence.** Dev and test differ by less than 0.02 Recall@5 for every system (Section 6.7), so the configuration does not depend on which contracts were used for tuning.
- **Beyond CUAD: unknown.** We have no labelled non-CUAD contracts. A lawyer's own contracts may use different templates, contain tables, or be scanned with OCR errors. The query rewrite, however, is generic ("clause type + legal meaning") and is likely to transfer, because it removes text that carries no information.
- **Latency is for one machine** (Apple M4 with MPS, PostgreSQL in Docker on the same machine). Absolute numbers will differ on a server; the *ratios* (cross-encoder ≈ 6× hybrid, cost linear in pairs) should transfer.

## 8. Interview preparation

**Q1. Why CUAD?**
It is the only large, public, expert-annotated dataset for exactly our task: finding 41 clause types in real commercial contracts. It has 510 SEC-filed contracts and 13,823 answer spans, labelled by trained law students and reviewed by attorneys. Crucially, its answers are **character offsets**, so ground truth can be mapped onto our chunks exactly, with no fuzzy matching or LLM judge. It also has an official train/test split, which makes our test numbers comparable and our test set impossible to cherry-pick.

**Q2. What is ground truth in your evaluation?**
For each (contract, clause category) where the clause exists, the ground truth is the set of chunks whose character range overlaps an expert answer span. It is derived mechanically from CUAD's offsets and our stored chunk offsets: no judgement of ours, no model. It lives in `ground_truth.jsonl`, separate from `queries.jsonl`, and only the scoring module reads it, after retrieval has finished.

**Q3. How do character offsets work?**
CUAD stores each contract as one string and each answer as `(text, answer_start)`. The answer occupies the half-open range `[answer_start, answer_start + len(text))`, so `context[start:end] == text` must hold, and we verified it for all 13,823 spans. Phase 1.1 stored `char_start` and `char_end` for every chunk in the **same** string, and we verified all 34,264 chunks against it. Matching is then integer interval arithmetic. The same offsets will let the quotation verifier check that a quoted clause really exists in the source.

**Q4. How do you determine relevant chunks?**
Rule `relevance-v1`: a chunk is relevant if `min(chunk_end, span_end) − max(chunk_start, span_start) > 0` for some expert span, that is, if they share at least one character. Binary, because CUAD does not grade relevance. "Overlap" rather than "contains", because 1.4% of spans are cut across two chunks and containment would leave them with no relevant chunk. In practice the choice rarely matters: 98.5% of spans lie inside one chunk. Edge cases are explicit: 2 spans in dropped title lines are recorded as unmatched, and the 2 queries they leave without a relevant chunk are excluded and counted.

**Q5. Why Recall@K?**
Because the generator can only use what it is given. If it reads 5 chunks per clause type, Recall@5 is the ceiling on what extraction, risk scoring and quotation verification can achieve. It is our primary metric. Its blind spot is order within the top K, which is why we also track MRR and nDCG. We report K = 1, 3, 5 and 10 to show the cost-quality curve: on test, D goes from 0.406 at K = 1 to 0.685 at K = 5 and 0.776 at K = 10.

**Q6. Why MRR?**
It measures how far down the first correct chunk is: 1/rank, averaged. It matters wherever only the top result is used, for example "show me the governing-law clause", and it penalizes changes that keep recall but push the best chunk down. We use MRR@10, with a cutoff, so that systems returning lists of different lengths are compared fairly. It was a guard metric: one candidate change (BM25 k1 = 0.5, b = 1.0) was rejected partly because its MRR@10 dropped significantly.

**Q7. Why nDCG?**
It rewards every relevant chunk with a logarithmically decreasing weight by rank and normalizes by the ideal ranking, so 1.0 means perfect order. With binary relevance, its advantage over recall is that it rewards *placing* evidence near the top, which matters because LLMs attend more to the start of the context. We chose binary gains deliberately; grades would have been our invention. It was the second guard metric.

**Q8. How did you compare BM25 and dense retrieval?**
On identical queries, labels, contract filters and cutoffs. The runner makes one hybrid call and records BM25's and dense's own ranked lists, the exact inputs fusion used. We compared them with a **paired contract-cluster bootstrap**: per-query differences, resampled by contract, 2,000 times. Result: BM25 is significantly better (test Recall@5 0.652 vs 0.608, difference −0.044 [−0.068, −0.019] for dense), because legal drafting reuses exact phrases. Dense wins on specific categories with variable wording (*Expiration Date*, *Termination For Convenience*). We also checked that the vector index was not the problem: within one contract the search is exact, and E21 forcing exact search produced identical lists.

**Q9. How did you evaluate hybrid retrieval?**
Against both of its inputs on the same queries, and as a function of its parameters. Fusion improved ordering reliably (test MRR@10 +0.030 over BM25, significant), but its Recall@5 gain was significant on dev (+0.025) and not on test (+0.005). We swept RRF k (1–100), the dense weight (0.5–1.5) and the candidate depth (10–100 per retriever): 15 variants, none significantly better than k = 60, equal weights and depth 50. Conclusion: RRF is robust, and its main value is in ordering.

**Q10. How did you measure reranking improvements?**
D re-scores C's first N candidates, so D − C isolates the cross-encoder. The surprise came in the baseline: with CUAD's verbatim question, the cross-encoder made results **worse** (dev Recall@5 −0.063, significant). We traced it to the query: the CUAD template ("Highlight the parts (if any) of this contract…") is identical for all categories and misleads a model trained on short web queries. With the rewritten query, D beats C (test +0.028 Recall@5, significant). We also swept the pool size: 20 candidates kept quality and cut the rerank stage from 150 to 125 ms median on test. We report the cost too: D is about 6× C's latency, about 6 s vs 1 s for all 41 clause types of one contract on this laptop. Its gains come from dates, names and parties; it ranks below hybrid in 22 of the 40 test categories, mostly smaller clause categories.

**Q11. How did you prevent data leakage?**
At four levels. (1) **Inputs:** queries and answers are in separate files; the runner accepts only a query type with no answer fields; scoring happens after retrieval; an automated check confirms no query contains answer text. (2) **Split:** by contract, so no contract contributes to both tuning and testing; the test split is CUAD's official one. (3) **Protocol:** all tuning on dev; the test split was run once at the end; decisions followed rules fixed in advance, checked automatically. (4) **Honesty about residual risks:** IDF statistics include test text (no labels); pre-training exposure of public models cannot be checked; and now that test results have been seen, new ideas must be validated on the 306 reserved contracts.

**Q12. How did you improve retrieval performance?**
With one-factor-at-a-time experiments on dev, paired significance tests and a fixed decision rule. Of 15 decisions, two changes were kept: (1) rewriting the query as "category. description", which raised D's test Recall@5 from 0.538 to 0.685 and MRR@10 from 0.463 to 0.597; and (2) a smaller cross-encoder pool (30 → 20), which cut latency without a significant quality loss. BM25 parameters, stopwords, stemming, the BGE instruction, RRF settings and the index were tested and **left unchanged**, because their gains were within noise or negative. The improvement came from understanding a failure, the template confusing the cross-encoder, not from parameter search.

**Q13. What are the limitations of your evaluation?**
Chunk-level binary relevance depends on the chunker and favors long chunks. CUAD has missing labels, so scores are lower bounds. Questions are templated, and all contracts are English SEC filings. Absent clauses are not scored. The corpus setting has only 40 queries, so its intervals are wide. Latency comes from one laptop. Test results have now been viewed, so new ideas need fresh data. And retrieval metrics measure *evidence availability*, not whether the agent's final answer is right: that is Stage 2 (faithfulness, answer relevance).

## 9. Tools, installation and commands

### 9.1 Environment

Unchanged from Phase 1.1: the project's own virtual environment `.venv`, managed by **uv** (0.13.15), with **CPython 3.13.18**. Anaconda base is not used. PostgreSQL 17.8 with pgvector 0.8.1 runs in the project's own Docker container `contract-review-postgres` on `127.0.0.1:5434`. Verify with:

```bash
uv run python -c "import sys; print(sys.executable, sys.version)"   # .../contract-review-agent/.venv/bin/python 3.13.18
uv run cra db status                                                 # database, chunks, embeddings
```

The evaluation code uses only the Python standard library plus **numpy** (already a Phase 1.1 dependency). It added no runtime dependency.

### 9.2 New dependency: matplotlib (documentation only)

| | |
|---|---|
| What | The standard Python plotting library |
| Why | To draw the result charts in this document as SVG (vector graphics that stay sharp in the PDF) |
| Package | `matplotlib` 3.11.2, in the **`docs` dependency group only**: not installed for the retriever itself |
| Install command | `uv add --group docs matplotlib` (records it in `pyproject.toml` and `uv.lock`) |
| Installed into | `.venv/lib/python3.13/site-packages/matplotlib` |
| Brought in with it | contourpy 1.4.0, cycler 0.12.1, fonttools 4.69.1, kiwisolver 1.5.1, pillow 13.0.0, pyparsing 3.3.4, python-dateutil 4.0.0 (plus numpy, already present) |
| Verify | `uv run --group docs python -c "import matplotlib; print(matplotlib.__version__)"` → `3.11.2` |
| Used in | `scripts/eval_report.py` only |

matplotlib APIs used, and why:

| API | What it does here |
|---|---|
| `matplotlib.use("svg")` | Selects the SVG backend, which writes files and needs no window |
| `plt.rcParams.update({"svg.fonttype": "none", "savefig.bbox": "tight"})` | Keeps text as real text in the SVG (selectable, crisp in the PDF), and crops each figure to its content so no label is cut off |
| `fig, ax = plt.subplots(figsize=(w, h))` | Creates a figure and its plotting area; size in inches |
| `ax.plot(xs, ys, color=, marker=, linestyle=)` | Lines (Recall@K, pool size) |
| `ax.scatter(...)`, `ax.barh(...)` | Dots (per-category plot, forest plot) and horizontal stacked bars (failure outcomes) |
| `ax.annotate(text, xy=, xytext=, arrowprops=)` | Direct labels at line ends, and the baseline → optimized arrows |
| `ax.set_xscale("log")` | Log latency axis: 5 ms and 150 ms on one readable scale |
| `fig.savefig(path)` | Writes the SVG |

The charts follow fixed rules: one y-axis per chart; colours always assigned in the same order A blue, B orange, C aqua, D yellow, random gray; every series also distinguished by marker shape and a direct label, so colour is never the only cue; and every chart has a table with the same numbers.

### 9.3 Data added in this phase

CUAD's official split, from the CUAD GitHub repository:

```bash
curl -L -o data/raw/cuad_official_split/data.zip https://raw.githubusercontent.com/The-Atticus-Project/cuad/main/data.zip
# sha256 f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a; repository commit 67faa0e6…
```

`data/raw/cuad_official_split/provenance.json` records the URL, the commit, the hashes and the three checks from Section 1.6. Like all of `data/raw/`, it is git-ignored.

### 9.4 The `cra eval` commands

| Command | What it does |
|---|---|
| `uv run cra eval split` | Builds `config/eval/cuad_split_v1.json` (official test + seeded dev). If the file exists, it regenerates the split and reports IDENTICAL or DIFFERENT instead of overwriting |
| `uv run cra eval dataset` | Parses CUAD, verifies every chunk's offsets, writes `data/eval/cuad_retrieval_v1/{queries,ground_truth}.jsonl` and `dataset_card.json` |
| `uv run cra eval run CONFIG.toml [...] [--limit N]` | Runs experiments; writes one directory per run under `experiments/retrieval/runs/`; never overwrites unless `--overwrite` |
| `uv run cra eval summary RUN` | The metric table of one run |
| `uv run cra eval table 'runs/E10-*' --system bm25 --metrics recall@5 mrr@10` | One line per run, for sweeps |
| `uv run cra eval compare RUN_A:system RUN_B:system --metrics recall@5 mrr@10` | Paired difference with a bootstrap interval, plus better / worse / same counts |
| `uv run cra eval show RUN QUERY_ID --n 5` | One query: its relevant chunks and each system's top n, with cross-references (`hybrid#3 bm25#8`) |
| `uv run cra eval ann` | HNSW vs exact search check (Section 5.6) |
| `uv run --group docs python scripts/eval_report.py` | All tables and figures in this document |
| `uv run --group docs python scripts/build_docs.py docs/learning/03_….md` | This PDF |

### 9.5 Our important functions

| Function (module) | What it does | Returns |
|---|---|---|
| `parse_entries(data)` (`cuad_labels`) | Validates CUAD records (template, offsets, flags, 41 categories) | `list[CuadAnnotation]` with sorted `AnswerSpan`s |
| `make_split(titles, official_test, seed)` (`splits`) | Contract-level split | `SplitManifest` (with SHA-256) |
| `overlap(a_start, a_end, b_start, b_end)` (`relevance`) | Characters shared by two half-open ranges | `int` |
| `match_spans(chunks, spans)` (`relevance`) | Which chunks overlap / contain each span | `list[SpanMatch]` |
| `build_dataset(...)` (`dataset`) | Queries + ground truth for both settings, with offset verification and the leak check | `(queries, truths, card)` |
| `run_query(service, query, systems, formulation)` (`runner`) | The four ranked lists for one query, with timings | `QueryResult` |
| `run_experiment(config, ...)` (`experiment`) | A whole run: overrides, warm-up, retrieval, then scoring, then records | run directory |
| `recall_at_k`, `reciprocal_rank`, `ndcg_at_k`, ... (`metrics`) | The metrics of Section 3 (pure functions) | `float` |
| `cluster_bootstrap(values, clusters)` (`metrics`) | Mean and 95% interval, resampling contracts | `Interval` |
| `paired_difference(rows_a, rows_b, metric)` (`scoring`) | B − A on shared queries, with interval and win / loss counts | `dict` |
| `random_expectation(name, n, r)` (`scoring`) | Expected metric of a random ranking (exact formula) | `float` |
| `classify(results, truths, system)` (`analysis`) | Hit / below rank 5 / not in list, plus flags | `list[dict]` |
| `ann_check(service, texts, ...)` (`ann`) | ANN recall and plans | `dict` |

### 9.6 Library functions used and what happens inside

- **`random.Random(seed).shuffle(list)`.** Python's Mersenne Twister generator. With a fixed seed and a sorted input list, the shuffle is identical on every machine and Python version that keeps the algorithm. The split's SHA-256 guards against any change.
- **`numpy.random.default_rng(0).multinomial(n, p, size=2000)`.** Draws 2,000 rows of "how many times was each contract picked" in one call. Multiplying these weights by per-contract sums gives all 2,000 bootstrap means in one matrix product, without a Python loop. `np.bincount` computes the per-contract sums; `np.quantile` gives the 2.5% and 97.5% points.
- **PostgreSQL session settings, set per transaction by Phase 1.1 code:** `SET LOCAL hnsw.ef_search = 100` (HNSW candidate-list size), `SET LOCAL hnsw.iterative_scan = relaxed_order` (keep scanning when a filter removes rows), and for exact search `SET LOCAL enable_indexscan = off` (forbids the HNSW index scan, so distances are computed for every row). `EXPLAIN (ANALYZE, BUFFERS, COSTS OFF)` runs the query and reports the plan actually used, which is how Section 5.6 knows HNSW was or was not used.
- **Timing (`time.perf_counter`).** Monotonic wall-clock time. GPU work on Apple's MPS backend is asynchronous, but sentence-transformers returns results to the CPU (numpy) before the call returns, so the measured time includes the GPU work.
- **What is not observable.** We see the cross-encoder's inputs and output scores, not *why* it prefers one chunk. Explanations in Sections 4.3 and 6.9 are hypotheses supported by measurements (the E01 experiment), not inspections of the model's internals.

### 9.7 Evaluation parameters

| Parameter | Value | Where | Why |
|---|---|---|---|
| Split seed | 20261217 | `splits.DEFAULT_SEED` | Fixed and recorded; the date of the phase |
| Dev size | 102 contracts | `splits.DEV_SIZE` | Same as test |
| Relevance rule | overlap ≥ 1 character | `relevance.RELEVANCE_RULE` | Section 2.5 |
| Leak-check length | answers of ≥ 20 characters | `assert_no_answer_text_in_queries` | Short answers ("Delaware") may legitimately appear in a query |
| Bootstrap | 2,000 resamples, seed 0, 95%, by contract | `metrics.cluster_bootstrap` | Section 3.5 |
| Warm-up | 10 queries (contract), 3 (corpus) | experiment files | Excludes model and cache start-up from warm latency |
| Cutoffs | K = 1, 3, 5, 10; MRR@10; nDCG@5 and @10 | `scoring.CONTRACT_METRICS` | Section 3 |
| Primary / guard metrics | Recall@5 / MRR@10, nDCG@5 | `scoring.PRIMARY_METRIC`, `GUARD_METRICS` | Section 3.7 |

## 10. Common mistakes and how this phase avoided them

| Mistake | What goes wrong | What we did |
|---|---|---|
| Tuning on the test set | Reported scores are optimistic | Dev for all decisions; test run once; decisions checked against rules |
| Splitting by question instead of by contract | The same contract's style leaks into tuning and testing | Every contract is in exactly one split |
| Treating 1,372 queries as independent | Intervals far too narrow, "significant" noise | Bootstrap by contract; paired differences |
| Keeping the best of many variants | Winner's curse: the max of 20 noisy numbers looks like a gain | Significance rule; the default kept when unclear (E10, E30–E32) |
| Answer text in the query, or a filter built from labels | Perfect but meaningless scores | Separate files, typed inputs, scoring last, an automated leak check |
| Silent fallback in configuration | An experiment measures something other than intended | `stopwords` now raises an error for unknown values (it used to mean "none") |
| Comparing latency across runs naively | Machine noise mistaken for effects | Latencies compared within runs, or with a mechanism (pair counts) |
| Overwriting results | Baselines lost; history rewritten | Runs refuse existing directories; rejected runs kept |
| Unmatched annotations silently dropped | Inflated scores | Unmatched spans and non-evaluable queries recorded and counted |
| Comparing recall across chunkers | Different units of "relevant" | SpanRecall@K reported; chunker fingerprint recorded |
| Recall@30 for a system that returns 20 items | Metric capped by list length | Flagged in the corpus tables (D's pool) |
| Assuming the most complex system is best | The cross-encoder was worst in the baseline | All four measured on identical inputs |

## 11. Revision notes and next steps

**Ten things to remember.**

1. CUAD: 510 SEC contracts, 41 clause categories, answers = character spans; 6,702 present (contract, category) pairs, 13,823 spans.
2. Ground truth = chunks overlapping an expert span by ≥ 1 character (binary). 98.5% of spans lie inside one chunk.
3. Split by contract: test = CUAD's official 102; dev = 102 seeded from the rest; 306 reserved.
4. Queries never contain answers; ground truth is read only after retrieval.
5. Recall@5 is primary (the generator's ceiling); MRR@10 and nDCG@5 guard the ordering.
6. Intervals come from a contract-cluster bootstrap; changes are judged with paired differences.
7. Baseline surprise: the cross-encoder was *worse* than hybrid with CUAD's verbatim templated question.
8. The fix: query = "category. description". On test, D's Recall@5 rose from 0.538 to 0.685; every system improved.
9. Most tuning knobs (BM25 k1/b, stopwords, RRF k/weights/depth) did nothing significant. Defaults kept; pool 30 → 20 for latency.
10. Remaining errors: date confusions, Parties/Document Name (structural), ranking misses; the cross-encoder helps big categories and hurts many small ones.

**Recommended next steps** (future work, none implemented in this phase):

- **Category-aware reranking**, validated on the 306 reserved contracts: use the cross-encoder only where it helps, or fall back to C's order when the cross-encoder's best score is very low (Section 6.9, example 2).
- **Structural retrieval for Parties, Document Name and dates**: always include the preamble chunk, and have the Stage 2 generator decide.
- **Chunking experiment** in a separate database, judged by SpanRecall@K at an equal token budget (Section 5.9).
- **A legal-domain cross-encoder** (or one fine-tuned on the 306 training contracts): only if it beats MiniLM on dev at acceptable latency.
- **Stage 2 inputs from this phase:** the top-k cost/quality curve (Recall@5 0.685, Recall@10 0.776 on test) is the starting point for the RAG-vs-long-context benchmark.

## 12. Reproducibility record

### 12.1 What identifies each run

Every run directory contains `run.json` with: the experiment file and its overrides; **all** effective settings (chunking, BM25, embedding model and revision, dense/HNSW, RRF, cross-encoder model and revision, candidates); dataset file hashes; split hash and seed; relevance rule; corpus fingerprint; chunker fingerprint; the BM25 index manifest; the code fingerprint; package versions; hardware; devices; start time, wall time, model load times, cold first query and stage latencies. Raw results are in `retrieval.jsonl.gz` (every ranked list with scores, ids only, no contract text) and `metrics_per_query.csv` (every metric for every query and system).

| Item | Value (final test runs E90, E91, E95, E96) |
|---|---|
| Git commit | none: the repository has no commits yet, as instructed. Code identified by `code_sha256` = `22f22dce116b606c…` (SHA-256 over `src/`, `config/`, `pyproject.toml`, `uv.lock`) |
| Split | `cuad-split-v1`, seed 20261217, SHA-256 `d0b5945000…` |
| Dataset | `cuad-retrieval-v1`; queries `dc7a1e29…`, ground truth `a3d42340…` |
| Corpus | 510 documents, 34,264 chunks, fingerprint `34264:63798ca4…`, chunker `ff2e4ee0e7f9` (max 400 tokens, overlap 50, min 12) |
| BM25 | bm25s 0.3.17, Lucene, k1 = 1.2, b = 0.75, stopwords `en`, Snowball English stemmer, vocabulary 23,701 |
| Embedding | `BAAI/bge-base-en-v1.5` @ `a5beb1e3…`, 768-d, normalized, query instruction on |
| Dense index | pgvector 0.8.1 HNSW, m = 16, ef_construction = 64, ef_search = 100, iterative scan `relaxed_order`, cosine |
| Fusion | RRF k = 60, weights 1 / 1, depth 50 / 50 |
| Cross-encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` @ `233902d2…`, max length 512, batch 16; candidates 30 (E90, E95) / 20 (E91, E96) |
| Software | Python 3.13.18, torch 2.15.0, transformers 5.27.1, sentence-transformers 6.3.0, numpy 2.5.5, psycopg 3.3.10, PostgreSQL 17.8 |
| Hardware | Apple M4 (10 cores), 17.2 GB reported, models on MPS |
| Wall time | E90 229 s, E91 193 s, E95 18 s, E96 16 s |

After the final runs, the code changed only in the ANN diagnostic (`ann.py`, `cli.py`: the filtered scope), CLI help text, the `docs` dependency group and the report script. None of these touches retrieval or scoring. The code fingerprint of later runs will therefore differ from `22f22dce…`.

### 12.2 How to reproduce everything

```bash
uv run cra eval split                                  # regenerates the split and checks it is IDENTICAL to the committed one
uv run cra eval dataset                                # rebuilds data/eval/cuad_retrieval_v1 (checks every chunk offset)
uv run cra eval run experiments/retrieval/configs/E00_baseline_dev.toml   # ... one file per experiment, E00 to E96
uv run cra eval ann                                    # E97
uv run --group docs python scripts/eval_report.py      # tables, figures, report.json
uv run --group docs python scripts/build_docs.py docs/learning/03_Retriever_Evaluation_and_Optimization.md
HF_HUB_OFFLINE=1 uv run pytest                         # all tests
```

Existing run directories are never overwritten. To re-run one, move its directory first, or pass `--overwrite` deliberately. Ranked lists should reproduce for the same index: separate runs produced identical dense lists (E01 vs E21), and the runner matched `cra search` exactly in the integration test. In principle, GPU floating-point differences could reorder near-ties. Latencies will differ slightly.

### 12.3 Appendix: Recall@5 per category (test, optimized configuration)

{{include experiments/retrieval/report/tables/test_per_category.md}}

<p class="caption">Bold = best system for that category (ties go to the first in the order A, B, C, D). "Queries" = test queries of that category.</p>
