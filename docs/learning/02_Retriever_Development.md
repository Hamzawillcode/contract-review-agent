# 02 — Retriever Development

<div class="title-page" markdown="1">

<p class="subtitle">Learning and Revision Notes · Phase 1.1 · Contract Review Agent</p>

| | |
|---|---|
| Phase | 1.1, Stage 1 (component development) |
| Date | 2026-12-16 |
| Code | `src/contract_review/` (Python package), command-line tool `cra` |
| Data | CUAD v1: 510 contracts → 34,264 chunks |
| Keyword retrieval | BM25 (bm25s 0.3.17, Lucene variant) |
| Dense retrieval | `BAAI/bge-base-en-v1.5` (768-d) in PostgreSQL 17.8 + pgvector 0.8.1 (HNSW, cosine) |
| Fusion and reranking | Reciprocal Rank Fusion (k = 60) → `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Scope | Implementation and functional tests only. Retrieval quality is measured in Phase 1.2. |

</div>

<div class="toc-page" markdown="1">

[TOC]

</div>

## 0. Scope of this phase

**What Phase 1.1 built.** An independently usable retriever for commercial contracts. It ingests documents, splits them into clause-aware chunks, indexes the chunks for keyword search (BM25) and semantic search (pgvector), combines both rankings with Reciprocal Rank Fusion, and re-scores the best candidates with a cross-encoder. Every stage can be run on its own from the command line.

**What it did not do.** It built no generator and no RAG pipeline, and it measured no retrieval quality. Recall@K, MRR, nDCG and the comparison of methods belong to Phase 1.2. This document therefore never claims that one method is "better": it explains how each method works and why it was built the way it was.

**Decisions made without your input.** Please confirm or change these (they are also recorded in `PHASE_STATUS.md`):

| Decision | What was done | Why |
|---|---|---|
| Phase 1.0 evaluation strategy | No such document exists in the repo or the chat, so Phase 1.1 went ahead without it | The retriever exposes every rank, score and CUAD-aligned offset, so any Phase 1.2 design can use it |
| Embedding model | Local `BAAI/bge-base-en-v1.5`, not a Gemini embedding API | No API key or cost, runs on the Apple GPU, 768 dimensions fit pgvector's HNSW limit of 2,000, and the weights are pinned |
| CUAD v1 | Downloaded from Zenodo record 4595826 and checked against its MD5 | You asked for this directly |

**How to read this document.** Sections 1–19 follow the order of the Phase 1.1 brief. Every code snippet is copied from the actual implementation. Every number was produced by running the code on this machine (Apple M4, 16 GB, macOS).

## 1. Retrieval fundamentals

### 1.1 The job of a retriever

A lawyer asks: *"Can the distributor terminate this agreement for convenience?"* The contract is 54,000 characters long, and the corpus holds 510 contracts. The retriever's job is to return the **few passages** that answer the question, together with their **exact location** (document, character offsets, heading path), so that later phases can:

- extract the 41 CUAD clause types from the right passages;
- verify quotations by checking them character by character against the source;
- draft redlines that point to the exact clause.

| Term | Meaning in this project |
|---|---|
| Document | One contract (e.g. a CUAD contract or a PDF you ingest) |
| Chunk | A clause-sized piece of a document, the unit that is retrieved |
| Corpus | All chunks of all documents (34,264 chunks for CUAD) |
| Index | A data structure that finds matching chunks without reading all of them (the BM25 sparse matrix; the HNSW graph) |
| Query | The text being searched for (a question or a clause description) |
| Score | A number a method gives to a (query, chunk) pair. **Each method has its own scale.** |
| Rank | The position in one method's result list (1 = best) |
| Top-K | The K best-ranked chunks that are returned |
| Candidates | Chunks passed from a cheap stage to an expensive stage |

### 1.2 Two ways to match text

| | Lexical (sparse): BM25 | Semantic (dense): embeddings |
|---|---|---|
| Represents text as | Counts of the words it contains | A 768-number vector of its meaning |
| Matches | The same words (after stemming) | Similar meaning, even with different words |
| Contract strength | Defined terms ("Licensed Products"), exact phrases ("most favored nation"), names, numbers | Paraphrases: *"end the agreement early without cause"* vs *"terminate for convenience"* |
| Contract weakness | Misses synonyms; "assign" vs "transfer" | Can blur exact terms and numbers; a "Non-Compete" can look similar to "Exclusivity" |
| Cost per query | Milliseconds, no GPU | One neural forward pass for the query plus an index search |

Neither weakness is solved by this phase. Phase 1.1 builds both methods and a way to combine them. Phase 1.2 measures what each one actually retrieves.

### 1.3 The retrieval cascade

```mermaid
flowchart LR
    Q["Query"] --> B["BM25<br/>all 34,264 chunks<br/>top 50"]
    Q --> D["Dense (pgvector)<br/>all 34,264 chunks<br/>top 50"]
    B --> F["RRF fusion<br/>union of both lists<br/>(up to 100 chunks)"]
    D --> F
    F --> R["Cross-encoder<br/>re-scores 30 candidates"]
    R --> O["Top 5 chunks<br/>+ every stage's rank and score"]
```

The cheap methods scan the whole corpus and aim not to miss anything (recall). The expensive cross-encoder reads only 30 candidates and orders them precisely (precision). This is called a **retrieve-then-rerank cascade**. Every number above is a configurable parameter (Section 13).

### 1.4 Scores are not comparable across methods

| Field in `RetrievalHit` | Meaning | Range |
|---|---|---|
| `bm25_score` | Raw BM25 score | 0 to unbounded; depends on the query and the corpus |
| `dense_score` | Cosine similarity = 1 − pgvector cosine distance | −1 to 1 (0.53 to 0.72 in the traces shown in this document) |
| `rrf_score` | Reciprocal Rank Fusion score | 0 to 2/61 ≈ 0.0328 with two lists and k = 60 |
| `rerank_score` | Cross-encoder logit | Unbounded; higher means more relevant |

A BM25 score of 14.2 and a cosine of 0.83 cannot be added. This is why fusion uses **ranks** (Section 8), and why every stage writes to its own fields and never overwrites another stage's.

## 2. Document ingestion and preprocessing

### 2.1 Inputs

| Source | Loader | Pages? | Notes |
|---|---|---|---|
| CUAD v1 (`CUAD_v1.json`) | `ingestion/cuad.py` | No | Text = the JSON `context` string, **unmodified** |
| `.txt` files | `ingestion/loaders.py::load_txt` | No | UTF-8 (with or without BOM); falls back to Windows-1252 with a warning |
| `.pdf` files | `ingestion/loaders.py::load_pdf` | Yes | pypdf extracts text page by page |

**Why CUAD's JSON and not its `.txt` files?** CUAD labels are SQuAD-style answers: `{"text": "...", "answer_start": 10234}`. The offset `answer_start` counts characters in the JSON `context` string. If we used any other text (even one that differs by a single character) the offsets would no longer line up, and Phase 1.2 could not check whether a retrieved chunk contains a labelled answer. We checked that 509 of the 510 `.txt` files are identical to the JSON context; the remaining one only has its file name in a different Unicode form.

**Labels are not ingested.** `cuad_document()` copies only the title into the metadata. The 41-category answers stay out of the index, so the Phase 1.2 evaluation cannot leak into retrieval.

### 2.2 What CUAD looks like (measured in this phase)

| Property | Value |
|---|---|
| Contracts | 510 |
| Labelled answer spans | 13,823 (all offsets verified to point at the answer text) |
| Questions (41 per contract) | 20,910, of which 67.9% have no answer in that contract |
| Characters per contract | median 33,143; maximum 338,211; total 26.8 million |
| Page breaks (form feeds) | None, so CUAD documents carry no page numbers |
| EDGAR noise | 3,324 `Source: …` filing lines and 4,364 page-number lines |

### 2.3 The `Document` record

```python
@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    text: str
    source: str  # "cuad" | "file"
    source_format: str  # "cuad-json" | "txt" | "pdf"
    source_path: str | None = None
    pages: tuple[PageSpan, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
```

`document_id` is a stable ASCII slug built by `make_document_id`. It normalises Unicode to ASCII (NFKD), lowercases, replaces other characters with `-`, and, when the name is longer than 80 characters, cuts it and appends 8 hex digits of a SHA-1 hash so that ids stay unique. Example: `cuad-limeenergyco-09-09-1999-ex-10-distributor-agreement`.

### 2.4 PDF text and page spans

pypdf returns one string per page. We join the pages with a fixed separator and record where each page starts and ends, so any character offset can be mapped back to a page number:

```python
    # Join pages and remember where each page starts and ends inside the joined text.
    parts: list[str] = []
    spans: list[PageSpan] = []
    cursor = 0
    for number, page_text in enumerate(page_texts, start=1):
        if parts:
            parts.append(PAGE_SEPARATOR)
            cursor += len(PAGE_SEPARATOR)
        parts.append(page_text)
        spans.append(PageSpan(page_number=number, char_start=cursor, char_end=cursor + len(page_text)))
        cursor += len(page_text)
```

A chunk's `page_start` and `page_end` are then `document.page_at(chunk.char_start)` and `document.page_at(chunk.char_end - 1)`.

### 2.5 Failure handling

Every failure raises a subclass of `DocumentError` with a machine-readable `reason`. The ingestion pipeline catches it **per document**, records it in the report and moves on, so one bad file never stops a batch.

| Exception | `reason` | Example |
|---|---|---|
| `DocumentNotFoundError` | `not_found` | The path does not exist |
| `UnsupportedFormatError` | `unsupported_format` | A `.docx` file |
| `EmptyDocumentError` | `empty` | 0 bytes, only whitespace, a PDF with 0 pages |
| `CorruptedDocumentError` | `corrupted` | A broken PDF, binary data in a `.txt`, a PDF with a real password |
| `NoExtractableTextError` | `no_extractable_text` | A scanned PDF with no text layer (OCR is out of scope) |

A PDF where only **some** pages have no text is kept, with a warning that lists those pages.

### 2.6 Preprocessing: two texts per chunk

The raw text is **never changed**. Every chunk stores two strings:

| Field | Content | Used by |
|---|---|---|
| `text` | `document.text[char_start:char_end]`, exactly | Quotation and citation (later phases) |
| `index_text` | Heading path + cleaned body | BM25, the embedding model and the cross-encoder |

Cleaning (`chunking/text_utils.py::IndexTextCleaner`) removes only lines that carry no contract meaning:

- EDGAR filing lines such as `Source: ACME CORP, 10-K, 3/1/2019`;
- page-number lines such as `4`, `- 6 -`, `Page 3 of 12`;
- running headers or footers: short lines (80 characters or fewer) that repeat 3 or more times in the document, ignoring a trailing page number;
- filler runs such as `__________` or `..........`, which are shortened to three characters.

Why clean at all? These lines add meaningless tokens: they dilute BM25 statistics and the embedding, and they use up the 512-token model limit. The noise spans are found once per document, so the same rules apply to every chunk.

## 3. Clause-aware chunking

### 3.1 Why not fixed-size windows?

A fixed 500-character window cuts wherever the count ends:

> …payment is due within thirty days. **[cut]** 5.2 Termination for Convenience. Either party may terminate this Agreement upon ninety days' written notice **[cut]** to the other party. 5.3 Effect of…

One window holds the end of the payment clause plus half of 5.2. The next holds the rest of 5.2 plus the start of 5.3. Neither contains the whole termination right. Lawyers and CUAD's labels both think in **clauses**, so the chunker cuts at clause boundaries and records each clause's heading path.

### 3.2 The five steps

```mermaid
flowchart TD
    A["1. Find boundaries<br/>EXHIBIT · ARTICLE · Section · 5.2 · HEADINGS"] --> B["2. Units + heading paths<br/>ARTICLE 5 TERMINATION > 5.2 Notice"]
    B --> C["3. Merge<br/>heading-only units and tiny fragments"]
    C --> D["4. Split oversized units<br/>paragraph → (a)/(i) → sentence → ; → word"]
    D --> E["5. Emit chunks<br/>exact offsets · pages · index text · token count"]
```

### 3.3 Step 1: finding boundaries

| Kind | Example | Level | Priority | Where it is accepted |
|---|---|---|---|---|
| `exhibit` | `EXHIBIT A`, `SCHEDULE 2` | 0 | 0 | Line start (not in the first 300 characters, where `EXHIBIT 10.6` labels the SEC filing itself) |
| `article` | `ARTICLE V`, `Article 12` | 1 | 1 | Line start; run-on (see below) |
| `section` | `Section 6.1`, `SECTION 2` | depth of number | 2 | Line start; after 2+ spaces; run-on |
| `decimal` | `5.`, `5.2`, `2.2.2.` | depth of number | 3 | Line start; after 2+ spaces; run-on |
| `heading` | `TERM AND TERMINATION` (whole line in capitals, up to 8 words) | 1 | 4 | Whole line |

When two patterns match at the same position, the lower priority number wins. Three positions are accepted:

1. **Line start** (after indentation).
2. **Mid-line after 2 or more spaces.** Many CUAD texts put a whole page on one line: `2. DISTRIBUTORSHIP     2.1. Appointment…`.
3. **Run-on, after one space**: `…to perfect such rights. 2. Compensation. 2.1 Responsibility for Wages…` This layout is common: a first scan with a strict pattern found at least 5 such markers in 89 of the 510 contracts. But a single space before a number is also how amounts (`U.S. 2.5 Million`), inline lists (`the following: 1. The…`) and cross-references (`see Section 4.2 The…`) appear. So a run-on marker must pass two checks.

**Check 1: it must continue the numbering.**

```python
def _continues_numbering(previous: tuple[int, ...] | None, number: tuple[int, ...]) -> bool:
    """Is `number` a plausible next clause number after `previous`?

    Accepts the first child (3 -> 3.1), the next sibling (3.4 -> 3.5) and the
    next sibling of an ancestor, optionally with its first child (3.7 -> 4 or 4.1).
    One skipped number is tolerated (3.4 -> 3.6, 3 -> 3.2), so a single marker the
    patterns missed does not block every later marker of that section.
    """
    previous = previous or (0,)
    for step in (1, 2):
        if number == previous + (step,):
            return True
        for depth in range(len(previous)):
            sibling = previous[:depth] + (previous[depth] + step,)
            if number in (sibling, sibling + (1,)):
                return True
    return False
```

| Previous marker | Candidate | Accepted? | Why |
|---|---|---|---|
| 3.4 | 3.5 | Yes | Next sibling |
| 3.4 | 3.4.1 | Yes | First child |
| 3.4 | 4 or 4.1 | Yes | Next sibling of the parent (with its first child) |
| 3.4 | 3.6 | Yes | One missed marker is tolerated |
| 3.4 | 3.7 | No | Too big a jump |
| 3.4 | 2.5 (`U.S. 2.5 Million`) | No | Goes backwards |
| 5.2 | 1 (`the following: 1. The…`) | No | Restarts the numbering |

Markers found at line starts always update "previous". `ARTICLE V` counts as 5, so `Section 5.1` that follows continues it.

**Check 2: what comes before it.** Sentence punctuation (`. ; : ! ? ) ] "`) or an upper-case letter (`2. GENERAL, SCOPE 2.1 During…`) is enough. A lower-case letter is accepted only when the text since the previous marker is a short Title Case heading: `1. Grant of Rights 1.1 Subject to…`. A cross-reference inside a sentence (`…pursuant to Section 4.2 The…`) fails this check, because the text before it is a long sentence, not a heading.

**Effect on real contracts.** Before the run-on rule, `ABILITYINC_…SERVICES AGREEMENT` produced 5 boundaries, and its force-majeure clause sat under the path "2.4 No Right of Setoff". With the rule it produces 38, for example `3. Termination > 3.4 Insolvency`. Across CUAD, 4,847 of the 33,825 boundaries come from the run-on rule. A random sample of 30 accepted run-on markers showed no amounts or inline lists.

**Titles.** After a marker, `_title_from_rest` looks for a title in this order:

- a short heading line: `1. ESTABLISHMENT OF DISTRIBUTORSHIP`;
- a run-in title ending in a period: `1.3 Term. The term…` gives "Term";
- a leading run of capitals: `1. DEFINITIONS The following…` gives "DEFINITIONS";
- for ARTICLE and SECTION markers, an ALL-CAPS title on the next line.

### 3.4 Step 2: heading paths with a level stack

```python
    @staticmethod
    def _assign_paths(units: list[_Unit]) -> None:
        stack: list[tuple[int, str]] = []
        for unit in units:
            if unit.kind in {"preamble", "unstructured"}:
                unit.ancestors, unit.path = "", unit.label
                continue
            while stack and stack[-1][0] >= unit.level:
                stack.pop()
            unit.ancestors = " > ".join(label for _, label in stack)
            stack.append((unit.level, unit.label))
            unit.path = " > ".join(label for _, label in stack)
```

Walking through `ARTICLE VIII MISCELLANEOUS` (level 1), `Section 8.1 Notices` (level 2), `Section 8.2 Expenses` (level 2):

| Unit | Stack before | Popped | Path |
|---|---|---|---|
| ARTICLE VIII MISCELLANEOUS | [] | — | `ARTICLE VIII MISCELLANEOUS` |
| Section 8.1 Notices | [ART VIII] | — | `ARTICLE VIII MISCELLANEOUS > Section 8.1 Notices` |
| Section 8.2 Expenses | [ART VIII, 8.1] | 8.1 (same level) | `ARTICLE VIII MISCELLANEOUS > Section 8.2 Expenses` |

Text before the first boundary becomes a `preamble` unit (parties, recitals). A document with no boundaries at all becomes a single `unstructured` unit, which is then split by size. This happens for 24 CUAD contracts (amendments, schedules, very short agreements).

### 3.5 Step 3: merging

- A **heading-only** unit (`ARTICLE 5 TERMINATION` followed directly by `5.1`) is not emitted alone. It is carried forward and becomes the first line of the next unit's chunk.
- A **tiny** unit (fewer than `min_tokens` = 12 tokens) is merged into the previous unit if both share the same parent heading and the result still fits `max_tokens`. If there is no such previous unit, it is merged into the next one.

The threshold is deliberately low. `This Agreement is governed by the laws of Delaware.` is a complete clause of about 12 tokens and must stay a chunk of its own.

### 3.6 Step 4: splitting long clauses, with overlap inside the clause only

A unit longer than `max_tokens` is split at the most natural boundary that makes the pieces fit. The levels are tried in order: paragraph break → `(a)`/`(i)` sub-item → sentence end → semicolon → whitespace → hard character cut (the last resort). The pieces are then packed greedily:

```python
    def _pack(self, segments: list[_Segment], budget_first: int, budget_later: int) -> list[list[int]]:
        """Greedily pack segments into pieces; each new piece re-uses the previous piece's
        trailing segments (up to overlap_tokens) so context carries across the split."""
        overlap = self.settings.overlap_tokens
        pieces: list[list[int]] = []
        current: list[int] = []
        current_tokens = 0
        budget = budget_first
        index = 0
        while index < len(segments):
            segment = segments[index]
            if current and current_tokens + segment.tokens > budget:
                pieces.append(current)
                carried: list[int] = []
                carried_tokens = 0
                for previous in reversed(current):
                    if carried_tokens + segments[previous].tokens > overlap:
                        break
                    carried.insert(0, previous)
                    carried_tokens += segments[previous].tokens
                budget = budget_later
                while carried and carried_tokens + segment.tokens > budget:  # always make progress
                    carried_tokens -= segments[carried.pop(0)].tokens
                current, current_tokens = carried, carried_tokens
                continue
            current.append(index)
            current_tokens += segment.tokens
            index += 1
        if current:
            pieces.append(current)
        return pieces
```

- **Overlap.** Each new piece starts with the last whole segments (sentences, say) of the previous piece, up to 50 tokens, so a sentence near the cut keeps its context. Overlap is never applied **across** clause boundaries: 5.2 never contains the end of 5.1.
- **Heading repetition.** Parts 2, 3, … of a split clause do not contain its heading line, so their `index_text` starts with the full heading path, for example `9. CONFIDENTIALITY`. Each part therefore makes sense on its own. The token budget for later parts reserves room for that header.
- Split pieces get `chunk_type = clause_part` and `metadata.part/parts` (for example 2/3).

### 3.7 Step 5: emitting chunks

Each piece becomes a `Chunk`:

- `chunk_id = <document_id>#c0007`;
- exact `char_start/char_end` (leading and trailing whitespace trimmed);
- `page_start/page_end`;
- `heading_path`;
- `chunk_type` (`clause`, `clause_part`, `preamble` or `unstructured`);
- `index_text = header + "\n" + cleaned body`;
- `token_count`, measured with the **embedding model's own tokenizer** (WordPiece). That tokenizer, not word count, is what the 512-token limit is measured in.

### 3.8 Parameters and their rationale

| Setting | Value | Rationale |
|---|---|---|
| `max_tokens` | 400 | Both models read at most 512 tokens. The cross-encoder must fit **query + chunk**: 512 − 400 = 112 tokens left for the query and the special tokens `[CLS] [SEP] [SEP]`, so no chunk text is cut off silently. |
| `overlap_tokens` | 50 | About 12% of a chunk, roughly one to two sentences of context across a split; used only inside one clause |
| `min_tokens` | 12 | Merges headings and fragments but keeps one-sentence clauses |
| `token_counter` | `embedding_model` | Counts in the unit the limit is defined in (`whitespace` exists for fast unit tests) |
| `include_heading_in_index_text` | true | Search sees "8. TERM AND TERMINATION > 8.4 TERMINATION FOR BANKRUPTCY" even when the body never says "termination" |

These are documented starting points, **not tuned values**. Tuning them against CUAD labels is Phase 1.2's job. `chunker.fingerprint` (a hash of the version, the settings and the tokenizer) is stored with every document, so changing any of them re-chunks the documents on the next ingest.

### 3.9 What the chunker produced on all 510 CUAD contracts

These figures check that the chunker works. They say nothing about retrieval quality.

| Check | Result |
|---|---|
| Chunks | 34,264 (median 42 per contract, maximum 554) |
| Tokens per chunk | min 2 · 5th percentile 26 · median 123 · 95th percentile 384 · **max 400** |
| Chunks over `max_tokens` | **0** |
| Chunks where `document.text[char_start:char_end] != chunk.text` | **0** |
| Chunk types | clause 25,237 · clause_part 8,351 · preamble 579 · unstructured 97 |
| Boundaries by kind | decimal 29,250 · section 1,793 · article 1,102 · heading 968 · exhibit 712 |
| Contracts with no detected structure | 24 (fall back to `unstructured` size-based chunks) |
| Time | about 13 s for all 510 contracts |


## 4. BM25 and its working

### 4.1 Intuition

A chunk is a good keyword match when it contains the query's words, **especially rare ones**, several times, without being padded with other text. In CUAD, "the" and "agreement" appear in almost every chunk and say nothing, while "convenience" or "non-solicitation" are rare and very informative. BM25 turns these three ideas into a formula: rare terms count more, repetition helps only up to a point, and long chunks are penalised.

### 4.2 The formula (Lucene variant, what our code runs)

For a query \( q \) with terms \( t \), the score of chunk \( d \) is

$$\mathrm{score}(q, d) = \sum_{t \in q} \mathrm{IDF}(t) \cdot \frac{f(t,d)}{f(t,d) + k_1 \left(1 - b + b \cdot \frac{|d|}{\mathrm{avgdl}}\right)}$$

$$\mathrm{IDF}(t) = \ln\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)$$

| Symbol | Meaning | Our value |
|---|---|---|
| \( f(t,d) \) | How often term \( t \) occurs in chunk \( d \) (after analysis) | — |
| \( \lvert d \rvert \) | Length of chunk \( d \) in analysed tokens | — |
| avgdl | Average chunk length in the corpus | 77.41 tokens |
| \( N \) | Number of chunks | 34,264 |
| \( n_t \) | Number of chunks that contain \( t \) | — |
| \( k_1 \) | Term-frequency saturation: how quickly repeating a word stops adding score | 1.2 |
| \( b \) | Length normalisation: 0 = ignore length, 1 = full normalisation | 0.75 |

- **IDF** is large for rare terms and close to 0 for terms in almost every chunk. The `1 +` inside the logarithm keeps it positive even for a term that appears in more than half the chunks; the original Robertson formula can go negative there.
- **Saturation.** The fraction \( f/(f + K) \) grows with \( f \) but can never exceed 1. A chunk that says "terminate" 10 times scores only a little higher than one that says it 3 times.
- **Length.** A long chunk has a larger \( K = k_1(1 - b + b\,|d|/\mathrm{avgdl}) \), so each occurrence counts for less. A 300-token boilerplate clause does not win just because it is long.
- This "Lucene" variant has no \( (k_1 + 1) \) factor in the numerator. That factor scales every score by the same constant, so the ranking is unchanged. bm25s offers five variants; `method = "lucene"` matches Lucene and Elasticsearch.

### 4.3 A worked example (from `tests/test_bm25.py`)

Three chunks, already analysed: d0 = `termin agreement` (2 tokens), d1 = `govern law delawar` (3), d2 = `termin notic termin` (3). So \( N = 3 \) and avgdl = 8/3. Query: `termin`.

- \( n_t = 2 \), so \( \mathrm{IDF} = \ln(1 + 1.5/2.5) = \ln 1.6 = 0.4700 \)
- d0: \( f = 1 \), \( K = 1.2(0.25 + 0.75 \cdot 2/(8/3)) = 0.975 \), score \( = 0.4700 \cdot 1/1.975 = 0.2380 \)
- d2: \( f = 2 \), \( K = 1.2(0.25 + 0.75 \cdot 3/(8/3)) = 1.3125 \), score \( = 0.4700 \cdot 2/3.3125 = 0.2838 \)
- d1: does not contain the term, so its score is 0 and **it is not returned**

The test checks that bm25s returns exactly these numbers (to a relative tolerance of 1e-6), so the library does what the formula says.

### 4.4 The analyzer: what BM25 actually compares

The same `Bm25Analyzer` processes chunks at index time and queries at search time. If the two sides were processed differently, their terms would never match.

```python
    def tokenize(self, text: str) -> list[str]:
        tokens = [t for t in _TOKEN.findall(text.lower()) if t not in self.stopwords]
        return self._stemmer.stemWords(tokens) if self._stemmer else tokens
```

| Step | What happens | Example |
|---|---|---|
| Lowercase | `TERMINATED` → `terminated` | — |
| Tokenise | Regex `\b\w\w+\b`: words of 2 or more letters or digits | `5.2(a)` → nothing (every piece is one character); `ninety-day` → `ninety`, `day` |
| Stopwords | Drops Lucene's 33 English stopwords | `the`, `of`, `be`, `will`, **`no`, `not`** are removed |
| Stem | Snowball English (PyStemmer) | terminate, termination, terminated, terminating → `termin`; any → `ani`; party, parties → `parti` |

Real query analysis printed by `cra search bm25 -v`:

```text
BM25 query terms after analysis: ['termin', 'conveni']
```

Two consequences to remember:

- **Negation is invisible to BM25.** "Licensee shall **not** assign" and "Licensee shall assign" give the same terms. The dense model and the cross-encoder do see "not".
- **Stemming is not lemmatisation.** The forms of "terminate" all meet at `termin`, but the indemnity family splits three ways: indemnify, indemnified → `indemnifi`; indemnification → `indemnif`; indemnity, indemnities → `indemn`. A query for "indemnification" therefore does not match a chunk that only says "indemnify". The same happens to licensee → `license` vs license → `licens`, and competing → `compet` vs competition → `competit`.
- **`will` is a stopword but `shall` is not.** "Supplier will deliver" loses its verb of obligation in BM25; "Supplier shall deliver" keeps it.

### 4.5 How bm25s computes scores so quickly

bm25s uses **eager sparse scoring**. At index time it computes the formula's value for every (term, chunk) pair that actually occurs and stores those values in a sparse matrix in CSC format: for each term, a list of (chunk, score) pairs. For CUAD that is 1,651,602 non-zero entries over 23,700 distinct terms. For example, `termin` occurs in 4,640 chunks, `conveni` in 308 and `illinoi` in 57, so `illinoi` has the highest IDF of the three.

At query time:

1. Map each query term to its term id. A term that is not in the vocabulary is dropped.
2. For each query term, read its slice of the matrix: the chunks that contain it and their precomputed scores.
3. Add the slices into one score array of length 34,264.
4. If a `weight_mask` is given, multiply by it (1.0 keeps a chunk, 0.0 removes it). We use this to restrict a search to one contract.

No formula is evaluated at query time, only additions, which is why a BM25 search over 34,264 chunks took **5–10 ms** in our runs.

Our wrapper (`retrieval/bm25.py::Bm25Index.search`):

```python
    def search(self, query_tokens: list[str], top_k: int, document_ids: Sequence[str] | None = None) -> list[tuple[str, float]]:
        """(chunk_id, raw BM25 score) pairs, best first. Chunks sharing no term with the query
        score exactly 0 and are NOT returned (BM25 has no evidence for them)."""
        if not query_tokens:
            return []
        mask = None
        if document_ids:
            # weight_mask multiplies each chunk's score: 1.0 = keep, 0.0 = exclude.
            mask = np.isin(self.document_ids, list(document_ids)).astype(np.float32)
        scores = self.retriever.get_scores(query_tokens, weight_mask=mask)
        candidates = np.flatnonzero(scores > 0)
        # Stable sort: equal scores keep index order, so results are deterministic.
        best = candidates[np.argsort(-scores[candidates], kind="stable")][:top_k]
        return [(self.chunk_ids[i], float(scores[i])) for i in best]
```

- `if not query_tokens: return []` is needed because bm25s raises `IndexError` on an empty token list. A query made only of stopwords ("the of and") ends up here.
- Zero-score chunks are not returned. BM25 has no evidence for them, and returning them in arbitrary order would mislead the fusion step.

### 4.6 The index on disk and keeping it fresh

`cra index bm25` writes `data/indexes/bm25/`, 19.3 MB in total:

- the bm25s files: `data.csc.index.npy` (the scores, 6.6 MB), `indices.csc.index.npy` (the chunk row of each score, 6.6 MB), `indptr.csc.index.npy` (where each term's slice starts), `vocab.index.json` (term → column) and `params.index.json`;
- our `chunk_ids.json` (5.6 MB): row *i* of the matrix is chunk id *i*, together with its document id for per-contract filtering;
- our `manifest.json`.

| Manifest field | Value | Purpose |
|---|---|---|
| `num_chunks` | 34,264 | Size check |
| `vocabulary_size` | 23,701 | Terms after analysis, plus one empty-string entry that bm25s adds (23,700 real terms) |
| `avg_tokens_per_chunk` | 77.41 | The avgdl used by the formula |
| `bm25` / `analyzer` | lucene, k1 = 1.2, b = 0.75; regex, `en` stopwords, `english` stemmer | Loading refuses an index built with other settings |
| `corpus_fingerprint` | `34264:63798ca4…` | MD5 over every chunk id and the MD5 of its index text |
| `build_seconds` | 1.4 | — |

The BM25 index lives in files and the chunks live in PostgreSQL, so the two can drift apart, for example when a document is re-ingested. `Bm25Retriever.load()` recomputes the fingerprint from the database and raises `StaleIndexError` if it differs. `cra db status` shows `up to date` or `STALE (run cra index bm25)`.

## 5. Embeddings and dense retrieval

### 5.1 What an embedding is

An embedding model maps a text to a fixed-length vector so that texts with similar meaning get vectors pointing in similar directions. Our model maps every chunk and every query to **768 numbers**. Similarity is then geometry:

$$\cos(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\lVert \mathbf{q} \rVert \, \lVert \mathbf{d} \rVert} \qquad \text{and for unit vectors} \qquad \cos(\mathbf{q}, \mathbf{d}) = \mathbf{q} \cdot \mathbf{d}$$

This is a **bi-encoder**: the query and the chunk are encoded *separately*. All 34,264 chunk vectors are computed once at ingestion time, so a search needs only **one** model call, for the query.

### 5.2 The model: `BAAI/bge-base-en-v1.5`

| Property | Value (read from the model's config files) |
|---|---|
| Architecture | BERT encoder: 12 layers, hidden size 768, 12 attention heads |
| Vocabulary | 30,522 WordPiece tokens, lowercased |
| Max input | 512 tokens; longer inputs are cut off silently |
| Pipeline | Transformer → **CLS pooling** (the `[CLS]` token's output vector) → **Normalize** (length 1) |
| Output | 768-d unit vectors |
| Similarity | Cosine |
| Pinned revision | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` (438 MB `model.safetensors`) |

**Why this model (decision taken in this phase; please confirm).**

- It runs locally on the Apple GPU (MPS), with no API key, no cost per call and no contract text sent anywhere.
- 768 dimensions are under pgvector's HNSW limit of 2,000 dimensions for the `vector` type.
- It is a widely used English retrieval model with documented usage.
- Pinning the revision makes runs reproducible.

What this phase did **not** establish is how well it retrieves CUAD clauses. That is a Phase 1.2 measurement, and the model can be swapped (Section 17).

### 5.3 The query instruction

BGE models were trained so that a short **query** is prefixed with an instruction while **passages** are not:

```toml
query_prefix = "Represent this sentence for searching relevant passages: "
document_prefix = ""
```

The model's own sentence-transformers config ships with **no** prompts, so nothing would be added automatically. We pass the prefix explicitly, and only to queries:

```python
    def embed_query(self, query: str) -> np.ndarray:
        """Shape (dimension,). The BGE instruction is prepended via `prompt=`."""
        if not query.strip():
            raise ValueError("query is empty")
        vector = self.model.encode(
            [query],
            prompt=self.settings.query_prefix or None,
            normalize_embeddings=self.settings.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return vector.astype(np.float32, copy=False)
```

`tests/test_models.py` checks that the query vector differs from the same text embedded as a document, and that it equals the document embedding of `prefix + query`. So the prefix is really applied, and applied in one place only.

### 5.4 What happens inside `SentenceTransformer.encode()`

1. **Order by length.** Inputs are sorted by character length, longest first, so that each batch contains texts of similar length, which reduces padding. The original order is restored at the end.
2. **Batching.** `batch_size` = 32 texts per forward pass.
3. **Tokenisation.** The prompt string is prepended to each text. WordPiece then splits the text into sub-word ids between `[CLS]` and `[SEP]`, pads them to the longest text in the batch and cuts them at 512. Real example: "Licensee shall indemnify the Licensor" → `[CLS] license ##e shall ind ##em ##ni ##fy the li ##cens ##or [SEP]`.
4. **Forward pass.** 12 transformer layers on the MPS device, inside `torch.inference_mode()`, so no gradient bookkeeping.
5. **Pooling and normalisation.** Keep the `[CLS]` vector and divide it by its length.
6. **Return** a numpy `float32` array of shape (n, 768).

On this machine, ingestion embedded about **49 chunks per second**, roughly 12 minutes for all 34,264 chunks. That rate was measured while other work was running, so it is an observation, not a benchmark. A dense query took between 105 and 214 ms in the runs shown in this document, including the SQL search.

### 5.5 The same model on both sides

A query vector is only comparable with chunk vectors from **the same model, revision and normalisation**. Comparing vectors from two different models gives numbers that look valid but mean nothing. To prevent that:

- `embed_pending()` stores `Embedder.config_record()` (model, revision, dimension, normalize, prefixes, max_seq_length) in the `index_settings` table the first time it embeds;
- `DenseRetriever.__init__` compares that record with the live config before any search;
- embedding with a different config is refused unless you run `cra embed --all` (clear every vector, then re-embed everything).

```python
def check_consistency(stored: dict | None, live: dict) -> None:
    """Raise if the vectors in the database were made with a different embedding config."""
    if stored is None:
        raise EmbeddingConfigMismatch("No embedding config stored yet; run `cra embed` first.")
    differences = {f: (stored.get(f), live.get(f)) for f in CONSISTENCY_FIELDS if stored.get(f) != live.get(f)}
    if differences:
        details = ", ".join(f"{field}: stored={a!r} live={b!r}" for field, (a, b) in differences.items())
        raise EmbeddingConfigMismatch(
            f"Stored vectors were made with a different embedding config ({details}). "
            "Re-embed with `cra embed --all` or restore the original config."
        )
    if stored.get("query_prefix") != live.get("query_prefix"):
        log.warning("query_prefix differs from the one used when embedding (allowed: it is query-side only)")
```

`query_prefix` is deliberately **not** in `CONSISTENCY_FIELDS`. It only changes how queries are embedded, so changing it does not invalidate the stored vectors; the code logs a warning instead of refusing.

## 6. PostgreSQL and pgvector

### 6.1 Why the vectors live in PostgreSQL

pgvector adds a `vector` column type, distance operators and approximate-nearest-neighbour indexes to ordinary PostgreSQL. Chunks, their metadata and their embeddings therefore sit in **one transactional database**:

- a document and all its chunks are saved atomically;
- a vector search can be joined with ordinary columns (`WHERE document_id = …`);
- everything can be inspected with SQL.

### 6.2 Schema (`storage/schema.sql`, abridged)

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,                -- "<document_id>#c0007"
    document_id     TEXT NOT NULL REFERENCES documents (document_id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    text            TEXT NOT NULL,                   -- exact slice of the document text
    index_text      TEXT NOT NULL,                   -- what BM25 and the embedding model read
    char_start      INTEGER NOT NULL,
    char_end        INTEGER NOT NULL,
    page_start      INTEGER,
    page_end        INTEGER,
    heading_path    TEXT,
    chunk_type      TEXT NOT NULL,
    token_count     INTEGER NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding       vector($dimension),              -- NULL until embedded
    UNIQUE (document_id, chunk_index),
    CHECK (char_start >= 0 AND char_end > char_start)
);
CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = $hnsw_m, ef_construction = $hnsw_ef_construction);
```

`$dimension`, `$hnsw_m` and `$hnsw_ef_construction` are filled from `config/retrieval.toml` by Python's `string.Template` when you run `cra db init`. A `documents` table holds one row per contract (title, source, SHA-256 of the text, chunker fingerprint, metadata). The `index_settings` table holds the embedding config record.

### 6.3 Operators: distance, not similarity

| Operator | Distance | Index operator class |
|---|---|---|
| `<->` | Euclidean (L2) | `vector_l2_ops` |
| `<#>` | **Negative** inner product | `vector_ip_ops` |
| `<=>` | **Cosine distance** = 1 − cosine similarity | `vector_cosine_ops` (ours) |
| `<+>` | Manhattan (L1) | `vector_l1_ops` |

`ORDER BY embedding <=> q` sorts from the smallest distance, which is the most similar chunk. We report `dense_score = 1 − cosine_distance`, so a higher number means more similar, as for every other score. The operator in the query **must match** the index's operator class. Otherwise PostgreSQL cannot use the index and silently does a full scan.

### 6.4 HNSW: approximate nearest neighbours

Comparing the query with all 34,264 vectors is exact but grows linearly with the corpus. **HNSW** (Hierarchical Navigable Small World; Malkov & Yashunin, 2016) builds a layered graph instead:

- every vector is a node linked to its nearest neighbours: up to `m` links per layer, and 2·`m` on the bottom layer;
- each node also appears on higher, sparser layers with exponentially decreasing probability;
- a search enters at the top layer, walks greedily towards the query, drops a layer, and repeats;
- on the bottom layer it keeps a candidate list of size `ef_search` and returns the best k.

| Parameter | Ours | Effect |
|---|---|---|
| `m` | 16 (pgvector default) | More links: better recall, bigger index, slower build |
| `ef_construction` | 64 (default) | Candidate list while building: better graph, slower build |
| `hnsw.ef_search` | 100 (default 40) | Candidate list per query: better recall, slower query. Without iterative scans, at most `ef_search` rows can be returned. |

"Approximate" means the HNSW result **can** differ from the exact top-k. `dense.exact_search = true` switches it off for a query (`SET LOCAL enable_indexscan = off`), which will let Phase 1.2 separate model error from index error.

**Build after bulk load.** Inserting 34,264 vectors one by one into the graph is slow. `embed_pending()` drops the index before a bulk load (2,000 or more pending chunks) and rebuilds it once at the end: **7.2 s, 133 MB** on this machine.

### 6.5 The query we send

`cra search dense "…" --show-sql` prints the exact SQL:

```sql
WITH nearest AS MATERIALIZED (
    SELECT chunk_id, embedding <=> %(q)s AS cosine_distance
    FROM chunks
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> %(q)s
    LIMIT %(k)s
)
SELECT c.chunk_id, c.document_id, ..., d.title AS document_title, d.source_path, n.cosine_distance
FROM nearest n
JOIN chunks c ON c.chunk_id = n.chunk_id
JOIN documents d ON d.document_id = c.document_id
ORDER BY n.cosine_distance, c.chunk_id
```

- With `--doc`, the inner `WHERE` becomes `embedding IS NOT NULL AND document_id = ANY(%(doc_ids)s)`.
- `%(q)s` and `%(k)s` are **parameters**. psycopg sends the vector and k separately from the SQL text, so nothing is pasted into the query string.
- The inner query (CTE) is where HNSW is used: `ORDER BY embedding <=> q LIMIT k` is the pattern the index serves. Joining the chunk text and the document title happens afterwards, for k rows only.
- Before the query, `_apply_search_settings` runs `SET LOCAL hnsw.ef_search = 100` and `SET LOCAL hnsw.iterative_scan = relaxed_order`. `SET LOCAL` lasts only until the end of the current transaction, so it never leaks into other queries.
- **Iterative scans** (pgvector 0.8). With a `WHERE` filter, HNSW first finds `ef_search` candidates and only then applies the filter, which could leave fewer than k rows. An iterative scan keeps exploring the graph until k matching rows are found. In `relaxed_order` mode the rows can come back slightly out of order, so the `MATERIALIZED` CTE plus the final `ORDER BY` restores exact distance order.

### 6.6 Proving the index is used: `EXPLAIN ANALYZE`

`cra search dense "termination for convenience" --explain --top-k 5` (whole corpus; the 768-number vector is shortened):

```text
CTE nearest
  ->  Limit (actual time=9.565..9.669 rows=5 loops=1)
        ->  Index Scan using chunks_embedding_hnsw_idx on chunks (actual time=9.562..9.665 rows=5 loops=1)
              Order By: (embedding <=> '[768 numbers]'::vector)
              Filter: (embedding IS NOT NULL)
              Buffers: shared hit=1459
...
Execution Time: 10.189 ms
```

The same command with `--doc LIMEENERGY` (one contract):

```text
CTE nearest
  ->  Limit (actual time=0.533..0.535 rows=5 loops=1)
        ->  Sort (actual time=0.531..0.532 rows=5 loops=1)
              Sort Key: ((chunks.embedding <=> '[768 numbers]'::vector))
              Sort Method: top-N heapsort  Memory: 26kB
              ->  Bitmap Heap Scan on chunks (actual time=0.146..0.478 rows=48 loops=1)
                    Recheck Cond: (document_id = ANY ('{cuad-limeenergyco-09-09-1999-ex-10-distributor-agreement}'::text[]))
                    ->  Bitmap Index Scan on chunks_document_id_idx (actual time=0.039..0.039 rows=48 loops=1)
Execution Time: 0.907 ms
```

The planner chose differently in the two cases:

- **Whole corpus:** it walked the HNSW graph, which is **approximate**.
- **One contract:** it fetched that contract's 48 rows through the B-tree index on `document_id` and sorted them by distance, which is **exact** and took 0.9 ms.

Our code never chooses the plan. PostgreSQL's cost-based planner does, and `--explain` lets you see its choice.

### 6.7 How Python talks to PostgreSQL (psycopg 3)

| Mechanism | Where | Why |
|---|---|---|
| `psycopg.connect(conninfo, row_factory=dict_row)` | `storage/database.py::connect` | Rows come back as dicts (`row["chunk_id"]`). The password is read from `.env` and never printed. |
| `register_vector(conn)` | same | Teaches psycopg the `vector` type. numpy arrays are sent as vectors, and vectors come back as numpy arrays. |
| `with conn.transaction():` | `ChunkStore.transaction` | All-or-nothing. `save_document` upserts the document, deletes its old chunks and inserts the new ones in **one** transaction. |
| `cur.executemany(sql, rows)` | chunk inserts, embedding updates | Sends many parameter sets for one SQL statement |
| `psycopg.sql.SQL / Identifier / Literal` | index DDL, `SET LOCAL` | Safe composition of SQL text where parameters are not allowed |

## 7. Hybrid retrieval

### 7.1 Why combine two retrievers

Section 1.2 described the different strengths of lexical and semantic matching. The **hypothesis** behind hybrid retrieval is that a chunk missed by one method may be found by the other, and that a chunk found by both deserves a high rank. Phase 1.1 builds the mechanism; **whether** this improves retrieval on CUAD is a Phase 1.2 question.

### 7.2 The algorithm

1. Run BM25 → up to `bm25_top_k` = 50 hits.
2. Run dense search → up to `dense_top_k` = 50 hits. The same `document_ids` filter goes to both.
3. **Union by `chunk_id`.** A chunk found by both methods appears once (this is how duplicates are handled).
4. Fuse the two **rank lists** with RRF (Section 8).
5. Cut to `top_k` and return `RetrievalHit`s that keep **both** stages' ranks and raw scores, plus the RRF rank and score.

```python
        fused = reciprocal_rank_fusion(
            {"bm25": [h.chunk_id for h in trace.bm25_hits], "dense": [h.chunk_id for h in trace.dense_hits]},
            k=self.settings.rrf_k,
            weights={"bm25": self.settings.bm25_weight, "dense": self.settings.dense_weight},
        )
        by_id_bm25 = {h.chunk_id: h for h in trace.bm25_hits}
        by_id_dense = {h.chunk_id: h for h in trace.dense_hits}
        hits: list[RetrievalHit] = []
        for item in fused[:top_k]:
            b = by_id_bm25.get(item.item_id)
            d = by_id_dense.get(item.item_id)
            base = b or d
            hits.append(
                replace(
                    base,
                    bm25_rank=b.bm25_rank if b else None,
                    bm25_score=b.bm25_score if b else None,
                    dense_rank=d.dense_rank if d else None,
                    dense_score=d.dense_score if d else None,
                    rrf_rank=item.rank,
                    rrf_score=item.score,
                )
            )
```

`dataclasses.replace` builds a **new** frozen `RetrievalHit`; nothing is modified in place. A chunk that only BM25 found has `dense_rank = dense_score = None`, and the CLI prints "dense —".

### 7.3 A real trace (`cra search hybrid "non-compete restriction on competing business" -v`)

```text
--- stage 1a: BM25, 50 hits (showing 5) in 10 ms
   #1     10.090  cuad-duostechnologiesgroup-inc-…-strategic-alliance-agreement#c0038
   #2     10.030  cuad-duostechnologiesgroup-inc-…-strategic-alliance-agreement#c0037
   ...
--- stage 1b: dense, 50 hits (showing 5) in 214 ms
   #1   cos 0.7202  cuad-duostechnologiesgroup-inc-…-strategic-alliance-agreement#c0037
   #2   cos 0.7183  cuad-elpollolocoholdingsinc-…-development-agre-b113287c#c0065
   #3   cos 0.7095  cuad-duostechnologiesgroup-inc-…-strategic-alliance-agreement#c0038
   ...
--- stage 2: RRF (k=60) over 86 unique chunks: 14 found by both, 36 BM25 only, 36 dense only
--- final results
  1. …#c0037   bm25 #2 10.030 | dense #1 cos 0.7202 | rrf #1 0.03252
     [DUOSTECHNOLOGIESGROUP,INC_04_21_2009-EX-10.1-STRATEGIC ALLI…] 7. NON-COMPETITION > 7.1
  2. …#c0038   bm25 #1 10.090 | dense #3 cos 0.7095 | rrf #2 0.03227
     [DUOSTECHNOLOGIESGROUP,INC_04_21_2009-EX-10.1-STRATEGIC ALLI…] 7. NON-COMPETITION > 7.2
  3. …SigaTechnologiesInc…#c0022   bm25 #4 9.331 | dense #6 cos 0.6908 | rrf #3 0.03078
     [SigaTechnologiesInc_20190603_8-K_EX-10.1_11695818_EX-10.1_P…] ARTICLE 2 > 2.3 Non-Compete Covenant
```

How to read it:

- Of the 100 retrieved slots, 14 chunks were found by both methods and 72 by only one, so the fusion ranks 86 unique chunks.
- `#c0037` is ranked 2nd by BM25 and 1st by dense, which gives \( 1/62 + 1/61 = 0.03252 \), the top fused score.
- The raw BM25 scores (about 10) and the cosines (about 0.7) are shown side by side but are **never added together**.

This trace shows how fusion works. It does not show that the fused list is better; that is measured in Phase 1.2.

## 8. Rank fusion and RRF

### 8.1 The formula

$$\mathrm{RRF}(d) = \sum_{L \,\ni\, d} \frac{w_L}{k + \mathrm{rank}_L(d)}$$

The sum runs over the ranked lists \( L \) that contain chunk \( d \). \( \mathrm{rank}_L(d) \) is its 1-based position in that list, \( w_L \) is the list's weight (1.0 by default), and \( k \) = 60. A list that does not contain \( d \) contributes nothing. RRF was introduced by Cormack, Clarke & Büttcher (SIGIR 2009), who used k = 60.

### 8.2 Why ranks and not scores

BM25 scores are unbounded and depend on the query (a three-word query scores higher than a one-word query). Cosine similarities sit in a narrow band (about 0.5–0.75 in the traces above). Adding them, or even min-max normalising them per query, makes the result depend on how each score is distributed. RRF ignores the scores and uses only positions, which are comparable by construction: "1st in BM25" and "1st in dense" mean the same thing.

### 8.3 The role of k

With k = 60, rank 1 contributes 1/61 = 0.01639 and rank 10 contributes 1/70 = 0.01429. Ranks are close in value, so a chunk that appears in **both** lists, even at moderate ranks, usually beats one that is first in a single list: 1/61 = 0.0164 versus, for example, 1/65 + 1/66 = 0.0305. A small k (k = 0 gives 1/1 versus 1/2) would make the top positions dominate. `tests/test_fusion.py::test_k_flattens_rank_differences` checks both extremes.

### 8.4 Worked example (and `cra fuse`)

`fusion.py` is pure Python with no database and no models, so you can run it on its own:

```text
$ uv run cra fuse bm25=A,B,C dense=C,A,D
RRF with k=60, weights all 1.0
  #1   A            0.03252 = 1/(60+1) + 1/(60+2)   [bm25 #1, dense #2]
  #2   C            0.03227 = 1/(60+3) + 1/(60+1)   [bm25 #3, dense #1]
  #3   B            0.01613 = 1/(60+2)   [bm25 #2]
  #4   D            0.01587 = 1/(60+3)   [dense #3]

$ uv run cra fuse bm25=A,B,C dense=C,A,D --weight dense=2
RRF with k=60, weights {'dense': 2.0}
  #1   C            0.04866 = 1/(60+3) + 2/(60+1)   [bm25 #3, dense #1]
  #2   A            0.04865 = 1/(60+1) + 2/(60+2)   [bm25 #1, dense #2]
  #3   D            0.03175 = 2/(60+3)   [dense #3]
  #4   B            0.01613 = 1/(60+2)   [bm25 #2]
```

The weight changes the order. Weights are configurable (`hybrid.bm25_weight`, `hybrid.dense_weight`), but whether to use them should be decided by Phase 1.2 measurements, not by guesswork.

### 8.5 The implementation

```python
    for name, ids in ranked_lists.items():
        weight = float(weights.get(name, 1.0))
        if weight < 0:
            raise ValueError(f"weight for {name!r} must be >= 0")
        if len(set(ids)) != len(ids):
            raise ValueError(f"list {name!r} contains duplicate ids")
        for rank, item_id in enumerate(ids, start=1):
            contribution = weight / (k + rank)
            scores[item_id] = scores.get(item_id, 0.0) + contribution
            contributions.setdefault(item_id, {})[name] = (rank, contribution)
            best_rank[item_id] = min(best_rank.get(item_id, rank), rank)
    order = sorted(scores, key=lambda item_id: (-scores[item_id], best_rank[item_id], item_id))
```

**Ties are deterministic.** Equal RRF scores are ordered by the best rank the item reached in any list, then by its id. The same input always gives the same output, which matters for reproducible evaluation. Every `FusedItem` keeps its per-list (rank, contribution), so the trace can show why an item ended where it did.

## 9. Cross-encoder reranking

### 9.1 Bi-encoder vs cross-encoder

```mermaid
flowchart TB
    subgraph BI["Bi-encoder (dense retrieval)"]
        direction TB
        q1["query"] --> e1["encoder"] --> v1["vector q"]
        d1["chunk"] --> e2["encoder"] --> v2["vector d"]
        v1 --> c1["cosine(q, d)"]
        v2 --> c1
    end
    subgraph CE["Cross-encoder (reranking)"]
        direction TB
        p["[CLS] query [SEP] chunk [SEP]"] --> e3["encoder: every query token<br/>attends to every chunk token"] --> s["one relevance logit"]
    end
```

| | Bi-encoder | Cross-encoder |
|---|---|---|
| Sees query and chunk | Separately | **Together**, in one input |
| Chunk work at query time | None (vectors precomputed) | One full forward pass **per (query, chunk) pair** |
| Over 34,264 chunks | One query embedding plus an index search | 34,264 forward passes per query, which is not practical |
| Used for | Finding candidates | Re-ordering a few candidates |

Because every query token can attend to every chunk token, a cross-encoder can model interactions that a single vector cannot, such as which party a "may terminate" refers to. That is the reason to use it on the shortlist. Whether it helps **on contracts** has not been measured yet (see 9.4).

### 9.2 The model: `cross-encoder/ms-marco-MiniLM-L-6-v2`

| Property | Value |
|---|---|
| Architecture | MiniLM (BERT-style), 6 layers, hidden size 384, 12 heads; classification head with 1 output |
| Training data | MS MARCO passage ranking: web search queries and web passages |
| Vocabulary | The same 30,522-token lowercased WordPiece vocabulary as bge (checked), so our chunk token counts hold for both models |
| Max input | 512 tokens for query + chunk together |
| Pinned revision | `233902d25c440f23af6f7d6e94d2946bac0bee0a` (91 MB) |
| Output in our code | **Raw logit**: loaded with `activation_fn=torch.nn.Identity()` |

A logit is an unbounded relevance number. Applying a sigmoid, \( \sigma(x) = 1/(1 + e^{-x}) \), would map it to (0, 1) without changing the order, so we keep the raw value and say so.

### 9.3 The code

```python
    def rerank(self, query: str, hits: Sequence[RetrievalHit], top_k: int | None = None) -> list[RetrievalHit]:
        """Re-score `hits` with the cross-encoder and return the best `top_k`.

        The model sees each chunk's index_text (heading path + cleaned body): the same
        text BM25 and the embedding model indexed. All earlier stage fields are kept.
        Equal scores keep the incoming order (Python's sort is stable).
        """
        top_k = self.settings.top_k if top_k is None else top_k
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        scores = self.score(query, [hit.index_text for hit in hits])
        order = sorted(range(len(hits)), key=lambda i: -scores[i])
        return [
            replace(hits[i], rerank_rank=position, rerank_score=scores[i])
            for position, i in enumerate(order[:top_k], start=1)
        ]
```

`score()` first counts how many (query, chunk) pairs exceed 512 tokens and would be cut, and warns if any do. Then it calls `CrossEncoder.predict(pairs, batch_size=16)`. Chunks are at most 400 tokens, so with a normal question no pair is truncated: the traces show `0 pairs truncated`.

### 9.4 A real run (`cra search rerank "Which state's law governs this agreement?" --doc LIMEENERGY --candidates 10 --top-k 3 -v`)

```text
--- stage 1a: BM25, 42 hits (showing 5) in 9 ms
--- stage 1b: dense, 48 hits (showing 5) in 105 ms
--- stage 2: RRF (k=60) over 48 unique chunks: 42 found by both, 0 BM25 only, 6 dense only
--- stage 3: cross-encoder re-scored 10 fused candidates in 109 ms (0 pairs truncated)
   rerank #1   logit  +6.758   (was rrf #1)  …distributor-agreement#c0044
   rerank #2   logit  -4.004   (was rrf #4)  …distributor-agreement#c0040
   rerank #3   logit  -4.369   (was rrf #5)  …distributor-agreement#c0003
--- final results
  1. …#c0044   bm25 #1 5.729 | dense #1 cos 0.6606 | rrf #1 0.03279 | rerank #1 logit +6.758
     [LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT] 6. INTERPRETATION AND ENFORCEMENT > 6.9 Governing Law
     "6.9 Governing Law. This Agreement is to be construed according to the laws of the State of Illinois."
```

- The per-contract dense search returned **48** hits for a request of 50 because the contract has only 48 chunks. BM25 returned 42, because 6 chunks share no term with the query.
- The cross-encoder moved RRF #4 and #5 up to rerank #2 and #3. The final hit keeps **all four** stages' evidence.
- Scoring 10 pairs took 109 ms on MPS. The cost grows linearly with `candidates`.

**Domain caveat.** The model was trained on web search, not contracts. Legal text with long defined terms and cross-references is outside its training distribution. Treat it as a component under test; Phase 1.2 will show whether it helps on CUAD. You can also rerun just this stage on chunks you choose:

```text
$ uv run cra rerank "Which state's law governs this agreement?" --chunk-ids …#c0040 …#c0044 …#c0003
cross-encoder scored 3 chunks in 252 ms (0 truncated)
  1. …#c0044   rerank #1 logit +6.758   … 6.9 Governing Law
  2. …#c0040   rerank #2 logit -4.004   … 6.5 Entire Agreement
  3. …#c0003   rerank #3 logit -4.369   … 1.2 License
```

The logits are identical to those in the full pipeline run, so the component is deterministic.


## 10. Architecture and data flow

### 10.1 Components

```mermaid
flowchart TB
    CLI["cra command line (cli.py)"]
    PL["pipeline.py<br/>ingest · embed_pending"]
    SV["service.py<br/>RetrievalService"]
    LD["loaders.py · cuad.py<br/>file or CUAD entry → Document"]
    CH["clause_chunker.py<br/>Document → Chunks"]
    HY["hybrid.py + fusion.py<br/>BM25 + dense → RRF"]
    RR["reranker.py<br/>cross-encoder"]
    BM["bm25.py<br/>build · load · search"]
    DN["dense.py<br/>pgvector search"]
    EM["embedder.py<br/>bge-base-en-v1.5"]
    DB[("PostgreSQL 17 + pgvector<br/>documents · chunks · index_settings")]
    FS[("data/indexes/bm25/")]
    CLI -->|"ingest · embed"| PL
    CLI -->|"index bm25"| BM
    CLI -->|"search"| SV
    PL --> LD
    PL --> CH
    PL --> EM
    PL --> DB
    SV --> HY
    SV --> RR
    HY --> BM
    HY --> DN
    DN --> EM
    DN --> DB
    BM --> FS
    BM --> DB
```

| Module | Responsibility | Uses |
|---|---|---|
| `ingestion/loaders.py`, `ingestion/cuad.py` | Turn a `.txt`/`.pdf` file or a CUAD entry into a `Document` | pypdf |
| `ingestion/errors.py` | `DocumentError` subclasses, each with a `reason` code | — |
| `chunking/clause_chunker.py`, `text_utils.py`, `tokens.py` | Boundaries, heading paths, merge and split, exact offsets, index text, token counts | transformers `AutoTokenizer` |
| `storage/schema.sql`, `storage/database.py` | **All** SQL: schema, documents and chunks, embeddings, vector search, EXPLAIN | psycopg 3, pgvector |
| `ingestion/pipeline.py` | `ingest` (load → chunk → save) and `embed_pending` (embed → store → HNSW) | chunker, `ChunkStore`, `Embedder` |
| `retrieval/embedder.py` | Text → 768-d unit vectors; config record and consistency check | sentence-transformers |
| `retrieval/bm25.py` | Analyzer; build, save, load and search the index; freshness check | bm25s, PyStemmer |
| `retrieval/dense.py` | Query → vector → pgvector nearest neighbours → hits | `Embedder`, `ChunkStore` |
| `retrieval/fusion.py` | RRF over ranked id lists (pure Python, no I/O) | — |
| `retrieval/hybrid.py` | BM25 + dense → RRF → hits plus a `HybridTrace` | bm25, dense, fusion |
| `retrieval/reranker.py` | Cross-encoder scoring and reranking | sentence-transformers `CrossEncoder` |
| `retrieval/service.py` | Builds the components lazily; one `search(method, …)` entry point | all retrievers |
| `cli.py` | The `cra` commands, printing, logging, errors → exit codes | service, pipeline, store |
| `config.py` + `config/retrieval.toml` + `.env` | Typed settings; the database password comes from `.env` | `tomllib`, python-dotenv |

The dependency direction is one-way: retrieval modules never import the CLI, and `fusion.py` imports nothing from the project. This is why each stage can be run and tested on its own.

### 10.2 Ingestion flow

```mermaid
sequenceDiagram
    participant cra
    participant pipeline
    participant chunker
    participant db as PostgreSQL
    participant model as bge model
    participant bm25
    cra->>pipeline: ingest(510 CUAD sources)
    loop each contract
        pipeline->>pipeline: load_fn() → Document
        pipeline->>db: document_state(id)
        db-->>pipeline: sha256 + fingerprint, or None
        alt unchanged
            pipeline->>pipeline: skip
        else new or changed
            pipeline->>chunker: chunk_with_report(doc)
            chunker-->>pipeline: Chunks + report
            pipeline->>db: save_document (1 transaction)
        end
    end
    cra->>pipeline: embed_pending()
    pipeline->>db: chunks without a vector
    pipeline->>db: DROP INDEX (bulk load)
    loop batches of 1,024 chunks
        pipeline->>model: encode(index_text)
        model-->>pipeline: float32 (n, 768)
        pipeline->>db: UPDATE … SET embedding
    end
    pipeline->>db: CREATE INDEX … hnsw
    cra->>bm25: build_and_save()
    bm25->>db: corpus rows + fingerprint
    bm25->>bm25: index → files + manifest
```

Real run on all of CUAD: 510 contracts seen, 510 ingested, 0 failed, 34,264 chunks written in 26.7 s; embedding at about 49 chunks/s; HNSW index built in 7.2 s; BM25 index built in 1.4 s.

### 10.3 Query flow (`rerank`, the longest path)

```mermaid
sequenceDiagram
    participant cra
    participant service
    participant hybrid
    participant bm25
    participant dense
    participant db as PostgreSQL
    participant ce as cross-encoder
    cra->>service: search(rerank, top_k=5, candidates=30)
    service->>service: validate, then load models
    service->>hybrid: search(query, 30)
    hybrid->>bm25: search(query, 50)
    bm25->>db: get_chunks(ids)
    db-->>bm25: rows
    bm25-->>hybrid: BM25 hits
    hybrid->>dense: search(query, 50)
    dense->>dense: embed_query
    dense->>db: nearest-neighbour SQL
    db-->>dense: rows + distances
    dense-->>hybrid: dense hits
    hybrid->>hybrid: RRF → best 30
    hybrid-->>service: 30 hits + trace
    service->>ce: rerank(query, 30 hits, 5)
    ce-->>service: 5 hits, all stage fields kept
    service-->>cra: SearchResult
```

### 10.4 What is stored where

| Data | Location | Size for CUAD |
|---|---|---|
| Documents, chunks (text, index text, offsets, pages, heading paths, metadata, vectors) | PostgreSQL tables in the Docker volume `contract-review-agent_contract_review_pgdata` | `chunks` 350 MB in total, of which the HNSW index is 133 MB |
| Embedding config record | `index_settings` table, key `embedding_config` | 1 row |
| BM25 index | `data/indexes/bm25/` (git-ignored) | 19.3 MB |
| Model weights | Hugging Face cache `~/.cache/huggingface/hub` (outside the project, shared with other projects on this machine) | 438 MB + 91 MB |
| CUAD v1 | `data/raw/cuad_v1/` (git-ignored) | 269 MB extracted |
| Run logs | `data/logs/` (git-ignored; ids and counts, no contract text) | — |

## 11. Installation commands and dependency versions

### 11.1 Python environment

| Step | Command | Result |
|---|---|---|
| Install uv | `brew install uv` | uv 0.13.15 (Homebrew) |
| Install Python | `uv python install 3.13` | CPython 3.13.18 in `~/.local/share/uv/python/cpython-3.13.18-macos-aarch64-none` |
| Create the environment | `uv sync --all-groups` | `.venv/` in the project (976 MB), pinned by `uv.lock`, with the dev and docs groups |
| Add runtime packages | `uv add bm25s numpy pgvector "psycopg[binary]" pypdf pystemmer python-dotenv sentence-transformers` | Written to `pyproject.toml` and `uv.lock` |
| Add test and docs tools | `uv add --dev pytest` · `uv add --group docs markdown latex2mathml` | Optional groups; `uv run --group docs …` uses the docs group |

`pyproject.toml` sets `[tool.uv] python-preference = "only-managed"`. Without it, uv picked up Anaconda's Python 3.13.5 from the active `base` environment. Nothing was installed into `base`, the Homebrew Python or the system Python.

**Which Python runs?** `uv run …` always uses `.venv/bin/python` (Python 3.13.18). Check it with `uv run python -c "import sys; print(sys.executable)"`.

### 11.2 Database

```bash
cp .env.example .env            # then set POSTGRES_PASSWORD; .env is git-ignored (chmod 600)
docker compose up -d            # pgvector/pgvector:0.8.1-pg17 → container contract-review-postgres
docker compose ps               # STATUS "healthy", PORTS 127.0.0.1:5434->5432/tcp
uv run cra db init              # CREATE EXTENSION vector, tables, indexes
uv run cra db status            # counts, sizes, versions, embedding config, BM25 freshness
```

The port is bound to `127.0.0.1` only, so the database is not reachable from the network. Ports 5432 and 5433 belong to other projects and are not touched.

### 11.3 Data and models

```bash
python3 -I scripts/download_cuad.py --dest data/raw   # Zenodo record 4595826, MD5 c38f490a…, CC BY 4.0
uv run cra ingest cuad                                # chunk, store, embed, build HNSW and BM25
```

The two models are downloaded by sentence-transformers on first use and pinned to commit hashes (Section 13). After the first download, `HF_HUB_OFFLINE=1` guarantees that no network call is made.

### 11.4 Installed versions (from `uv pip list` in `.venv`)

| Package | Version | Why it is here |
|---|---|---|
| bm25s | 0.3.17 | BM25 index and scoring |
| PyStemmer | 3.2.1 | Snowball English stemmer (C extension) |
| sentence-transformers | 6.3.0 | `SentenceTransformer` (embeddings) and `CrossEncoder` (reranking) |
| torch | 2.15.0 | Runs the models; Apple GPU through the MPS backend |
| transformers | 5.27.1 | BERT model code and tokenizers, used by sentence-transformers and by our token counter |
| tokenizers | 0.23.3 | Fast WordPiece tokenizer (Rust) |
| huggingface-hub | 2.7.0 | Model download and cache |
| safetensors | 0.8.0 | Loads the `.safetensors` weight files |
| psycopg (+ psycopg-binary) | 3.3.10 | PostgreSQL driver |
| pgvector | 0.5.1 | psycopg adapter for the `vector` type (`register_vector`) |
| numpy | 2.5.5 | Arrays for vectors, scores and masks |
| pypdf | 7.4.0 | PDF text extraction |
| python-dotenv | 1.2.4 | Reads `.env` |
| scipy 1.18.1, scikit-learn 1.10.0 | — | Pulled in by sentence-transformers; not used directly |
| pytest | 9.2.0 | Tests (dev group) |
| markdown 3.11.4, latex2mathml 3.81.1, Pygments 2.21.0 | — | This PDF: Markdown → HTML, formulas → MathML, code highlighting (Pygments arrives with pytest) |

Outside Python: Docker 29.6.2 with `pgvector/pgvector:0.8.1-pg17` (PostgreSQL 17.8, pgvector 0.8.1), Mermaid 11.17.2 (diagrams in this PDF) and Google Chrome 159 (headless PDF printing).

### 11.5 Verifying the installation

```bash
uv run python -c "import bm25s, Stemmer, sentence_transformers, torch, psycopg, pgvector, pypdf; print(torch.backends.mps.is_available())"
uv run cra db status
HF_HUB_OFFLINE=1 uv run pytest          # 68 passed
```

## 12. Important functions, APIs and commands actually used

Each entry says what the API does, why we use it, its important arguments, what it returns, where our code calls it, and what happens when it runs.

### 12.1 bm25s and PyStemmer

**`bm25s.BM25(k1=1.2, b=0.75, method="lucene")` and `.index(corpus_tokens, show_progress=False)`**

- *What / why:* Creates a BM25 model and builds the index. It is a pure-numpy library, so it is fast and fully inspectable.
- *Arguments:* `k1`, `b` and `method` (Section 4.2). `corpus_tokens` is a list of token lists, one per chunk, already produced by our analyzer.
- *Returns:* nothing; the model now holds the sparse score matrix and the vocabulary (`vocab_dict`).
- *Our use:* `Bm25Index.build` in `retrieval/bm25.py`.
- *What happens:* Builds the vocabulary, counts term frequencies and chunk lengths, computes IDF and every non-zero (term, chunk) score, and stores them in CSC form.

**`BM25.get_scores(query_tokens, weight_mask=None)`**

- *What / why:* The BM25 score of the query against **every** chunk. We use it instead of bm25s's `retrieve()` so that we control filtering, zero-score removal and tie-breaking.
- *Arguments:* `query_tokens` is a list of strings (an empty list raises `IndexError`, so we return early). `weight_mask` is an optional float array of length N.
- *Returns:* a numpy float32 array of length 34,264.
- *Our use:* `Bm25Index.search`.
- *What happens:* Maps tokens to ids (unknown tokens are dropped), adds the matching column slices of the matrix, and multiplies by the mask.

**`BM25.save(dir)` and `BM25.load(dir)`**

- *What:* Write and read the `.npy` and `.json` index files.
- *Our use:* `Bm25Index.save` and `.load`, which add `chunk_ids.json` and `manifest.json`.

**`Stemmer.Stemmer("english").stemWords(tokens)`**

- *What / why:* The Snowball English stemmer, implemented in C. It maps word forms to one stem so that "terminated" matches "termination".
- *Returns:* a list of stems, in the same order as the input.
- *Our use:* `Bm25Analyzer.tokenize`, for both chunks and queries.

### 12.2 sentence-transformers and transformers

**`SentenceTransformer(model_name, revision=…, device=…)`**

- *What / why:* Loads the bi-encoder (Transformer → Pooling → Normalize) from the Hugging Face cache.
- *Arguments:* `revision` pins a commit hash; `device` is `mps` or `cpu` (from `resolve_device("auto")`, which asks `torch.backends.mps.is_available()`).
- *Returns:* a model object, which is also a `torch.nn.Module`.
- *Our use:* `Embedder.__init__`. We then check `get_embedding_dimension()` against the configured 768.
- *What happens:* Resolves the files in the cache (downloading them only if they are missing), reads `modules.json` to build the module pipeline, loads the weights from `model.safetensors` and moves them to the device. This took about 1.9 s in our runs.

**`SentenceTransformer.encode(texts, prompt=…, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)`**

- *What / why:* Texts → embedding matrix. The only way our code calls the model.
- *Arguments:* `prompt` is a string prepended to every text (the BGE instruction for queries, nothing for documents). `normalize_embeddings` makes every vector unit length.
- *Returns:* a numpy array of shape (n, 768).
- *Our use:* `Embedder.embed_documents` and `Embedder.embed_query`.
- *What happens:* Section 5.4.

**`CrossEncoder(model_name, revision=…, max_length=512, device=…, activation_fn=torch.nn.Identity())` and `.predict(pairs, batch_size=16)`**

- *What / why:* Loads the reranker and scores (query, passage) pairs.
- *Arguments:* `activation_fn=Identity` keeps raw logits, because otherwise the default activation from the model's config is applied. `max_length` is the token limit for the pair; longer pairs are cut with the `longest_first` strategy.
- *Returns:* a numpy array with one float per pair.
- *Our use:* `CrossEncoderReranker`.
- *What happens:* Tokenises each pair as `[CLS] query [SEP] passage [SEP]`, runs 6 layers and a 1-output classification head, and applies the activation (here: none).

**`AutoTokenizer.from_pretrained(model_name, revision=…)`**

- *What / why:* Loads the WordPiece tokenizer only, without the model, to **count** tokens the way the model counts them.
- *Our use:* `HuggingFaceTokenCounter`, which counts with `add_special_tokens=False`. The chunker therefore budgets 400 tokens of content; `[CLS]` and `[SEP]` are extra.

### 12.3 psycopg 3 and pgvector-python

**`psycopg.connect(conninfo, row_factory=dict_row, connect_timeout=5)`**

- *What / why:* Opens one connection to PostgreSQL. `dict_row` returns each row as a dict keyed by column name.
- *Our use:* `storage/database.py::connect`, which turns `OperationalError` into a `DatabaseError` whose message says to run `docker compose up -d`.

**`register_vector(conn)`**

- *What / why:* Registers an adapter for the `vector` type on this connection. numpy arrays sent as parameters become `vector` values, and `vector` columns come back as numpy arrays.
- *Our use:* `connect` and `init_schema`. It needs the extension to exist: on a fresh database `connect` skips it, and `init_schema` calls it again right after `CREATE EXTENSION`.

**`conn.transaction()`, `cursor.execute(sql, params)`, `cursor.executemany(sql, rows)`**

- *What / why:* `transaction()` is a context manager: COMMIT on success, ROLLBACK on any exception. `execute` sends one statement with its parameters separately from the SQL text. `executemany` runs one statement for many parameter sets.
- *Our use:* `ChunkStore.transaction()` wraps **every** operation, and `save_document` replaces a document and all its chunks atomically (Section 15.1).

**`psycopg.sql.SQL`, `sql.Identifier`, `sql.Literal`, `Composed.as_string(conn)`**

- *What / why:* Safe composition of SQL **text**, for the places where a parameter is not allowed: index names, `SET LOCAL` values, `CREATE INDEX … WITH (m = …)`.
- *Our use:* `create_vector_index`, `_apply_search_settings`, `_vector_query`; `vector_search_sql()` prints the composed SQL for `--show-sql`.

### 12.4 PostgreSQL and pgvector SQL

| Statement or operator | What it does | Where |
|---|---|---|
| `CREATE EXTENSION IF NOT EXISTS vector` | Installs pgvector into the database | `schema.sql` |
| `embedding vector(768)` | Column of 768 single-precision floats | `schema.sql` |
| `embedding <=> q` | Cosine distance (0 = same direction, 2 = opposite) | `_vector_query` |
| `CREATE INDEX … USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)` | Builds the HNSW graph for `<=>` | `schema.sql`, `create_vector_index` |
| `SET LOCAL maintenance_work_mem = '512MB'` | Memory for the index build, for this transaction only | `create_vector_index` |
| `SET LOCAL hnsw.ef_search = 100` | Candidate-list size per query | `_apply_search_settings` |
| `SET LOCAL hnsw.iterative_scan = relaxed_order` | Keep searching the graph until enough rows pass the `WHERE` filter | `_apply_search_settings` |
| `SET LOCAL enable_indexscan = off` | Forces an exact scan (when `exact_search = true`) | `_apply_search_settings` |
| `WITH … AS MATERIALIZED (…)` | Computes the CTE once and keeps its rows, so the outer `ORDER BY` can re-sort them | `_vector_query` |
| `EXPLAIN (ANALYZE, BUFFERS, COSTS OFF) …` | Runs the query and prints the real plan, times and buffer hits | `explain_vector_search` |
| `md5(string_agg(chunk_id \|\| ':' \|\| md5(index_text), ',' ORDER BY chunk_id))` | One hash for the whole indexed corpus | `corpus_fingerprint` |

### 12.5 pypdf

**`PdfReader(path)`, `.is_encrypted`, `.decrypt("")`, `.pages`, `page.extract_text()`**

- *What / why:* Opens a PDF, handles PDFs that are "encrypted" only with an empty user password, and extracts the text layer page by page.
- *Returns:* `extract_text()` returns a string, which is empty for a page without a text layer.
- *Our use:* `load_pdf` maps pypdf's exceptions to our `DocumentError` subclasses and records the page spans (Section 2.4).

### 12.6 Our own entry points

| Function | Returns | Used by |
|---|---|---|
| `ClauseAwareChunker.chunk_with_report(document)` | `(list[Chunk], ChunkingReport)` | `ingest`, `cra chunk` |
| `ingest(sources, store, chunker, force)` | `IngestReport` (seen, ingested, unchanged, failed, …) | `cra ingest` |
| `embed_pending(store, embedder, dense, reembed_all)` | `EmbedReport` (embedded, seconds, index rebuilt, device) | `cra ingest`, `cra embed` |
| `Bm25Retriever.search(query, top_k, document_ids)` | `list[RetrievalHit]` with `bm25_rank`/`bm25_score` | hybrid, service |
| `DenseRetriever.search(query, top_k, document_ids)` | `list[RetrievalHit]` with `dense_rank`/`dense_score` | hybrid, service |
| `reciprocal_rank_fusion(ranked_lists, k, weights)` | `list[FusedItem]` | hybrid, `cra fuse` |
| `HybridRetriever.search(query, top_k, document_ids)` | `(list[RetrievalHit], HybridTrace)` | service |
| `CrossEncoderReranker.rerank(query, hits, top_k)` | `list[RetrievalHit]` with `rerank_rank`/`rerank_score` | service, `cra rerank` |
| `RetrievalService.search(method, query, top_k, document_ids, candidates)` | `SearchResult` | CLI; later phases |

### 12.7 The `cra` commands

| Command | What it runs |
|---|---|
| `cra db init` · `status` · `reset --yes` | Create the schema · show counts, sizes, versions and index freshness · drop the tables |
| `cra extract PATH [--pages N] [--show-text N]` | Only the document processor: characters, SHA-256, page spans |
| `cra chunk PATH` or `cra chunk --cuad TITLE [--limit N] [--full] [--json]` | Only the chunker (no database) |
| `cra ingest cuad [--limit N] [--title T]` · `cra ingest files PATH… ` · `[--force] [--no-embed] [--no-bm25]` | Load, chunk, store, then embed and rebuild BM25 |
| `cra embed [--all]` | Embed chunks without a vector (`--all`: clear and re-embed everything) |
| `cra index bm25` | Rebuild the BM25 index from the database |
| `cra docs` · `cra chunks DOC [--full]` | List stored documents · list one document's chunks |
| `cra search METHOD "QUERY" [--doc D] [--top-k K] [--candidates N] [-v] [--json] [--full]` | One retrieval method; `-v` prints every stage |
| `cra search dense "QUERY" --explain` · `--show-sql` | PostgreSQL's plan · the exact SQL |
| `cra rerank "QUERY" --chunk-ids ID…` | Only the cross-encoder, on chunks you choose |
| `cra fuse bm25=A,B,C dense=C,A,D [--k 60] [--weight dense=2]` | Only RRF, on lists you type |
| Global flags `--debug`, `--config FILE` | Debug logging and full tracebacks; another settings file |

Exit codes: 0 = success; 2 = a handled error (the message starts with `error:`); 1 = `cra ingest` where every document failed.

## 13. Important parameters and their meanings

All values live in `config/retrieval.toml`. They are documented starting points, **not tuned values**. The last column says what must be rebuilt when a value changes, and what protects you if you forget.

| Parameter | Value | Meaning | After changing it |
|---|---|---|---|
| `chunking.max_tokens` | 400 | Upper bound on a chunk's index text, in WordPiece tokens | Re-chunk: the next `cra ingest` sees a new chunker fingerprint and re-chunks every document; then embed and rebuild BM25 (both automatic in `ingest`) |
| `chunking.overlap_tokens` | 50 | Overlap between the parts of **one** split clause | Same as above |
| `chunking.min_tokens` | 12 | Units below this are merged | Same as above |
| `chunking.include_heading_in_index_text` | true | Prefix the heading path to the index text | Same as above |
| `bm25.method`, `k1`, `b` | lucene, 1.2, 0.75 | Scoring variant, saturation, length normalisation | `cra index bm25`; loading refuses the old index |
| `bm25.stopwords`, `stemmer` | en, english | Analyzer | `cra index bm25`; loading refuses the old index |
| `embedding.model_name`, `revision` | `BAAI/bge-base-en-v1.5`, `a5beb1e3…` | Which weights embed text | `cra embed --all`; dense search refuses mismatched vectors |
| `embedding.dimension` | 768 | Vector size and column type | `cra db reset --yes`, then re-ingest (the column type changes) |
| `embedding.normalize`, `document_prefix` | true, "" | Unit vectors; text prepended to chunks | `cra embed --all`; dense search refuses mismatched vectors |
| `embedding.query_prefix` | BGE instruction | Prepended to queries only | Nothing (a warning is logged) |
| `embedding.batch_size`, `device` | 32, auto | Speed and memory only | Nothing |
| `dense.hnsw_m`, `hnsw_ef_construction` | 16, 64 | Graph links per node; build-time candidate list | Only used when the index is created; today that means `cra embed --all` (see 17.2) |
| `dense.hnsw_ef_search` | 100 | Query-time candidate list | Nothing (applied per query with `SET LOCAL`) |
| `dense.iterative_scan` | relaxed_order | Filtered searches keep scanning until k rows are found | Nothing |
| `dense.exact_search` | false | true = exact scan instead of HNSW | Nothing |
| `hybrid.bm25_top_k`, `dense_top_k` | 50, 50 | Depth of each list that goes into fusion | Nothing |
| `hybrid.rrf_k` | 60 | RRF constant | Nothing |
| `hybrid.bm25_weight`, `dense_weight` | 1.0, 1.0 | Weight of each list in RRF | Nothing |
| `rerank.model_name`, `revision` | `cross-encoder/ms-marco-MiniLM-L-6-v2`, `233902d2…` | Reranker weights | Nothing (no stored state) |
| `rerank.candidates` | 30 | Fused candidates the cross-encoder reads; must be ≥ `top_k` | Nothing |
| `rerank.top_k` | 5 | Results returned after reranking | Nothing |
| `rerank.max_length` | 512 | Token limit for query + chunk | Nothing |
| `output.top_k` | 10 | Default results for bm25, dense and hybrid | Nothing |

Command-line flags override some of these per run: `--top-k`, `--candidates`, `--doc` (filter to one or more contracts) and `--trace-n` (rows per stage in `-v`).

## 14. Internal working of the technologies

### 14.1 Known, observed, not observable

The brief asks us to separate documented behaviour from guesses. For each technology, the table says what we know and how we know it, what we measured on this machine, and what we cannot see or do not claim.

| Technology | Known from (docs or source we read) | Observed on this machine | Not observable / not claimed |
|---|---|---|---|
| bm25s 0.3.17 | Source: eager scoring into a CSC matrix; `get_scores` sums column slices, then multiplies by `weight_mask`; the vocabulary gets an extra `""` entry | Scores equal the formula to 1e-6 (test); 1,651,602 non-zeros; 5–10 ms per query | — (pure numpy, fully inspectable) |
| PyStemmer | Snowball English algorithm (documented) | The stems listed in Section 4.4 | The C implementation was not read |
| sentence-transformers 6.3.0 | Source: sorts inputs by length, prepends `prompt`, runs inside `torch.inference_mode()`, L2-normalises | Query vector equals the document embedding of prefix + query (test) | How MPS kernels execute; small numeric differences between MPS and CPU |
| bge-base-en-v1.5 | `config.json` and `modules.json`: BERT, 12 layers, CLS pooling, Normalize | 768-d unit vectors; cosines of about 0.53–0.72 in our traces | *Why* a chunk gets a given cosine; what the model "understands" |
| ms-marco-MiniLM-L-6-v2 | Config: 6 layers, 1 output; our explicit Identity activation | Identical logits in pipeline and standalone runs | Why it prefers one chunk; how it behaves on legal text (Phase 1.2) |
| PostgreSQL planner | Documented: chooses the plan with the lowest estimated cost; `EXPLAIN ANALYZE` shows the plan it ran | HNSW for the whole corpus, B-tree + exact sort for one contract | The cost estimates themselves (we print `COSTS OFF`) |
| pgvector 0.8.1 HNSW | Docs: `m`, `ef_construction`, `ef_search`, iterative scans; source: 2·m links on layer 0 | Build 7.2 s, 133 MB; 10 ms global search | The graph's neighbour lists; how much recall HNSW loses (Phase 1.2 can use `exact_search`) |
| psycopg 3 | Docs: parameters are bound server-side; `transaction()` commits or rolls back | Parameterised queries in `--show-sql` | Wire-protocol details were not inspected |
| huggingface-hub 2.7.0 | Source: with a 40-character commit hash as `revision`, the revision lookup on the Hub is skipped; `HF_HUB_OFFLINE=1` forbids all network calls | Snapshot folder `snapshots/a5beb1e3…/` holds symlinks into a shared content-addressed store `hub/blobs/61/613ad0…` (437,955,512 bytes) | — |
| Docker | Docs: containers get 64 MB of `/dev/shm` unless `shm_size` is set | Parallel HNSW build failed at 64 MB and succeeded with 1 GB | — |

### 14.2 One real query, step by step

`cra search rerank "Which state's law governs this agreement?" --doc LIMEENERGY --candidates 10 --top-k 3`, with the timings the command printed:

| Step | What runs | Time |
|---|---|---|
| 1 | Parse arguments; load `retrieval.toml` and `.env`; connect to PostgreSQL; resolve `LIMEENERGY` to one document id | — |
| 2 | `search()` validates the query and `candidates ≥ top_k` **before** loading anything | — |
| 3 | Load the BM25 index and check its fingerprint against the database | 0.3 s (load) |
| 4 | Load bge on MPS; compare the stored embedding config | 1.8 s (load) |
| 5 | Load the cross-encoder | 0.1 s (load) |
| 6 | BM25: analyse the query, `get_scores` with the contract mask → 42 non-zero chunks → fetch their rows | 9 ms |
| 7 | Dense: embed the instruction + query (20 tokens including `[CLS]` and `[SEP]`), `SET LOCAL`, nearest-neighbour SQL → 48 rows | 105 ms |
| 8 | RRF over 48 unique chunks, cut to the 10 best | under 1 ms |
| 9 | Cross-encoder scores 10 pairs; sort by logit; keep 3 | 109 ms |
| 10 | Print every stage's ranks and scores | — |

Query time was 226 ms; model and index loading (2.2 s) is reported separately, so the two are never confused.

### 14.3 Why per-contract searches are exact

With `--doc`, PostgreSQL had two options: walk the HNSW graph and discard chunks from other contracts, or fetch the contract's 48 chunks through the B-tree index on `document_id` and compute 48 exact distances. It chose the second (Section 6.6). For Phase 2, where the agent reviews one contract at a time, this means dense retrieval inside one contract is exact. Searches across the whole corpus remain approximate.

## 15. Actual code snippets from our implementation

Sections 2–9 already show the core of each component:

| Snippet | Section |
|---|---|
| PDF page spans (`load_pdf`) | 2.4 |
| Run-on numbering check (`_continues_numbering`) | 3.3 |
| Heading paths (`_assign_paths`) | 3.4 |
| Packing with overlap (`_pack`) | 3.6 |
| Analyzer (`Bm25Analyzer.tokenize`) and search (`Bm25Index.search`) | 4.4, 4.5 |
| Query embedding (`embed_query`) and config guard (`check_consistency`) | 5.3, 5.5 |
| Vector-search SQL | 6.5 |
| Hybrid merge (`HybridRetriever.search`) | 7.2 |
| RRF loop (`reciprocal_rank_fusion`) | 8.5 |
| Reranking (`CrossEncoderReranker.rerank`) | 9.3 |

This section adds the code that ties the components together.

### 15.1 Saving a document atomically (`storage/database.py`)

```python
    def save_document(self, document: Document, chunks: Sequence[Chunk], chunker_fingerprint: str) -> None:
        """Insert or replace one document and ALL its chunks in a single transaction.

        Replacing chunks wholesale (delete + insert) keeps chunk_index contiguous and
        avoids half-updated documents if anything fails part-way.
        """
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO documents (document_id, title, source, source_format, source_path, sha256,
                                       num_chars, num_pages, chunker_fingerprint, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (document_id) DO UPDATE SET
                    title = EXCLUDED.title, source = EXCLUDED.source, source_format = EXCLUDED.source_format,
                    source_path = EXCLUDED.source_path, sha256 = EXCLUDED.sha256, num_chars = EXCLUDED.num_chars,
                    num_pages = EXCLUDED.num_pages, chunker_fingerprint = EXCLUDED.chunker_fingerprint,
                    metadata = EXCLUDED.metadata, ingested_at = now()
                """,
                (
                    document.document_id, document.title, document.source, document.source_format,
                    document.source_path, document.sha256, len(document.text), document.num_pages,
                    chunker_fingerprint, json.dumps(document.metadata),
                ),
            )
            cur.execute("DELETE FROM chunks WHERE document_id = %s", (document.document_id,))
            cur.executemany(
                """
                INSERT INTO chunks (chunk_id, document_id, chunk_index, text, index_text, char_start, char_end,
                                    page_start, page_end, heading_path, chunk_type, token_count, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (
                        c.chunk_id, c.document_id, c.chunk_index, c.text, c.index_text, c.char_start, c.char_end,
                        c.page_start, c.page_end, c.heading_path, c.chunk_type, c.token_count, json.dumps(c.metadata),
                    )
                    for c in chunks
                ],
            )
```

- `ON CONFLICT … DO UPDATE` is an "upsert": insert a new document or update an existing one.
- The new chunks are inserted **without** embeddings, so re-ingesting a changed contract leaves its chunks with `embedding IS NULL`, and `embed_pending` picks them up.
- If any statement fails, the whole transaction rolls back and the old version of the document stays intact.

### 15.2 Skipping unchanged documents (`ingestion/pipeline.py::ingest`)

```python
        state = store.document_state(document.document_id)
        if (
            not force
            and state is not None
            and state["sha256"] == document.sha256
            and state["chunker_fingerprint"] == fingerprint
        ):
            report.unchanged += 1
            log.debug("unchanged: %s", document.document_id)
            continue
        chunks, chunk_report = chunker.chunk_with_report(document)
        if not chunks:
            report.failed.append({"source": label, "reason": "no_chunks", "detail": "chunker produced no chunks"})
            continue
        store.save_document(document, chunks, fingerprint)
```

A document is re-chunked only if its text changed (SHA-256) or the chunker changed. The fingerprint covers the chunker version, all chunking settings and the tokenizer name, so `cra ingest cuad` can be re-run safely.

### 15.3 Bulk embedding with one index build (`ingestion/pipeline.py::embed_pending`)

```python
    bulk = len(pending) >= BULK_EMBED_THRESHOLD
    if bulk:
        log.info("bulk load of %d chunks: dropping the HNSW index, it is rebuilt once at the end", len(pending))
        store.drop_vector_index()
    started = time.perf_counter()
    for offset in range(0, len(pending), EMBED_WRITE_BATCH):
        batch = pending[offset : offset + EMBED_WRITE_BATCH]
        vectors = embedder.embed_documents([text for _, text in batch])
        store.set_embeddings([chunk_id for chunk_id, _ in batch], vectors)
        done = offset + len(batch)
        elapsed = time.perf_counter() - started
        log.info("embedded %d/%d chunks (%.0f chunks/s)", done, len(pending), done / elapsed if elapsed else 0.0)
    report.embedded = len(pending)
    report.seconds = time.perf_counter() - started
    report.chunks_per_second = report.embedded / report.seconds if report.seconds else 0.0
    report.index_seconds = store.create_vector_index(dense)
```

Each batch of 1,024 vectors is committed on its own. That is why the `/dev/shm` crash (Section 17.1) lost no work: all 34,264 vectors were already stored, and only the index build had to be repeated.

### 15.4 Per-query search settings (`storage/database.py`)

```python
    def _apply_search_settings(self, cur: psycopg.Cursor, dense: DenseSettings) -> None:
        # SET LOCAL lasts until the end of the current transaction only.
        cur.execute(sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(int(dense.hnsw_ef_search))))
        cur.execute(sql.SQL("SET LOCAL hnsw.iterative_scan = {}").format(sql.Literal(dense.iterative_scan)))
        if dense.exact_search:
            # Disables plain index scans (the only way HNSW can be used), forcing exact distances.
            cur.execute("SET LOCAL enable_indexscan = off")
```

`SET` statements cannot take bound parameters, so the values are composed with `sql.Literal`, which quotes them safely.

### 15.5 Keeping the BM25 index in step with the database (`retrieval/bm25.py`, `storage/database.py`)

```python
    @classmethod
    def load(cls, directory: Path, settings: Bm25Settings, store: ChunkStore, check_fresh: bool = True) -> "Bm25Retriever":
        index = Bm25Index.load(directory)
        analyzer = Bm25Analyzer(settings)
        if index.manifest.get("analyzer") != analyzer.config() or index.manifest.get("bm25") != {
            "method": settings.method, "k1": settings.k1, "b": settings.b
        }:
            raise StaleIndexError("BM25 settings changed since the index was built. Rebuild with `cra index bm25`.")
        if check_fresh and index.manifest.get("corpus_fingerprint") != store.corpus_fingerprint():
            raise StaleIndexError("The chunks in the database changed since the BM25 index was built. Rebuild with `cra index bm25`.")
        return cls(index, analyzer, store)
```

```sql
SELECT count(*) AS n,
       coalesce(md5(string_agg(chunk_id || ':' || md5(index_text), ',' ORDER BY chunk_id)), '') AS h
FROM chunks
```

The fingerprint is computed inside PostgreSQL, so no chunk text travels to Python just to be hashed.

### 15.6 Validate first, then load models (`retrieval/service.py`)

```python
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        if not query.strip():
            raise ValueError("query is empty")
        if method == "rerank":  # validate before loading any model
            top_k = top_k or self.settings.rerank.top_k
            candidates = candidates or self.settings.rerank.candidates
            if candidates < top_k:
                raise ValueError(f"candidates ({candidates}) must be >= top_k ({top_k})")
        self.warm_up(method)
```

An invalid request fails at once instead of after 2 s of model loading.

### 15.7 One place that turns errors into messages (`cli.py::main`)

```python
    try:
        settings = load_settings(args.config)
        return args.func(args, settings)
    except (DatabaseError, StaleIndexError, EmbeddingConfigMismatch, DocumentError, LookupError, FileNotFoundError,
            ValueError, RuntimeError, psycopg.Error) as exc:
        if args.debug:
            raise  # full traceback when debugging
        print(f"error: {exc}", file=sys.stderr)
        return 2
```

## 16. How components communicate

### 16.1 The objects passed between components

| Object | Produced by | Consumed by | Key content |
|---|---|---|---|
| `Document` (frozen dataclass) | `load_txt`, `load_pdf`, `cuad_document` | chunker, `save_document` | `text` (never modified), `pages` (`PageSpan` offsets), `sha256`, metadata |
| `Chunk` (frozen) | `ClauseAwareChunker` | `save_document` | `text` = `document.text[char_start:char_end]`, `index_text`, pages, `heading_path`, `chunk_type`, `token_count` |
| Database row (dict) | `ChunkStore` queries | `hit_from_row` | Chunk columns + `document_title`, `source_path` (+ `cosine_distance` for vector search) |
| `RetrievalHit` (frozen) | each retriever | hybrid, reranker, CLI, later phases | Chunk fields + source metadata + `bm25_*`, `dense_*`, `rrf_*`, `rerank_*` rank and score (None when the stage did not see the chunk) |
| `FusedItem` | `reciprocal_rank_fusion` | `HybridRetriever` | id, fused rank and score, per-list (rank, contribution) |
| `HybridTrace` | `HybridRetriever` | service, CLI `-v` and `--json` | Both input lists, overlap counts, stage timings |
| `SearchResult` | `RetrievalService.search` | CLI (text or `--json`), later phases | method, query, hits, query seconds, trace |
| Embedding config record (JSONB) | `embed_pending` | `DenseRetriever` | model, revision, dimension, normalize, prefixes, `max_seq_length` |
| BM25 manifest (JSON) | `Bm25Index.build` | `Bm25Retriever.load` | settings, analyzer, corpus fingerprint, counts |

Because `RetrievalHit` is frozen, a later stage cannot overwrite an earlier stage's score by accident: hybrid and rerank build **new** hits with `dataclasses.replace`.

### 16.2 Formats at each boundary

| From → to | What is sent | What comes back |
|---|---|---|
| Python → PostgreSQL | SQL text + parameters bound separately (strings, ints, JSON strings, numpy float32 vectors through `register_vector`) | Rows as dicts; `vector` columns as numpy arrays |
| Python → bm25s | Token lists (`list[list[str]]` at build time, `list[str]` per query), an optional float32 mask | float32 score array of length N |
| Python → bge (`encode`) | `list[str]` + prompt | float32 array (n, 768) |
| Python → cross-encoder (`predict`) | `list[(query, index_text)]` | float array (n,) of logits |
| Python → files | JSON (`manifest.json`, `chunk_ids.json`) and `.npy` arrays | — |
| CLI → user | Plain text, or JSON with `--json` (chunk text is included only with `--full`) | — |

### 16.3 Errors

| Exception | Raised in | Example message | CLI result |
|---|---|---|---|
| `DocumentError` subclasses | loaders, CUAD | `not_found`, `empty`, `corrupted`, `no_extractable_text`, `unsupported_format` | During `ingest`: recorded per document, batch continues. Elsewhere: `error: …`, exit 2 |
| `DatabaseError` | `connect`, `require_schema`, `init_schema` | "Cannot connect to PostgreSQL at 127.0.0.1:5434 (is the container running? …)" | `error: …`, exit 2 |
| `StaleIndexError` | `Bm25Retriever.load` | "The chunks in the database changed since the BM25 index was built. Rebuild with `cra index bm25`." | exit 2 |
| `EmbeddingConfigMismatch` | `Embedder`, `check_consistency` | "Stored vectors were made with a different embedding config (…)" | exit 2 |
| `LookupError` | `resolve_document` | "'AGREEMENT' matches several documents, be more specific: […]" | exit 2 |
| `ValueError` | service, retrievers, fusion | "query is empty", "candidates (5) must be >= top_k (10)" | exit 2 |
| `psycopg.Error` | any SQL | e.g. the `DiskFull` error of Section 17.1 | exit 2 |

Real runs (from `data/logs/demo/errors.txt`): an empty query, an unknown contract, an ambiguous contract name, `candidates < top_k` and unknown chunk ids all printed one `error:` line (or `unknown chunk ids: …`) and exited with 2. A query made only of stopwords (`"the of and"`) printed a warning and 0 hits and exited with 0, because that is a valid query with no BM25 evidence, not an error.

### 16.4 Logging and observability

- **Loggers.** Every module logs to `contract_review.<module>`. The CLI shows our INFO messages and other libraries' warnings; `--debug` adds DEBUG messages (for example the BM25 query terms) and full tracebacks.
- **What is logged.** Document ids, counts, reasons, timings and device names. **Never contract text.** Logs written during ingestion (`data/logs/ingest_cuad_full.log`) contain only lines such as `ingested cuad-abilityinc-06-15-2020-ex-4-25-services-agreement: 26346 chars, 38 boundaries, 36 chunks`.
- **What is printed.** `cra search` prints chunk previews to the terminal, because inspecting them is the purpose of the command. For confidential contracts, do not redirect this output into shared files.
- **Stage visibility.** `-v` prints every stage's list with ranks and scores; `--json` gives the same machine-readable output; `--explain` and `--show-sql` show the database side.
- **Timing.** `load_seconds` (models and indexes) is reported separately from `seconds` (the query itself).
- **Noise control.** bm25s sets its own logger to DEBUG when imported, so the CLI filters at the handler. The transformers progress bars are turned off, and `TOKENIZERS_PARALLELISM=false` silences a fork warning.

## 17. Common mistakes and limitations

### 17.1 Mistakes we hit or guarded against

| Mistake | Symptom | What we did |
|---|---|---|
| Docker's default 64 MB `/dev/shm` | Full ingestion crashed while building HNSW: `DiskFull: could not resize shared memory segment … No space left on device`. PostgreSQL's parallel index build places `maintenance_work_mem` (512 MB) in shared memory. | `shm_size: 1gb` in `docker-compose.yml`; recreated the container (data kept in the volume); re-ran `cra embed` (index in 7.2 s) and `cra index bm25` |
| Distance operator that does not match the index's operator class | Silent full scan | `<=>` with `vector_cosine_ops` everywhere; `--explain` shows the index scan |
| Query instruction missing, or added to documents too | Queries and chunks embedded inconsistently | `prompt=` passed explicitly to queries only; a test checks it |
| Vectors from two different models in one table | Similarities that look valid but mean nothing | Stored config record; dense search refuses a mismatch |
| BM25 index older than the database | Results point to old or deleted chunks | Corpus fingerprint checked on every load |
| Empty token list passed to bm25s | `IndexError` | Early return with a warning |
| Adding BM25 scores to cosines | Fusion dominated by whichever scale is larger | RRF on ranks only |
| `ef_search` smaller than `top_k`, or filters on an approximate index | Fewer rows than requested | `ef_search = 100`, iterative scans, a warning when `top_k > ef_search` |
| `relaxed_order` results slightly out of order | Ranks that do not follow distance | `MATERIALIZED` CTE + outer `ORDER BY` |
| Updating the HNSW graph row by row during a bulk load | Very slow ingestion | Drop the index, load, build once |
| Using CUAD's `.txt` files instead of the JSON `context` | Label offsets no longer line up (Phase 1.2) | Text = JSON `context`, unmodified |
| Logging contract text | Confidential data in log files | Logs carry ids, counts and reasons only |

### 17.2 Known limitations

**Quality is unmeasured.** Phase 1.1 ran functional tests only. Nothing here shows that any method, or hybrid or reranking, retrieves CUAD clauses well. That is Phase 1.2.

**BM25**

- Stopword removal deletes `no`, `not` and `will`, so negations and some obligations are invisible.
- Stemming splits word families (indemnify / indemnification / indemnity; licensee / license; competing / competition), and there are no synonyms ("assign" vs "transfer").
- Hyphens split words: "non-compete" becomes `non`, `compet`.

**Dense retrieval**

- bge-base is a general-domain English model, not trained on contracts.
- Inputs are cut at 512 tokens (our chunks stay under 400).
- The HNSW search over the whole corpus is approximate, and its recall loss is not yet measured. Per-contract searches are exact (Section 14.3).

**Cross-encoder**

- Trained on MS MARCO web search, not legal text.
- Logits are comparable only between candidates of the same query, not across queries.
- The cost grows linearly with `candidates`: 10 pairs took 109 ms here.

**Chunking**

- When a top-level marker is missed, children attach to the previous heading. Examples from the runs above: `RECITALS > 15.2 Termination > 15.2.5 …` (Coherus) and `4. > 14.3 Termination By BSP For Convenience` (eLandia).
- Some markers are missed, for example `Section 3.6 3.7 Force Majeure` (no punctuation between the numbers).
- Tables of contents produce boundaries at their numbers.
- 24 contracts have no detectable structure and are chunked by size.
- `max_tokens`, `overlap_tokens` and `min_tokens` are untuned.

**Documents**

- No OCR: scanned PDFs are rejected with `no_extractable_text`.
- pypdf's reading order for columns and tables is used as is.
- CUAD's JSON text has no page breaks, so page numbers exist only for PDFs we ingest ourselves.

**Engineering**

- Changing `hnsw_m` or `hnsw_ef_construction` takes effect only when the index is re-created. There is no separate re-index command yet; `cra embed --all` re-embeds as well.
- Single-user command-line tool with one database connection.
- All timings come from one machine, often while other work was running. They are observations, not benchmarks.

## 18. Concise revision notes

- **Goal.** Return the few chunks that answer a question, each with its exact location (document, character offsets, heading path, pages), so that later phases can quote and verify.
- **Chunking.** Cut at clause boundaries (EXHIBIT, ARTICLE, Section, decimal numbers, capital headings), keep heading paths, merge fragments, and split long clauses with overlap **inside** the clause only. `text` is an exact slice; `index_text` is the heading path + cleaned body. 34,264 chunks, max 400 tokens, 0 offset errors.
- **Run-on numbering.** A marker after a single space is accepted only if it continues the numbering and follows punctuation, a capital letter or a short Title Case heading.
- **BM25.** IDF × saturated, length-normalised term frequency. Lucene variant, k1 = 1.2, b = 0.75. Lowercase → regex tokens → 33 stopwords → Snowball stems. bm25s precomputes a sparse matrix, so a query is a sum of column slices (5–10 ms).
- **Embeddings.** bge-base-en-v1.5: BERT, CLS pooling, 768-d unit vectors. Instruction on queries only. Revision pinned. The config record is stored and checked before any search.
- **pgvector.** `<=>` = cosine distance; similarity = 1 − distance. HNSW (m = 16, ef_construction = 64, ef_search = 100) with iterative scans. Verify with `EXPLAIN ANALYZE`: HNSW for the corpus, exact for one contract.
- **Hybrid.** Run both retrievers (50 each), take the union by `chunk_id`, fuse, and keep both stages' evidence on every hit.
- **RRF.** Σ w/(k + rank), k = 60. Ranks, never raw scores. Deterministic ties.
- **Cross-encoder.** Reads query and chunk together and outputs a logit. Accurate but costs one pass per pair, so it re-scores only 30 candidates.
- **Engineering.** Lazy loading; validation before loading; atomic per-document writes; skip unchanged documents; bulk embedding + one index build; freshness and consistency guards; logs without contract text; `-v`, `--json`, `--explain` and `--show-sql` for visibility.
- **Tests.** 68 functional tests: 51 pure, 12 database, 5 model. All passed.
- **Not done.** No quality metrics, no generator, no RAG pipeline (Phases 1.2 onwards).

## 19. Interview questions with short answers

**1. Why clause-aware chunking instead of fixed-size windows?**
Contracts are organised by clause, and CUAD labels clause text. Fixed windows cut clauses in half and mix two clauses in one chunk. Clause chunks keep a whole right or obligation together and carry a heading path that helps retrieval.

**2. Why store both `text` and `index_text`?**
`text` is an exact slice of the source, needed for quotation verification and for matching CUAD offsets. `index_text` adds the heading path and removes noise such as page numbers and EDGAR lines, which helps search. Search uses one; citation uses the other.

**3. How does BM25 score a chunk?**
For each query term it multiplies the term's IDF (rare terms count more) by a term-frequency part that saturates and is normalised by chunk length, then sums over the query terms. Chunks with no query term score 0.

**4. What do k1 and b control?**
k1 controls how quickly repeated occurrences stop adding score; b controls how strongly long chunks are penalised. We use the Lucene defaults, 1.2 and 0.75.

**5. Give a query that BM25 handles badly.**
"Can either party end the agreement early without cause?" shares few stems with "termination for convenience". Negation is another case: "not" is a stopword. Dense retrieval and the cross-encoder are meant to cover these cases. Whether they do on CUAD is measured in Phase 1.2.

**6. Why normalise embeddings?**
For unit vectors, cosine similarity equals the dot product and depends only on direction. pgvector's `<=>` returns 1 − cosine, and we report the similarity.

**7. Why is the BGE instruction added only to queries?**
The model was trained that way: short queries get an instruction, passages do not. We pass it explicitly because the model's sentence-transformers config does not add it, and a test checks that it is applied exactly once.

**8. How do you stop someone comparing a query with vectors from a different model?**
The model, revision, dimension, normalisation and document prefix are stored when chunks are embedded, and the dense retriever compares them with the live config before every search. A mismatch raises an error that names the field and says to run `cra embed --all`.

**9. What is HNSW, and what do its parameters do?**
A layered proximity graph: the search walks greedily from a sparse top layer to the dense bottom layer. `m` is the number of links per node, `ef_construction` the candidate list while building, `ef_search` the candidate list while querying. Higher values give better recall at the cost of time and memory.

**10. Why can a filtered vector search return too few rows, and what did you do?**
Without iterative scans, HNSW collects `ef_search` candidates first and applies the `WHERE` filter afterwards, so few or no rows may match. pgvector 0.8's `iterative_scan = relaxed_order` keeps searching until enough rows pass the filter. A materialised CTE with an outer `ORDER BY` restores exact order. For one contract, PostgreSQL actually chose an exact B-tree plan.

**11. How do you know the index is used?**
`cra search dense … --explain` runs `EXPLAIN ANALYZE` on the exact SQL. Over the whole corpus it shows `Index Scan using chunks_embedding_hnsw_idx` (10.2 ms); for one contract it shows a Bitmap Index Scan on `document_id` plus a top-N sort.

**12. Why RRF rather than adding scores?**
BM25 scores are unbounded and depend on the query, while cosines sit in a narrow band. Their sum depends on the scales, not on relevance. RRF uses only ranks, which are comparable, and needs no per-query normalisation.

**13. What does k do in RRF?**
It flattens the difference between ranks. With k = 60, rank 1 is worth 1/61 and rank 10 is worth 1/70, so agreement between lists matters more than a single first place. With k = 0, first places dominate.

**14. Bi-encoder vs cross-encoder?**
A bi-encoder embeds query and chunk separately, so chunk vectors are precomputed and search is cheap. A cross-encoder reads them together, so it can model interactions between their words, but it needs one forward pass per pair. That is why it is used only to rerank a shortlist.

**15. Why raw logits, not probabilities?**
A sigmoid would not change the order, and logits make clear that the numbers are relative within one query, not calibrated probabilities.

**16. How do you keep the BM25 files in step with the database?**
The manifest stores a fingerprint, the MD5 of every chunk id and the MD5 of its index text, computed in SQL. Loading recomputes it and refuses a stale index with a message saying to run `cra index bm25`.

**17. Describe a real bug and how you found it.**
Full ingestion crashed with `DiskFull` while building the HNSW index. The error named a shared-memory segment of about 534 MB. Docker gives containers 64 MB of `/dev/shm`, and PostgreSQL's parallel index build places `maintenance_work_mem` (512 MB) in shared memory. Setting `shm_size: 1gb` fixed it; the vectors were already committed in batches, so only the index build had to be repeated.

**18. How is the work reproducible?**
`uv.lock` pins the packages, uv's managed Python 3.13.18 is the interpreter, model revisions are commit hashes, the Docker image tag is fixed, and the chunker fingerprint and BM25 manifest record the settings. Sorting and tie-breaking are deterministic.

**19. How will you evaluate this retriever?**
That is Phase 1.2, and its design is still to be agreed. One natural option: CUAD answers have character offsets in the same text we chunk, so a chunk can count as relevant when it overlaps a labelled answer span. That allows Recall@K, MRR and nDCG@K per method and per clause type, and exact vs HNSW search. No such numbers exist yet.

**20. Why PostgreSQL + pgvector and not a dedicated vector database?**
The project needs relational data anyway (documents, chunks, later reviews and approvals). One transactional store keeps chunks and vectors consistent, supports SQL filters and joins, and is inspectable with `EXPLAIN`. At 34k vectors, scale is not a concern.

**21. Why a local embedding model and not an API?**
No API key or per-call cost, no contract text leaves the machine, revisions can be pinned, and 768 dimensions fit pgvector's HNSW limit. The trade-off is that a larger or legal-domain model might retrieve better; Phase 1.2 can compare.

**22. What are the main limitations?**
No quality measurement yet; BM25 drops negations and splits some word families; general-domain embedding and reranking models; approximate global search; heading-path errors when a top-level marker is missed; no OCR.
