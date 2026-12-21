"""Core data types shared by ingestion, chunking, storage and retrieval.

Traceability rule: every Chunk points back to its Document through
`document_id` plus `char_start`/`char_end`, and

    document.text[chunk.char_start:chunk.char_end] == chunk.text

always holds. For CUAD, document.text is exactly the JSON `context` that the
CUAD labels' `answer_start` offsets refer to, so Phase 1.2 can match chunks to
labelled answers by character position.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PageSpan:
    """Where one page's text sits inside Document.text (pages are 1-based)."""

    page_number: int
    char_start: int
    char_end: int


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

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def num_pages(self) -> int | None:
        return len(self.pages) or None

    def page_at(self, offset: int) -> int | None:
        """1-based page containing character `offset`, or None when pages are unknown."""
        for page in self.pages:
            if page.char_start <= offset < page.char_end:
                return page.page_number
        if self.pages and offset >= self.pages[-1].char_end:
            return self.pages[-1].page_number
        return None


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<document_id>#c0007"
    document_id: str
    chunk_index: int
    text: str  # exact slice of Document.text (used for quoting / verification later)
    index_text: str  # what BM25 and the embedding model see: heading header + cleaned body
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    heading_path: str | None  # e.g. "ARTICLE 5 TERMINATION > 5.2 Notice"
    chunk_type: str  # "preamble" | "clause" | "clause_part" | "unstructured"
    token_count: int  # tokens in index_text (embedding-model tokenizer by default)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalHit:
    """A chunk plus the scores each retrieval stage gave it.

    Each stage writes its OWN fields; nothing is overwritten or mixed:
      bm25_score   raw BM25 score (unbounded, >= 0; only comparable within one query)
      dense_score  cosine similarity in [-1, 1] = 1 - pgvector cosine distance
      rrf_score    Reciprocal Rank Fusion score, sum of weight / (k + rank)
      rerank_score cross-encoder logit (unbounded; higher = more relevant)
    A field is None when that stage did not see the chunk.
    """

    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    index_text: str
    heading_path: str | None
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    chunk_type: str
    token_count: int | None = None
    document_title: str | None = None  # source metadata (from the documents table)
    source_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)  # chunk metadata: labels, kind, level, part/parts
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    rrf_rank: int | None = None
    rrf_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if not include_text:
            data.pop("text")
            data.pop("index_text")
        return data
