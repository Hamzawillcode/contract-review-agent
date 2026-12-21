"""The chunk relevance rule: which stored chunks count as correct answers to a query.

Rule (relevance-v1, binary):

    A chunk is RELEVANT to a (contract, category) query if its character range
    [char_start, char_end) overlaps at least one expert answer span of that query
    by at least one character. Every other chunk of the corpus is NOT relevant.

Why this rule:
  * Chunks and CUAD answers live in the same coordinate system (the CUAD context
    string), so relevance is decided by offsets alone: no text matching, no model,
    no human judgement added by us.
  * Chunks are trimmed of surrounding whitespace, so a one-character overlap always
    includes a real (non-space) character of the answer.
  * Measured on the 34,264 stored chunks: 98.5% of the 13,823 answer spans lie wholly
    inside one chunk, 1.4% are split across 2+ chunks, and 2 lie in text the chunker
    dropped (both document-title lines). Partial overlaps are rarely tiny (6 of 549
    are under 10 characters), so a stricter threshold would change almost nothing.
  * It is binary because CUAD marks spans, not degrees of relevance. Any grading
    (for example "contains the whole span = 2") would be our invention.

Spans that overlap no chunk are reported, never silently dropped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from contract_review.evaluation.cuad_labels import AnswerSpan

RELEVANCE_RULE = "relevance-v1: binary; relevant iff the chunk overlaps >= 1 character of an expert answer span"


@dataclass(frozen=True)
class ChunkSpan:
    chunk_id: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class SpanMatch:
    """How one answer span maps onto chunks."""

    span_index: int
    chunk_ids: tuple[str, ...]  # chunks overlapping the span, in document order
    contained_in: tuple[str, ...]  # chunks that contain the WHOLE span

    @property
    def matched(self) -> bool:
        return bool(self.chunk_ids)

    @property
    def split_across_chunks(self) -> bool:
        return self.matched and not self.contained_in


def overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Characters shared by [a_start, a_end) and [b_start, b_end). Touching ranges share 0."""
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def match_spans(chunks: Sequence[ChunkSpan], spans: Sequence[AnswerSpan]) -> list[SpanMatch]:
    """For every answer span: which chunks of the SAME contract overlap it or contain it."""
    ordered = sorted(chunks, key=lambda c: (c.char_start, c.char_end))
    matches = []
    for index, span in enumerate(spans):
        hits = [c for c in ordered if overlap(c.char_start, c.char_end, span.start, span.end) > 0]
        matches.append(
            SpanMatch(
                span_index=index,
                chunk_ids=tuple(c.chunk_id for c in hits),
                contained_in=tuple(c.chunk_id for c in hits if c.char_start <= span.start and span.end <= c.char_end),
            )
        )
    return matches


def relevant_chunk_ids(chunks: Sequence[ChunkSpan], spans: Sequence[AnswerSpan]) -> list[str]:
    """Chunk ids relevant under relevance-v1, in document order (no duplicates)."""
    seen: dict[str, None] = {}
    for match in match_spans(chunks, spans):
        for chunk_id in match.chunk_ids:
            seen.setdefault(chunk_id, None)
    order = {c.chunk_id: (c.char_start, c.char_end) for c in chunks}
    return sorted(seen, key=lambda cid: order[cid])
