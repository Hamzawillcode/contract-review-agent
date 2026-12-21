"""Context preparation: turn evidence chunks into the numbered excerpt block the model reads.

    prepared = prepare_context(evidence, ContextSettings())
    prepared.block        # the text that goes into the prompt
    prepared.labels       # {"E1": "cuad-...#c0012", ...}
    prepared.dropped      # chunk ids removed by the token budget (never silently)

Design rules:
  * Short labels (E1, E2, ...) instead of chunk ids. The model copies a 2-character label, not a
    90-character id, and any label we did not hand out is detectably invalid. Code maps labels
    back to chunk ids, so every citation still resolves to a stored chunk.
  * The excerpt text is the chunk's ORIGINAL text (Chunk.text), the same text the verifier checks
    quotes against. index_text (heading header + cleaned body) is a search representation only.
  * Text is never cut mid-chunk. If the evidence exceeds the budget, whole chunks are dropped from
    the end of the ordered list and the drop is returned to the caller.
  * Duplicate chunk ids are removed (kept once, first position).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from contract_review.generation.schemas import EvidenceChunk

CHARS_PER_TOKEN = 4.0  # rough English estimate for budgeting; the API reports the real count


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


@dataclass(frozen=True)
class ContextSettings:
    order: str = "given"  # "given" | "document"
    include_headings: bool = True
    include_pages: bool = True
    include_document_title: bool = False
    remove_overlap: bool = False
    max_context_tokens: int = 12000

    def __post_init__(self) -> None:
        if self.order not in ("given", "document"):
            raise ValueError(f"context.order must be 'given' or 'document', not {self.order!r}")
        if self.max_context_tokens < 1:
            raise ValueError("context.max_context_tokens must be positive")


@dataclass
class PreparedContext:
    block: str
    labels: dict[str, str]  # label -> chunk_id, in prompt order
    chunks: dict[str, EvidenceChunk]  # label -> chunk (full original text, for verification)
    shown_text: dict[str, str]  # label -> text actually shown (differs only with remove_overlap)
    dropped: list[str] = field(default_factory=list)  # chunk ids dropped by the budget
    duplicates_removed: list[str] = field(default_factory=list)
    overlap_chars_removed: int = 0
    estimated_tokens: int = 0


def _header(label: str, chunk: EvidenceChunk, settings: ContextSettings) -> str:
    parts = [f"[{label}]"]
    if settings.include_document_title and chunk.document_title:
        parts.append(f"Document: {chunk.document_title}")
    if settings.include_headings and chunk.heading_path:
        parts.append(f"Section: {chunk.heading_path}")
    if settings.include_pages and chunk.page_start is not None:
        pages = str(chunk.page_start) if chunk.page_end in (None, chunk.page_start) else f"{chunk.page_start}-{chunk.page_end}"
        parts.append(f"Page: {pages}")
    return " | ".join(parts)


def prepare_context(evidence: Sequence[EvidenceChunk], settings: ContextSettings) -> PreparedContext:
    seen: set[str] = set()
    unique: list[EvidenceChunk] = []
    duplicates: list[str] = []
    for chunk in evidence:
        if chunk.chunk_id in seen:
            duplicates.append(chunk.chunk_id)
            continue
        seen.add(chunk.chunk_id)
        unique.append(chunk)
    if settings.order == "document":
        unique.sort(key=lambda c: (c.document_id, c.char_start))

    # Shown text per chunk; with remove_overlap, skip the prefix already shown by an earlier
    # chunk of the same document (consecutive clause parts overlap by up to 50 tokens).
    shown: list[str] = []
    overlap_removed = 0
    covered: dict[str, list[tuple[int, int]]] = {}
    for chunk in unique:
        text = chunk.text
        if settings.remove_overlap:
            start = chunk.char_start
            for a, b in covered.get(chunk.document_id, []):
                if a <= start < b:
                    start = max(start, b)
            if start >= chunk.char_end:
                start = chunk.char_start  # fully contained in an earlier chunk: show it whole
            cut = start - chunk.char_start
            if cut > 0:
                text = chunk.text[cut:]
                overlap_removed += cut
            covered.setdefault(chunk.document_id, []).append((chunk.char_start, chunk.char_end))
        shown.append(text)

    blocks: list[str] = []
    labels: dict[str, str] = {}
    chunks: dict[str, EvidenceChunk] = {}
    shown_text: dict[str, str] = {}
    dropped: list[str] = []
    used = 0
    for chunk, text in zip(unique, shown):
        label = f"E{len(labels) + 1}"
        body = f"{_header(label, chunk, settings)}\n{text.strip()}"
        cost = estimate_tokens(body)
        # Once one chunk does not fit, it and every later (lower-priority) chunk are dropped.
        # The first chunk is always kept whole, even if it alone exceeds the budget.
        if dropped or (used + cost > settings.max_context_tokens and labels):
            dropped.append(chunk.chunk_id)
            continue
        used += cost
        labels[label] = chunk.chunk_id
        chunks[label] = chunk
        shown_text[label] = text
        blocks.append(body)
    return PreparedContext(
        block="\n\n".join(blocks),
        labels=labels,
        chunks=chunks,
        shown_text=shown_text,
        dropped=dropped,
        duplicates_removed=duplicates,
        overlap_chars_removed=overlap_removed,
        estimated_tokens=used,
    )
