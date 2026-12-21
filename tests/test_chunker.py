"""Clause-aware chunker: boundaries, heading paths, size limits, overlap, offsets, pages."""

import dataclasses

import pytest

from contract_review.chunking.clause_chunker import ClauseAwareChunker
from contract_review.chunking.tokens import WhitespaceTokenCounter
from contract_review.config import ChunkingSettings
from contract_review.models import PageSpan
from tests.helpers import SAMPLE_CONTRACT, make_document


def chunker(**overrides) -> ClauseAwareChunker:
    return ClauseAwareChunker(dataclasses.replace(ChunkingSettings(token_counter="whitespace"), **overrides), WhitespaceTokenCounter())


def test_offsets_are_exact_slices():
    doc = make_document()
    for chunk in chunker().chunk(doc):
        assert doc.text[chunk.char_start:chunk.char_end] == chunk.text


def test_heading_paths_and_heading_only_merge():
    chunks = chunker().chunk(make_document())
    paths = [c.heading_path for c in chunks]
    assert paths == [
        "MASTER SERVICES AGREEMENT",
        "ARTICLE 5 TERMINATION > 5.1 Term",
        "ARTICLE 5 TERMINATION > 5.2 Notice",
        "ARTICLE 6 GOVERNING LAW > 6.1 Governing Law",
    ]
    # The heading-only "ARTICLE 5 TERMINATION" unit is merged into 5.1, not emitted alone.
    assert chunks[1].text.startswith("ARTICLE 5 TERMINATION")
    # Index text carries the parent heading so BM25/embeddings see the context.
    assert chunks[2].index_text.startswith("ARTICLE 5 TERMINATION\n5.2 Notice.")
    assert all(c.chunk_type == "clause" for c in chunks[1:])


def test_run_on_numbering_is_split_but_inline_lists_and_amounts_are_not():
    text = (
        "The parties agree as follows: 1. Services. 1.1 Provision. Provider shall provide the Services described herein. "
        "1.2 Standard. Provider shall perform the Services with due care and the following: 1. The Recipient "
        "pays U.S. 2.5 Million Dollars. 2. Compensation. 2.1 Fees. Recipient shall pay all invoices within thirty days."
    )
    paths = [c.heading_path for c in chunker(min_tokens=0).chunk(make_document(text))]
    assert "1. Services > 1.1 Provision" in paths
    assert "1. Services > 1.2 Standard" in paths
    assert "2. Compensation > 2.1 Fees" in paths
    assert not any("2.5" in (p or "") for p in paths)  # an amount, not a clause
    assert sum(1 for p in paths if p and p.startswith("1. The")) == 0  # inline list item, out of sequence


def test_long_clause_is_split_with_overlap_inside_the_clause_only():
    sentences = " ".join(f"Sentence {i} of the indemnification clause describes one more obligation." for i in range(60))
    text = f"1. Indemnification. {sentences}\n\n2. Notices. All notices shall be in writing and delivered by courier."
    settings = dict(max_tokens=120, overlap_tokens=20)
    chunks = chunker(**settings).chunk(make_document(text))
    parts = [c for c in chunks if c.heading_path == "1. Indemnification"]
    assert len(parts) > 1 and all(c.chunk_type == "clause_part" for c in parts)
    assert all(c.token_count <= 120 for c in chunks)
    for first, second in zip(parts, parts[1:]):
        assert second.char_start < first.char_end  # consecutive parts of one clause overlap
    notice = next(c for c in chunks if c.heading_path == "2. Notices")
    assert notice.char_start >= parts[-1].char_end  # no overlap across clause boundaries
    # Later parts repeat the heading path so they stay interpretable on their own.
    assert all(p.index_text.startswith("1. Indemnification\n") for p in parts[1:])


def test_unstructured_fallback():
    text = "This letter confirms that the supplier will deliver the goods next week and the buyer will pay on receipt."
    chunks = chunker().chunk(make_document(text))
    assert len(chunks) == 1 and chunks[0].chunk_type == "unstructured" and chunks[0].heading_path is None


def test_page_numbers_follow_page_spans():
    page1 = "1. Term. This Agreement starts on the Effective Date and continues for three full years."
    page2 = "2. Payment. Customer shall pay every invoice within thirty days of the invoice date shown."
    text = page1 + "\n\n" + page2
    pages = [PageSpan(1, 0, len(page1)), PageSpan(2, len(page1) + 2, len(text))]
    chunks = chunker().chunk(make_document(text, pages=pages))
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (2, 2)]


def test_noise_lines_removed_from_index_text_but_kept_in_text():
    body = "3. Exclusivity. Distributor shall not sell competing products in the Territory during the Term."
    text = f"{body}\n\nSource: ACME CORP, 10-K, 3/1/2019\n\n4\n\n4. Notices. All notices shall be delivered in writing by courier."
    chunks = chunker().chunk(make_document(text))
    first = chunks[0]
    assert "Source:" in first.text and "Source:" not in first.index_text


def test_deterministic_and_fingerprint_tracks_settings():
    doc = make_document()
    assert chunker().chunk(doc) == chunker().chunk(doc)
    assert chunker().fingerprint == chunker().fingerprint
    assert chunker().fingerprint != chunker(max_tokens=300).fingerprint


def test_empty_document_gives_no_chunks():
    assert chunker().chunk(make_document("   \n  ")) == []


@pytest.mark.parametrize("bad", [dict(max_tokens=10), dict(overlap_tokens=300), dict(min_tokens=500), dict(token_counter="chars")])
def test_invalid_settings_rejected(bad):
    with pytest.raises(ValueError):
        ChunkingSettings(**bad)
