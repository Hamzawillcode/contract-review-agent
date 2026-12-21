"""Ingestion pipeline on the test database: per-document errors, skip-unchanged, embedding, BM25 freshness."""

import dataclasses
from functools import partial

import pytest

from contract_review.chunking.clause_chunker import ClauseAwareChunker
from contract_review.chunking.tokens import WhitespaceTokenCounter
from contract_review.config import Bm25Settings, ChunkingSettings
from contract_review.ingestion.loaders import load_document
from contract_review.ingestion.pipeline import embed_pending, ingest
from contract_review.retrieval.bm25 import Bm25Retriever, StaleIndexError, build_and_save
from contract_review.retrieval.embedder import EmbeddingConfigMismatch
from tests.helpers import SAMPLE_CONTRACT, FakeEmbedder

pytestmark = pytest.mark.db


@pytest.fixture
def files(tmp_path):
    (tmp_path / "msa.txt").write_text(SAMPLE_CONTRACT)
    (tmp_path / "nda.txt").write_text("1. Confidentiality. The Recipient shall keep all Confidential Information secret for five years.")
    (tmp_path / "empty.txt").write_text("")
    (tmp_path / "scan.docx").write_bytes(b"binary")
    return sorted(tmp_path.iterdir())


def sources(paths):
    return [(str(p), partial(load_document, p)) for p in paths]


def make_chunker(**overrides):
    return ClauseAwareChunker(dataclasses.replace(ChunkingSettings(token_counter="whitespace"), **overrides), WhitespaceTokenCounter())


def test_ingest_records_failures_and_continues(store, files):
    report = ingest(sources(files), store, make_chunker())
    assert (report.seen, report.ingested, report.unchanged) == (4, 2, 0)
    assert sorted(f["reason"] for f in report.failed) == ["empty", "unsupported_format"]
    assert report.chunks_written == store.stats()["chunks"] > 0


def test_unchanged_documents_are_skipped_unless_forced_or_settings_change(store, files):
    ingest(sources(files), store, make_chunker())
    assert ingest(sources(files), store, make_chunker()).unchanged == 2
    assert ingest(sources(files), store, make_chunker(), force=True).ingested == 2
    assert ingest(sources(files), store, make_chunker(max_tokens=200)).ingested == 2  # new chunker fingerprint


def test_embed_pending_stores_config_and_refuses_a_different_model(store, settings, files):
    ingest(sources(files), store, make_chunker())
    report = embed_pending(store, FakeEmbedder(), settings.dense)
    assert report.embedded == store.stats()["chunks"] and store.stats()["embedded"] == report.embedded
    assert embed_pending(store, FakeEmbedder(), settings.dense).embedded == 0  # nothing pending
    with pytest.raises(EmbeddingConfigMismatch):
        embed_pending(store, FakeEmbedder(revision="other"), settings.dense)
    assert embed_pending(store, FakeEmbedder(revision="other"), settings.dense, reembed_all=True).embedded == report.embedded


def test_bm25_index_goes_stale_when_chunks_change(store, files, tmp_path):
    ingest(sources(files), store, make_chunker())
    bm25_settings = Bm25Settings()
    build_and_save(store, bm25_settings, tmp_path / "bm25")
    retriever = Bm25Retriever.load(tmp_path / "bm25", bm25_settings, store)
    hits = retriever.search("terminate for convenience", top_k=3)
    assert hits and hits[0].heading_path == "ARTICLE 5 TERMINATION > 5.2 Notice"
    nda = next(p for p in files if p.name == "nda.txt")
    nda.write_text("1. Confidentiality. The Recipient shall keep all Confidential Information secret for ten years.")
    assert ingest(sources([nda]), store, make_chunker()).ingested == 1  # text changed -> re-chunked
    with pytest.raises(StaleIndexError):
        Bm25Retriever.load(tmp_path / "bm25", bm25_settings, store)
