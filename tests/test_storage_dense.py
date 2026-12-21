"""PostgreSQL + pgvector storage and dense search, on the separate contract_review_test database.

Uses 4-dimensional hand-made vectors so expected cosine similarities are exact.
"""

import dataclasses

import numpy as np
import pytest

from contract_review.models import Chunk
from contract_review.retrieval.dense import EMBEDDING_CONFIG_KEY, DenseRetriever
from contract_review.retrieval.embedder import EmbeddingConfigMismatch
from contract_review.storage.database import DatabaseError
from tests.helpers import FakeEmbedder, make_document

pytestmark = pytest.mark.db


def save(store, document_id, n_chunks, title=None):
    text = " ".join(f"clause{i}" for i in range(n_chunks))
    doc = make_document(text, document_id=document_id, title=title or document_id)
    chunks, offset = [], 0
    for i, word in enumerate(text.split(" ")):
        start = text.index(word, offset)
        offset = start + len(word)
        chunks.append(Chunk(chunk_id=f"{document_id}#c{i:04d}", document_id=document_id, chunk_index=i, text=word,
                            index_text=word, char_start=start, char_end=offset, page_start=None, page_end=None,
                            heading_path=f"{i + 1}. Clause", chunk_type="clause", token_count=1))
    store.save_document(doc, chunks, chunker_fingerprint="test")
    return [c.chunk_id for c in chunks]


VECTORS = np.array([[1, 0, 0, 0], [0.8, 0.6, 0, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.float32)


def test_vector_search_returns_cosine_similarity_in_order(store, settings):
    ids = save(store, "doc-a", 4)
    store.set_embeddings(ids, VECTORS)
    dense = DenseRetriever(FakeEmbedder(), store, settings.dense, check_config=False)
    hits = dense.search_vector(np.array([1, 0, 0, 0], dtype=np.float32), top_k=4)
    assert [h.chunk_id for h in hits] == ids  # same, 36.9 degrees, orthogonal, opposite
    assert [round(h.dense_score, 6) for h in hits] == [1.0, 0.8, 0.0, -1.0]  # similarity = 1 - distance
    assert [h.dense_rank for h in hits] == [1, 2, 3, 4] and hits[0].bm25_score is None


def test_exact_search_gives_the_same_results(store, settings):
    ids = save(store, "doc-a", 4)
    store.set_embeddings(ids, VECTORS)
    query = np.array([0.6, 0.8, 0, 0], dtype=np.float32)
    approx = DenseRetriever(FakeEmbedder(), store, settings.dense, check_config=False).search_vector(query, 3)
    exact_settings = dataclasses.replace(settings.dense, exact_search=True)
    exact = DenseRetriever(FakeEmbedder(), store, exact_settings, check_config=False).search_vector(query, 3)
    assert [h.chunk_id for h in approx] == [h.chunk_id for h in exact]
    plan = store.explain_vector_search(query, 3, exact_settings)
    assert "chunks_embedding_hnsw_idx" not in plan  # exact mode never touches the HNSW index


def test_document_filter_and_null_embeddings(store, settings):
    a = save(store, "doc-a", 2)
    b = save(store, "doc-b", 2)
    store.set_embeddings(a + b[:1], VECTORS[:3])  # doc-b#c0001 has no embedding yet
    dense = DenseRetriever(FakeEmbedder(), store, settings.dense, check_config=False)
    hits = dense.search_vector(np.array([1, 0, 0, 0], dtype=np.float32), top_k=10, document_ids=["doc-b"])
    assert [h.chunk_id for h in hits] == ["doc-b#c0000"]


def test_save_document_replaces_chunks_and_fingerprint_changes(store):
    save(store, "doc-a", 4)
    before = store.corpus_fingerprint()
    save(store, "doc-a", 2)
    assert store.stats()["chunks"] == 2
    assert store.corpus_fingerprint() != before
    assert [r["chunk_index"] for r in store.document_chunks("doc-a")] == [0, 1]


def test_resolve_document(store):
    save(store, "cuad-acme-supply-agreement", 1, title="ACME Supply Agreement")
    save(store, "cuad-acme-license-agreement", 1, title="ACME License Agreement")
    assert store.resolve_document("cuad-acme-supply-agreement") == "cuad-acme-supply-agreement"
    assert store.resolve_document("license") == "cuad-acme-license-agreement"
    with pytest.raises(LookupError, match="several"):
        store.resolve_document("acme")
    with pytest.raises(LookupError, match="No document"):
        store.resolve_document("globex")


def test_schema_dimension_mismatch_is_refused(store, settings):
    assert store.vector_dimension() == 4
    with pytest.raises(DatabaseError, match="vector\\(4\\)"):
        store.init_schema(768, settings.dense)


def test_embedding_config_is_checked_before_dense_search(store, settings):
    with pytest.raises(EmbeddingConfigMismatch, match="No embedding config"):
        DenseRetriever(FakeEmbedder(), store, settings.dense)
    store.put_setting(EMBEDDING_CONFIG_KEY, FakeEmbedder(revision="rev-A").config_record())
    DenseRetriever(FakeEmbedder(revision="rev-A"), store, settings.dense)  # same config: fine
    with pytest.raises(EmbeddingConfigMismatch, match="revision"):
        DenseRetriever(FakeEmbedder(revision="rev-B"), store, settings.dense)


def test_invalid_top_k(store, settings):
    dense = DenseRetriever(FakeEmbedder(), store, settings.dense, check_config=False)
    with pytest.raises(ValueError):
        dense.search_vector(np.ones(4, dtype=np.float32), top_k=0)
