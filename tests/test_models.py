"""Real models (bge-base-en-v1.5 embedder, MiniLM cross-encoder). Functional checks only:
shapes, normalisation, determinism, prefixes, truncation, field preservation. No quality metrics."""

from dataclasses import replace

import numpy as np
import pytest

from contract_review.retrieval.embedder import Embedder
from contract_review.retrieval.reranker import CrossEncoderReranker
from tests.helpers import make_hit

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def embedder(settings):
    return Embedder(settings.embedding)


@pytest.fixture(scope="module")
def reranker(settings):
    return CrossEncoderReranker(settings.rerank)


def test_embeddings_are_768d_unit_vectors_and_deterministic(embedder):
    vectors = embedder.embed_documents(["5.2 Notice. Either party may terminate this Agreement.", "Governing law: Delaware."])
    assert vectors.shape == (2, 768) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    again = embedder.embed_documents(["5.2 Notice. Either party may terminate this Agreement."])
    assert np.allclose(vectors[0], again[0], atol=1e-5)


def test_query_prefix_is_applied_to_queries_only(embedder):
    query = "termination for convenience"
    as_query = embedder.embed_query(query)
    as_document = embedder.embed_documents([query])[0]
    assert as_query.shape == (768,)
    assert not np.allclose(as_query, as_document, atol=1e-3)  # the BGE instruction changes the query vector
    with_manual_prefix = embedder.embed_documents([embedder.settings.query_prefix + query])[0]
    assert np.allclose(as_query, with_manual_prefix, atol=1e-4)
    with pytest.raises(ValueError):
        embedder.embed_query("   ")


def test_config_record_describes_the_vectors(embedder, settings):
    record = embedder.config_record()
    assert record["model_name"] == settings.embedding.model_name and record["revision"] == settings.embedding.revision
    assert record["dimension"] == 768 and record["max_seq_length"] == 512


def test_reranker_returns_logits_and_keeps_earlier_stage_fields(reranker):
    hits = [
        replace(make_hit("d#pay", rrf_rank=1, rrf_score=0.03), index_text="Payment. Customer shall pay each invoice within 30 days."),
        replace(make_hit("d#law", rrf_rank=2, rrf_score=0.02), index_text="Governing Law. This Agreement is governed by the laws of Delaware."),
    ]
    ranked = reranker.rerank("Which law governs this agreement?", hits, top_k=2)
    assert [h.rerank_rank for h in ranked] == [1, 2]
    assert ranked[0].rerank_score >= ranked[1].rerank_score
    assert all(h.rrf_rank is not None for h in ranked)  # earlier stages untouched
    # Raw logits are unbounded (not squashed into 0..1).
    assert any(h.rerank_score < 0 or h.rerank_score > 1 for h in ranked)
    assert len(reranker.rerank("governing law", hits, top_k=1)) == 1


def test_reranker_edge_cases_and_truncation_count(reranker):
    assert reranker.rerank("governing law", [], top_k=5) == []
    with pytest.raises(ValueError):
        reranker.score("", ["text"])
    with pytest.raises(ValueError):
        reranker.rerank("q", [make_hit("d#a")], top_k=0)
    reranker.score("governing law", ["word " * 600, "short clause"])
    assert reranker.last_truncated == 1  # the 600-word passage exceeds 512 tokens
