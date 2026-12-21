"""Hybrid retriever with stand-in BM25/dense retrievers: union, fusion, field preservation."""

from contract_review.config import HybridSettings
from contract_review.retrieval.hybrid import HybridRetriever
from tests.helpers import make_hit


class StubRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, top_k, document_ids=None):
        self.calls.append((query, top_k, document_ids))
        return self.hits[:top_k]


def build(bm25_ids, dense_ids, **settings):
    bm25 = StubRetriever([make_hit(c, bm25_rank=i, bm25_score=10.0 - i) for i, c in enumerate(bm25_ids, start=1)])
    dense = StubRetriever([make_hit(c, dense_rank=i, dense_score=0.9 - i / 100) for i, c in enumerate(dense_ids, start=1)])
    return HybridRetriever(bm25, dense, HybridSettings(**settings)), bm25, dense


def test_union_fusion_and_preserved_stage_scores():
    hybrid, _, _ = build(["d#a", "d#b", "d#c"], ["d#c", "d#a", "d#d"])
    hits, trace = hybrid.search("termination for convenience", top_k=10)
    assert [h.chunk_id for h in hits] == ["d#a", "d#c", "d#b", "d#d"]
    a = hits[0]
    assert (a.bm25_rank, a.bm25_score, a.dense_rank) == (1, 9.0, 2)  # raw scores kept, never mixed
    assert a.rrf_rank == 1 and a.rrf_score == 1 / 61 + 1 / 62
    b = next(h for h in hits if h.chunk_id == "d#b")
    assert b.dense_rank is None and b.dense_score is None  # dense never saw it
    assert (trace.found_by_both, trace.bm25_only, trace.dense_only, trace.fused_candidates) == (2, 1, 1, 4)


def test_top_k_candidate_depths_and_document_filter_are_passed_through():
    hybrid, bm25, dense = build(["d#a", "d#b"], ["d#b", "d#c"], bm25_top_k=7, dense_top_k=9)
    hits, _ = hybrid.search("q", top_k=1, document_ids=["d"])
    assert len(hits) == 1
    assert bm25.calls == [("q", 7, ["d"])] and dense.calls == [("q", 9, ["d"])]


def test_one_retriever_empty():
    hybrid, _, _ = build([], ["d#x", "d#y"])
    hits, trace = hybrid.search("the of", top_k=5)  # e.g. a stopword-only query: BM25 returns nothing
    assert [h.chunk_id for h in hits] == ["d#x", "d#y"] and trace.bm25_only == 0
