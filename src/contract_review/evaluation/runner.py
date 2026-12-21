"""Run the retrieval configurations over evaluation queries.

The four configurations of the Phase 1.2 brief (names match `cra search`):

    A  bm25    query -> BM25                                   -> ranked chunks
    B  dense   query -> BGE query vector -> pgvector           -> ranked chunks
    C  hybrid  query -> BM25 + dense -> Reciprocal Rank Fusion -> ranked chunks
    D  rerank  query -> BM25 + dense -> RRF -> cross-encoder   -> ranked chunks

How one query is executed when C or D is requested: ONE call to the production
HybridRetriever.search() runs BM25 (depth hybrid.bm25_top_k) and dense (depth
hybrid.dense_top_k) and fuses them. Its trace holds the two input lists, which ARE
the A and B results, so A, B and C are guaranteed to see the same candidates.
D then re-scores the first rerank.candidates fused chunks with the production
CrossEncoderReranker, exactly like RetrievalService.search("rerank") does.
When only A or B is requested, that retriever runs alone, at the same depth.

Latency of each configuration, as the production code runs it (sequentially):
    A = bm25 ms     B = dense ms (query embedding + SQL)     C = A + B + fusion     D = C + rerank

Ground-truth isolation: this module never imports or reads ground truth. It
receives EvalQuery objects (no answer fields) and returns ranked chunk ids.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from contract_review.evaluation.dataset import EvalQuery

log = logging.getLogger(__name__)

SYSTEMS = ("bm25", "dense", "hybrid", "rerank")
SYSTEM_LABELS = {
    "bm25": "A: BM25",
    "dense": "B: Dense (BGE + pgvector)",
    "hybrid": "C: Hybrid (BM25 + dense, RRF)",
    "rerank": "D: Hybrid + cross-encoder",
}


@dataclass
class QueryResult:
    query_id: str
    lists: dict[str, list[tuple[str, float]]] = field(default_factory=dict)  # system -> [(chunk_id, score)]
    ms: dict[str, float] = field(default_factory=dict)  # stage -> milliseconds
    counts: dict[str, int] = field(default_factory=dict)

    def system_ms(self, system: str) -> float:
        ms = self.ms
        if system == "bm25":
            return ms["bm25"]
        if system == "dense":
            return ms["dense"]
        if system == "hybrid":
            return ms["bm25"] + ms["dense"] + ms["fusion"]
        if system == "rerank":
            return ms["bm25"] + ms["dense"] + ms["fusion"] + ms["rerank"]
        raise ValueError(system)

    def to_json(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "lists": {s: [[cid, round(score, 6)] for cid, score in hits] for s, hits in self.lists.items()},
            "ms": {k: round(v, 3) for k, v in self.ms.items()},
            "counts": self.counts,
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "QueryResult":
        return cls(raw["query_id"], {s: [(c, float(v)) for c, v in hits] for s, hits in raw["lists"].items()}, raw["ms"], raw["counts"])


def _check_systems(systems: Sequence[str]) -> tuple[str, ...]:
    unknown = [s for s in systems if s not in SYSTEMS]
    if unknown or not systems:
        raise ValueError(f"systems must be a non-empty subset of {SYSTEMS}, got {list(systems)}")
    return tuple(s for s in SYSTEMS if s in systems)


def run_query(service, query: EvalQuery, systems: Sequence[str], formulation: str) -> QueryResult:
    """Retrieve for one query with the production components held by `service` (a RetrievalService)."""
    if not isinstance(query, EvalQuery):
        raise TypeError("the runner accepts EvalQuery objects only (no ground truth)")
    systems = _check_systems(systems)
    text = query.text(formulation)
    document_ids = list(query.document_ids)
    hybrid_settings = service.settings.hybrid
    result = QueryResult(query.query_id)

    if "hybrid" in systems or "rerank" in systems:
        everything = hybrid_settings.bm25_top_k + hybrid_settings.dense_top_k  # keep every fused chunk
        fused, trace = service.hybrid.search(text, everything, document_ids)
        result.ms.update({stage: seconds * 1000 for stage, seconds in trace.seconds.items()})
        bm25_hits, dense_hits = trace.bm25_hits, trace.dense_hits
        result.counts.update(fused=trace.fused_candidates, found_by_both=trace.found_by_both)
        if "hybrid" in systems:
            result.lists["hybrid"] = [(h.chunk_id, h.rrf_score) for h in fused]
        if "rerank" in systems:
            pool = fused[: service.settings.rerank.candidates]
            started = time.perf_counter()
            reranked = service.reranker.rerank(text, pool, top_k=len(pool)) if pool else []
            result.ms["rerank"] = (time.perf_counter() - started) * 1000
            result.ms["rerank_model"] = service.reranker.last_seconds * 1000 if pool else 0.0
            result.counts.update(reranked=len(pool), truncated_pairs=service.reranker.last_truncated if pool else 0)
            result.lists["rerank"] = [(h.chunk_id, h.rerank_score) for h in reranked]
    else:
        bm25_hits = dense_hits = None
        if "bm25" in systems:
            started = time.perf_counter()
            bm25_hits = service.bm25.search(text, hybrid_settings.bm25_top_k, document_ids)
            result.ms["bm25"] = (time.perf_counter() - started) * 1000
        if "dense" in systems:
            started = time.perf_counter()
            dense_hits = service.dense.search(text, hybrid_settings.dense_top_k, document_ids)
            result.ms["dense"] = (time.perf_counter() - started) * 1000

    if "bm25" in systems:
        result.lists["bm25"] = [(h.chunk_id, h.bm25_score) for h in bm25_hits]
    if "dense" in systems:
        result.lists["dense"] = [(h.chunk_id, h.dense_score) for h in dense_hits]
    for name, hits in (("bm25", bm25_hits), ("dense", dense_hits)):
        if hits is not None:
            result.counts[name] = len(hits)
    return result


@dataclass
class RunTimings:
    load_seconds: dict[str, float] = field(default_factory=dict)
    cold_first_query_ms: float | None = None
    warmup_queries: int = 0
    measured_queries: int = 0
    wall_seconds: float = 0.0


def run_queries(
    service,
    queries: Sequence[EvalQuery],
    systems: Sequence[str],
    formulation: str = "cuad_question",
    warmup: int = 10,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[QueryResult], RunTimings]:
    """Run every query; the first `warmup` queries are run once beforehand and not recorded.

    Cold start = model/index loading (service.load_seconds) + the first warm-up query.
    Recorded queries are all "warm": models loaded, GPU kernels compiled, caches filled.
    """
    systems = _check_systems(systems)
    if not queries:
        raise ValueError("no queries to run")
    timings = RunTimings()
    started = time.perf_counter()
    for system in systems:
        service.warm_up(system)  # load models and indexes; recorded in service.load_seconds
    for index, query in enumerate(list(queries)[: max(warmup, 0)]):
        result = run_query(service, query, systems, formulation)
        if index == 0:
            timings.cold_first_query_ms = max(result.system_ms(s) for s in systems)
        timings.warmup_queries += 1
    results = []
    for index, query in enumerate(queries, start=1):
        results.append(run_query(service, query, systems, formulation))
        if progress:
            progress(index, len(queries))
    timings.measured_queries = len(results)
    timings.wall_seconds = time.perf_counter() - started
    timings.load_seconds = dict(service.load_seconds)
    return results, timings
