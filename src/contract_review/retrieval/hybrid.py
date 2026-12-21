"""Hybrid retrieval: BM25 and dense search run independently, then RRF fuses the ranks.

    query -+-> Bm25Retriever.search  (top bm25_top_k) --+
           |                                            +--> reciprocal_rank_fusion --> top_k hits
           +-> DenseRetriever.search (top dense_top_k) -+

Each returned RetrievalHit keeps the fields of every stage that saw it
(bm25_rank/score, dense_rank/score) plus rrf_rank/score. A chunk found by only
one retriever has None in the other retriever's fields.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from contract_review.config import HybridSettings
from contract_review.models import RetrievalHit
from contract_review.retrieval.bm25 import Bm25Retriever
from contract_review.retrieval.dense import DenseRetriever
from contract_review.retrieval.fusion import reciprocal_rank_fusion

log = logging.getLogger(__name__)


@dataclass
class HybridTrace:
    """What happened inside one hybrid search (printed by `cra search hybrid -v`)."""

    bm25_hits: list[RetrievalHit] = field(default_factory=list)
    dense_hits: list[RetrievalHit] = field(default_factory=list)
    fused_candidates: int = 0
    found_by_both: int = 0
    bm25_only: int = 0
    dense_only: int = 0
    seconds: dict[str, float] = field(default_factory=dict)


class HybridRetriever:
    def __init__(self, bm25: Bm25Retriever, dense: DenseRetriever, settings: HybridSettings) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.settings = settings

    def search(
        self,
        query: str,
        top_k: int = 10,
        document_ids: Sequence[str] | None = None,
        bm25_top_k: int | None = None,
        dense_top_k: int | None = None,
    ) -> tuple[list[RetrievalHit], HybridTrace]:
        trace = HybridTrace()
        started = time.perf_counter()
        trace.bm25_hits = self.bm25.search(query, bm25_top_k or self.settings.bm25_top_k, document_ids)
        trace.seconds["bm25"] = time.perf_counter() - started

        started = time.perf_counter()
        trace.dense_hits = self.dense.search(query, dense_top_k or self.settings.dense_top_k, document_ids)
        trace.seconds["dense"] = time.perf_counter() - started

        started = time.perf_counter()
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
        trace.seconds["fusion"] = time.perf_counter() - started
        trace.fused_candidates = len(fused)
        trace.found_by_both = len(by_id_bm25.keys() & by_id_dense.keys())
        trace.bm25_only = len(by_id_bm25.keys() - by_id_dense.keys())
        trace.dense_only = len(by_id_dense.keys() - by_id_bm25.keys())
        log.debug(
            "hybrid: bm25=%d dense=%d both=%d fused=%d", len(trace.bm25_hits), len(trace.dense_hits), trace.found_by_both, len(fused)
        )
        return hits, trace
