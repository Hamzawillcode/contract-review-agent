"""One place that builds the retrieval components from Settings.

Components are created lazily, so `cra search bm25` never loads a neural
model and `cra search dense` never loads the BM25 index. Model loading time
is recorded separately from query time so the two are never confused.

    service = RetrievalService(load_settings())
    result = service.search("rerank", "termination for convenience", top_k=5)
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from contract_review.config import Settings
from contract_review.models import RetrievalHit
from contract_review.storage.database import ChunkStore

METHODS = ("bm25", "dense", "hybrid", "rerank")


@dataclass
class SearchResult:
    method: str
    query: str
    hits: list[RetrievalHit]
    seconds: float  # query time only (models/indexes already loaded)
    trace: dict[str, Any] = field(default_factory=dict)


class RetrievalService:
    def __init__(self, settings: Settings, store: ChunkStore | None = None) -> None:
        self.settings = settings
        self._store = store
        self._embedder = None
        self._bm25 = None
        self._dense = None
        self._hybrid = None
        self._reranker = None
        self.load_seconds: dict[str, float] = {}

    def _timed_load(self, name: str, build):
        started = time.perf_counter()
        component = build()
        self.load_seconds[name] = time.perf_counter() - started
        return component

    @property
    def store(self) -> ChunkStore:
        if self._store is None:
            self._store = ChunkStore.open(self.settings.database)
            self._store.require_schema()
        return self._store

    @property
    def embedder(self):
        if self._embedder is None:
            from contract_review.retrieval.embedder import Embedder

            self._embedder = self._timed_load("embedding_model", lambda: Embedder(self.settings.embedding))
        return self._embedder

    @property
    def bm25(self):
        if self._bm25 is None:
            from contract_review.retrieval.bm25 import Bm25Retriever

            self._bm25 = self._timed_load(
                "bm25_index", lambda: Bm25Retriever.load(self.settings.paths.bm25_index_dir, self.settings.bm25, self.store)
            )
        return self._bm25

    def build_bm25_in_memory(self):
        """Build a BM25 index from the database with the CURRENT bm25 settings, in memory only.

        The evaluation uses this to try other BM25 settings (k1, b, stopwords, stemming)
        without overwriting the production index in data/indexes/bm25.
        """
        from contract_review.retrieval.bm25 import Bm25Analyzer, Bm25Index, Bm25Retriever

        def build():
            analyzer = Bm25Analyzer(self.settings.bm25)
            index = Bm25Index.build(self.store.corpus_rows(), analyzer, self.settings.bm25, self.store.corpus_fingerprint())
            return Bm25Retriever(index, analyzer, self.store)

        self._bm25 = self._timed_load("bm25_index_in_memory", build)
        self._hybrid = None  # a hybrid retriever built earlier would still hold the old BM25
        return self._bm25

    @property
    def dense(self):
        if self._dense is None:
            from contract_review.retrieval.dense import DenseRetriever

            self._dense = DenseRetriever(self.embedder, self.store, self.settings.dense)
        return self._dense

    @property
    def hybrid(self):
        if self._hybrid is None:
            from contract_review.retrieval.hybrid import HybridRetriever

            self._hybrid = HybridRetriever(self.bm25, self.dense, self.settings.hybrid)
        return self._hybrid

    @property
    def reranker(self):
        if self._reranker is None:
            from contract_review.retrieval.reranker import CrossEncoderReranker

            self._reranker = self._timed_load("cross_encoder", lambda: CrossEncoderReranker(self.settings.rerank))
        return self._reranker

    def describe_loaded(self) -> dict[str, Any]:
        """Devices and BM25 index manifest of the components loaded so far (for run records)."""
        return {
            "embedding_device": self._embedder.device if self._embedder is not None else None,
            "reranker_device": self._reranker.device if self._reranker is not None else None,
            "bm25_manifest": self._bm25.index.manifest if self._bm25 is not None else None,
        }

    def warm_up(self, method: str) -> None:
        """Load everything `method` needs, so search() timings exclude loading."""
        if method in ("bm25", "hybrid", "rerank"):
            self.bm25
        if method in ("dense", "hybrid", "rerank"):
            self.dense
        if method == "rerank":
            self.reranker

    def search(
        self,
        method: str,
        query: str,
        top_k: int | None = None,
        document_ids: Sequence[str] | None = None,
        candidates: int | None = None,
    ) -> SearchResult:
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        if not query.strip():
            raise ValueError("query is empty")
        if method == "rerank":  # validate before loading any model
            top_k = top_k or self.settings.rerank.top_k
            candidates = candidates or self.settings.rerank.candidates
            if candidates < top_k:
                raise ValueError(f"candidates ({candidates}) must be >= top_k ({top_k})")
        self.warm_up(method)
        trace: dict[str, Any] = {}
        started = time.perf_counter()
        if method == "bm25":
            top_k = top_k or self.settings.output.top_k
            hits = self.bm25.search(query, top_k, document_ids)
            trace["query_terms"] = self.bm25.analyzer.tokenize(query)
        elif method == "dense":
            top_k = top_k or self.settings.output.top_k
            hits = self.dense.search(query, top_k, document_ids)
        elif method == "hybrid":
            top_k = top_k or self.settings.output.top_k
            hits, hybrid_trace = self.hybrid.search(query, top_k, document_ids)
            trace["hybrid"] = hybrid_trace
        else:
            pool, hybrid_trace = self.hybrid.search(query, candidates, document_ids)
            hits = self.reranker.rerank(query, pool, top_k)
            trace["hybrid"] = hybrid_trace
            trace["candidates"] = pool
            trace["rerank_seconds"] = self.reranker.last_seconds
            trace["truncated_pairs"] = self.reranker.last_truncated
        return SearchResult(method=method, query=query, hits=hits, seconds=time.perf_counter() - started, trace=trace)

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
