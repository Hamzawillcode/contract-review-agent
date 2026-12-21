"""Dense (semantic) retrieval: query embedding -> pgvector nearest neighbours.

    query text --Embedder.embed_query--> 768-d unit vector
               --ChunkStore.vector_search--> SQL `ORDER BY embedding <=> $q LIMIT k`
               --> rows with cosine_distance --> RetrievalHit(dense_score = 1 - distance)

pgvector's `<=>` returns cosine DISTANCE (0 = same direction, 2 = opposite).
We report cosine SIMILARITY = 1 - distance, so a higher dense_score means
more similar, like every other score in RetrievalHit.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from contract_review.config import DenseSettings
from contract_review.models import RetrievalHit
from contract_review.retrieval.embedder import Embedder, check_consistency
from contract_review.storage.database import ChunkStore, hit_from_row

log = logging.getLogger(__name__)

EMBEDDING_CONFIG_KEY = "embedding_config"


class DenseRetriever:
    def __init__(self, embedder: Embedder, store: ChunkStore, settings: DenseSettings, check_config: bool = True) -> None:
        self.embedder = embedder
        self.store = store
        self.settings = settings
        if check_config:
            # Refuse to compare a query vector with vectors from a different model/revision.
            check_consistency(store.get_setting(EMBEDDING_CONFIG_KEY), embedder.config_record())

    def search(self, query: str, top_k: int = 10, document_ids: Sequence[str] | None = None) -> list[RetrievalHit]:
        return self.search_vector(self.embedder.embed_query(query), top_k, document_ids)

    def search_vector(self, vector: np.ndarray, top_k: int = 10, document_ids: Sequence[str] | None = None) -> list[RetrievalHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if top_k > self.settings.hnsw_ef_search and not self.settings.exact_search:
            # Without iterative scans HNSW returns at most ef_search rows; with them it keeps going,
            # but a too-small ef_search still makes results less accurate.
            log.warning("top_k=%d exceeds hnsw_ef_search=%d; consider raising dense.hnsw_ef_search", top_k, self.settings.hnsw_ef_search)
        rows = self.store.vector_search(vector, top_k, self.settings, document_ids)
        return [
            hit_from_row(row, dense_rank=rank, dense_score=1.0 - float(row["cosine_distance"]))
            for rank, row in enumerate(rows, start=1)
        ]

    def explain(self, query: str, top_k: int = 10, document_ids: Sequence[str] | None = None) -> str:
        """PostgreSQL's EXPLAIN ANALYZE for this query: shows whether the HNSW index was used."""
        return self.store.explain_vector_search(self.embedder.embed_query(query), top_k, self.settings, document_ids)
