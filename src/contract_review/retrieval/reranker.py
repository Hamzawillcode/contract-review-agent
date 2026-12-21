"""Cross-encoder reranking (cross-encoder/ms-marco-MiniLM-L-6-v2).

A bi-encoder (the dense retriever) embeds query and chunk SEPARATELY and
compares two vectors. A cross-encoder reads them TOGETHER as one input,

    [CLS] query tokens [SEP] chunk tokens [SEP]

so every query word can attend to every chunk word, and outputs one
relevance number. That is more precise but far too slow to run over all
34k CUAD chunks per query, so it only re-scores the few dozen candidates
that the cheaper retrievers found.

We load the model with an explicit identity activation, so rerank_score is
the model's raw LOGIT (higher = more relevant; unbounded; only meaningful for
ranking candidates of the same query). A sigmoid would map it into (0, 1)
without changing the order.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import replace

from contract_review.config import RerankSettings, resolve_device
from contract_review.models import RetrievalHit

log = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, settings: RerankSettings) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self.settings = settings
        self.device = resolve_device(settings.device)
        self.model = CrossEncoder(
            settings.model_name,
            revision=settings.revision,
            max_length=settings.max_length,
            device=self.device,
            activation_fn=torch.nn.Identity(),  # raw logits
        )
        self.last_truncated = 0
        self.last_seconds = 0.0
        log.info("Loaded cross-encoder %s on %s (max_length=%d)", settings.model_name, self.device, settings.max_length)

    def _count_truncated(self, query: str, passages: Sequence[str]) -> int:
        tokenizer = self.model.tokenizer
        lengths = [len(tokenizer(query, passage, truncation=False, verbose=False)["input_ids"]) for passage in passages]
        return sum(1 for n in lengths if n > self.settings.max_length)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not query.strip():
            raise ValueError("query is empty")
        if not passages:
            return []
        self.last_truncated = self._count_truncated(query, passages)
        if self.last_truncated:
            log.warning("%d of %d query+chunk pairs exceed %d tokens and were truncated", self.last_truncated, len(passages), self.settings.max_length)
        started = time.perf_counter()
        scores = self.model.predict(
            [(query, passage) for passage in passages],
            batch_size=self.settings.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        self.last_seconds = time.perf_counter() - started
        return [float(s) for s in scores]

    def rerank(self, query: str, hits: Sequence[RetrievalHit], top_k: int | None = None) -> list[RetrievalHit]:
        """Re-score `hits` with the cross-encoder and return the best `top_k`.

        The model sees each chunk's index_text (heading path + cleaned body): the same
        text BM25 and the embedding model indexed. All earlier stage fields are kept.
        Equal scores keep the incoming order (Python's sort is stable).
        """
        top_k = self.settings.top_k if top_k is None else top_k
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        scores = self.score(query, [hit.index_text for hit in hits])
        order = sorted(range(len(hits)), key=lambda i: -scores[i])
        return [
            replace(hits[i], rerank_rank=position, rerank_score=scores[i])
            for position, i in enumerate(order[:top_k], start=1)
        ]
