"""Dense embeddings with sentence-transformers (BAAI/bge-base-en-v1.5 by default).

The same Embedder object embeds both chunks and queries, so the model,
revision and normalisation are guaranteed identical on both sides. The only
deliberate asymmetry is the BGE query instruction, which is prepended to
queries only (as the model authors recommend for short queries).

`config_record()` is stored in the database when chunks are embedded, and the
dense retriever compares it with the live config before every search, so a
query can never be compared against vectors from a different model.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from contract_review.config import EmbeddingSettings, resolve_device

log = logging.getLogger(__name__)

# Fields that must match between stored vectors and the query embedder.
# (query_prefix is query-side only, so changing it does not invalidate stored vectors.)
CONSISTENCY_FIELDS = ("model_name", "revision", "dimension", "normalize", "document_prefix")


class EmbeddingConfigMismatch(RuntimeError):
    pass


class Embedder:
    def __init__(self, settings: EmbeddingSettings) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import (torch): only when needed

        self.settings = settings
        self.device = resolve_device(settings.device)
        self.model = SentenceTransformer(settings.model_name, revision=settings.revision, device=self.device)
        actual = self.model.get_embedding_dimension()
        if actual != settings.dimension:
            raise EmbeddingConfigMismatch(
                f"{settings.model_name} produces {actual}-d vectors but embedding.dimension = {settings.dimension}"
            )
        log.info("Loaded %s on %s (dim=%d, max_seq_length=%d)", settings.model_name, self.device, actual, self.model.max_seq_length)

    def config_record(self) -> dict:
        return {
            "model_name": self.settings.model_name,
            "revision": self.settings.revision,
            "dimension": self.settings.dimension,
            "normalize": self.settings.normalize,
            "document_prefix": self.settings.document_prefix,
            "query_prefix": self.settings.query_prefix,
            "max_seq_length": self.model.max_seq_length,
        }

    def embed_documents(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        """Shape (len(texts), dimension), float32, unit length when normalize=true."""
        if not texts:
            return np.zeros((0, self.settings.dimension), dtype=np.float32)
        vectors = self.model.encode(
            list(texts),
            prompt=self.settings.document_prefix or None,
            batch_size=self.settings.batch_size,
            normalize_embeddings=self.settings.normalize,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return vectors.astype(np.float32, copy=False)

    def embed_query(self, query: str) -> np.ndarray:
        """Shape (dimension,). The BGE instruction is prepended via `prompt=`."""
        if not query.strip():
            raise ValueError("query is empty")
        vector = self.model.encode(
            [query],
            prompt=self.settings.query_prefix or None,
            normalize_embeddings=self.settings.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return vector.astype(np.float32, copy=False)


def check_consistency(stored: dict | None, live: dict) -> None:
    """Raise if the vectors in the database were made with a different embedding config."""
    if stored is None:
        raise EmbeddingConfigMismatch("No embedding config stored yet; run `cra embed` first.")
    differences = {f: (stored.get(f), live.get(f)) for f in CONSISTENCY_FIELDS if stored.get(f) != live.get(f)}
    if differences:
        details = ", ".join(f"{field}: stored={a!r} live={b!r}" for field, (a, b) in differences.items())
        raise EmbeddingConfigMismatch(
            f"Stored vectors were made with a different embedding config ({details}). "
            "Re-embed with `cra embed --all` or restore the original config."
        )
    if stored.get("query_prefix") != live.get("query_prefix"):
        log.warning("query_prefix differs from the one used when embedding (allowed: it is query-side only)")
