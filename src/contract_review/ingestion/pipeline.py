"""Ingestion pipeline: load -> chunk -> store -> embed -> (re)build indexes.

    source file / CUAD entry
      --load_document / cuad_document-->  Document (text + page spans)
      --ClauseAwareChunker.chunk-->        Chunks (exact offsets, heading paths)
      --ChunkStore.save_document-->        PostgreSQL rows (one transaction per document)
      --embed_pending-->                   chunks.embedding (pgvector), HNSW index
      --bm25.build_and_save-->             data/indexes/bm25/

Every document is processed independently: a DocumentError (empty, corrupted,
scanned, unsupported) is recorded in the report and the batch continues.
Logs contain ids, counts and error reasons, never contract text.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from contract_review.chunking.clause_chunker import ClauseAwareChunker
from contract_review.config import DenseSettings
from contract_review.ingestion.errors import DocumentError
from contract_review.models import Document
from contract_review.retrieval.dense import EMBEDDING_CONFIG_KEY
from contract_review.retrieval.embedder import Embedder, check_consistency
from contract_review.storage.database import ChunkStore

log = logging.getLogger(__name__)

# Above this many pending chunks, drop the HNSW index, load, then build it once:
# one bulk build is far faster than inserting thousands of vectors into the graph.
BULK_EMBED_THRESHOLD = 2000
EMBED_WRITE_BATCH = 1024


@dataclass
class IngestReport:
    seen: int = 0
    ingested: int = 0
    unchanged: int = 0
    chunks_written: int = 0
    chunk_kinds: dict[str, int] = field(default_factory=dict)
    over_limit_chunks: int = 0
    failed: list[dict[str, str]] = field(default_factory=list)  # {source, reason, detail}
    seconds: float = 0.0


@dataclass
class EmbedReport:
    embedded: int = 0
    seconds: float = 0.0
    chunks_per_second: float = 0.0
    index_rebuilt: bool = False
    index_seconds: float = 0.0
    device: str = ""


def ingest(
    sources: Iterable[tuple[str, Callable[[], Document]]],
    store: ChunkStore,
    chunker: ClauseAwareChunker,
    force: bool = False,
) -> IngestReport:
    """`sources` yields (label, load_fn) pairs; load_fn() returns a Document or raises DocumentError."""
    report = IngestReport()
    started = time.perf_counter()
    fingerprint = chunker.fingerprint
    for label, load in sources:
        report.seen += 1
        try:
            document = load()
        except DocumentError as exc:
            report.failed.append({"source": label, "reason": exc.reason, "detail": exc.detail})
            log.warning("skipped %s: %s (%s)", label, exc.reason, exc.detail)
            continue
        state = store.document_state(document.document_id)
        if (
            not force
            and state is not None
            and state["sha256"] == document.sha256
            and state["chunker_fingerprint"] == fingerprint
        ):
            report.unchanged += 1
            log.debug("unchanged: %s", document.document_id)
            continue
        chunks, chunk_report = chunker.chunk_with_report(document)
        if not chunks:
            report.failed.append({"source": label, "reason": "no_chunks", "detail": "chunker produced no chunks"})
            continue
        store.save_document(document, chunks, fingerprint)
        report.ingested += 1
        report.chunks_written += len(chunks)
        report.over_limit_chunks += chunk_report.over_limit
        for kind, count in chunk_report.kinds.items():
            report.chunk_kinds[kind] = report.chunk_kinds.get(kind, 0) + count
        log.info(
            "ingested %s: %d chars, %d boundaries, %d chunks", document.document_id, len(document.text), chunk_report.boundaries, len(chunks)
        )
    report.seconds = time.perf_counter() - started
    return report


def embed_pending(store: ChunkStore, embedder: Embedder, dense: DenseSettings, reembed_all: bool = False) -> EmbedReport:
    """Embed every chunk whose embedding is NULL and make sure the HNSW index exists.

    The embedding config (model, revision, dimension, prefixes) is stored in
    index_settings; embedding with a different config is refused unless
    reembed_all clears every vector first.
    """
    report = EmbedReport(device=embedder.device)
    live = embedder.config_record()
    stored = store.get_setting(EMBEDDING_CONFIG_KEY)
    if reembed_all:
        store.clear_embeddings()
        store.put_setting(EMBEDDING_CONFIG_KEY, live)
    elif stored is None:
        store.put_setting(EMBEDDING_CONFIG_KEY, live)
    else:
        check_consistency(stored, live)

    pending = store.chunks_without_embedding()
    if not pending:
        log.info("no chunks need embedding")
        report.index_seconds = store.create_vector_index(dense)  # no-op if it exists
        return report

    bulk = len(pending) >= BULK_EMBED_THRESHOLD
    if bulk:
        log.info("bulk load of %d chunks: dropping the HNSW index, it is rebuilt once at the end", len(pending))
        store.drop_vector_index()
    started = time.perf_counter()
    for offset in range(0, len(pending), EMBED_WRITE_BATCH):
        batch = pending[offset : offset + EMBED_WRITE_BATCH]
        vectors = embedder.embed_documents([text for _, text in batch])
        store.set_embeddings([chunk_id for chunk_id, _ in batch], vectors)
        done = offset + len(batch)
        elapsed = time.perf_counter() - started
        log.info("embedded %d/%d chunks (%.0f chunks/s)", done, len(pending), done / elapsed if elapsed else 0.0)
    report.embedded = len(pending)
    report.seconds = time.perf_counter() - started
    report.chunks_per_second = report.embedded / report.seconds if report.seconds else 0.0
    report.index_seconds = store.create_vector_index(dense)
    report.index_rebuilt = bulk
    log.info("HNSW index ready in %.1fs", report.index_seconds)
    return report
