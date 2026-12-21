"""BM25 keyword retrieval with bm25s (Lucene variant).

Pipeline for every chunk (at index time) and every query (at search time):

    text -> lowercase -> regex word tokens (2+ word characters)
         -> drop English stopwords -> Snowball English stemming

    "The Agreement may be terminated upon notice"
    -> ['agreement', 'may', 'termin', 'upon', 'notic']

The SAME Bm25Analyzer object tokenizes both sides, so query and chunk terms
are always comparable. bm25s computes every (term, chunk) BM25 contribution
once at index time and stores them in a sparse matrix; a query then only
sums the rows for its terms (see the PDF for the formula and the source we
read in bm25s/scoring.py).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from contract_review.config import Bm25Settings
from contract_review.models import RetrievalHit
from contract_review.storage.database import ChunkStore, hit_from_row

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"(?u)\b\w\w+\b")  # same default as scikit-learn / bm25s
MANIFEST = "manifest.json"
INDEX_FORMAT_VERSION = 1


class StaleIndexError(RuntimeError):
    pass


# bm25s' English list (33 words) contains exactly two negations. Legal meaning often hangs on
# them ("shall NOT compete", "covenant NOT to sue", "NO assignment"), so Phase 1.2 tests a
# variant that keeps them. ("except", "unless", "without" are not in the list at all.)
NEGATIONS = frozenset({"no", "not"})
STOPWORD_OPTIONS = ("en", "en_keep_negations", "")


def stopword_list(name: str) -> frozenset[str]:
    from bm25s.stopwords import STOPWORDS_EN

    if name == "en":
        return frozenset(STOPWORDS_EN)
    if name == "en_keep_negations":
        return frozenset(STOPWORDS_EN) - NEGATIONS
    if name == "":
        return frozenset()
    raise ValueError(f"bm25.stopwords must be one of {STOPWORD_OPTIONS}, got {name!r}")


class Bm25Analyzer:
    def __init__(self, settings: Bm25Settings) -> None:
        self.settings = settings
        self.stopwords = stopword_list(settings.stopwords)
        self._stemmer = None
        if settings.stemmer:
            import Stemmer  # PyStemmer: C implementation of the Snowball stemmers

            self._stemmer = Stemmer.Stemmer(settings.stemmer)

    def tokenize(self, text: str) -> list[str]:
        tokens = [t for t in _TOKEN.findall(text.lower()) if t not in self.stopwords]
        return self._stemmer.stemWords(tokens) if self._stemmer else tokens

    def config(self) -> dict:
        return {"pattern": _TOKEN.pattern, "stopwords": self.settings.stopwords, "stemmer": self.settings.stemmer}


class Bm25Index:
    """A bm25s index plus the chunk_id / document_id of every row (row i = chunk_ids[i])."""

    def __init__(self, retriever, chunk_ids: list[str], document_ids: list[str], manifest: dict) -> None:
        self.retriever = retriever
        self.chunk_ids = chunk_ids
        self.document_ids = np.asarray(document_ids, dtype=object)
        self.manifest = manifest

    @classmethod
    def build(cls, rows: Sequence[tuple[str, str, str]], analyzer: Bm25Analyzer, settings: Bm25Settings, corpus_fingerprint: str) -> "Bm25Index":
        import bm25s

        if not rows:
            raise ValueError("Cannot build a BM25 index from an empty corpus; ingest documents first.")
        started = time.perf_counter()
        corpus_tokens = [analyzer.tokenize(index_text) for _, _, index_text in rows]
        retriever = bm25s.BM25(k1=settings.k1, b=settings.b, method=settings.method)
        retriever.index(corpus_tokens, show_progress=False)
        manifest = {
            "format_version": INDEX_FORMAT_VERSION,
            "corpus_fingerprint": corpus_fingerprint,
            "num_chunks": len(rows),
            "vocabulary_size": len(retriever.vocab_dict),
            "avg_tokens_per_chunk": round(sum(map(len, corpus_tokens)) / len(rows), 2),
            "bm25": {"method": settings.method, "k1": settings.k1, "b": settings.b},
            "analyzer": analyzer.config(),
            "build_seconds": round(time.perf_counter() - started, 2),
        }
        log.info("Built BM25 index: %d chunks, %d terms in %.1fs", len(rows), manifest["vocabulary_size"], manifest["build_seconds"])
        return cls(retriever, [r[0] for r in rows], [r[1] for r in rows], manifest)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(directory), show_progress=False)
        (directory / "chunk_ids.json").write_text(json.dumps({"chunk_ids": self.chunk_ids, "document_ids": list(self.document_ids)}))
        (directory / MANIFEST).write_text(json.dumps(self.manifest, indent=2))

    @classmethod
    def load(cls, directory: Path) -> "Bm25Index":
        import bm25s

        manifest_path = directory / MANIFEST
        if not manifest_path.exists():
            raise StaleIndexError(f"No BM25 index at {directory}. Build it with `cra index bm25`.")
        manifest = json.loads(manifest_path.read_text())
        ids = json.loads((directory / "chunk_ids.json").read_text())
        retriever = bm25s.BM25.load(str(directory), show_progress=False)
        return cls(retriever, ids["chunk_ids"], ids["document_ids"], manifest)

    def search(self, query_tokens: list[str], top_k: int, document_ids: Sequence[str] | None = None) -> list[tuple[str, float]]:
        """(chunk_id, raw BM25 score) pairs, best first. Chunks sharing no term with the query
        score exactly 0 and are NOT returned (BM25 has no evidence for them)."""
        if not query_tokens:
            return []
        mask = None
        if document_ids:
            # weight_mask multiplies each chunk's score: 1.0 = keep, 0.0 = exclude.
            mask = np.isin(self.document_ids, list(document_ids)).astype(np.float32)
        scores = self.retriever.get_scores(query_tokens, weight_mask=mask)
        candidates = np.flatnonzero(scores > 0)
        # Stable sort: equal scores keep index order, so results are deterministic.
        best = candidates[np.argsort(-scores[candidates], kind="stable")][:top_k]
        return [(self.chunk_ids[i], float(scores[i])) for i in best]


class Bm25Retriever:
    def __init__(self, index: Bm25Index, analyzer: Bm25Analyzer, store: ChunkStore) -> None:
        self.index = index
        self.analyzer = analyzer
        self.store = store

    @classmethod
    def load(cls, directory: Path, settings: Bm25Settings, store: ChunkStore, check_fresh: bool = True) -> "Bm25Retriever":
        index = Bm25Index.load(directory)
        analyzer = Bm25Analyzer(settings)
        if index.manifest.get("analyzer") != analyzer.config() or index.manifest.get("bm25") != {
            "method": settings.method, "k1": settings.k1, "b": settings.b
        }:
            raise StaleIndexError("BM25 settings changed since the index was built. Rebuild with `cra index bm25`.")
        if check_fresh and index.manifest.get("corpus_fingerprint") != store.corpus_fingerprint():
            raise StaleIndexError("The chunks in the database changed since the BM25 index was built. Rebuild with `cra index bm25`.")
        return cls(index, analyzer, store)

    def search(self, query: str, top_k: int = 10, document_ids: Sequence[str] | None = None) -> list[RetrievalHit]:
        tokens = self.analyzer.tokenize(query)
        log.debug("BM25 query terms after analysis: %s", tokens)
        if not tokens:
            log.warning("Query has no searchable terms after stopword removal; BM25 returns nothing")
            return []
        ranked = self.index.search(tokens, top_k, document_ids)
        rows = self.store.get_chunks([chunk_id for chunk_id, _ in ranked])
        return [
            hit_from_row(rows[chunk_id], bm25_rank=rank, bm25_score=score)
            for rank, (chunk_id, score) in enumerate(ranked, start=1)
        ]


def build_and_save(store: ChunkStore, settings: Bm25Settings, directory: Path) -> Bm25Index:
    index = Bm25Index.build(store.corpus_rows(), Bm25Analyzer(settings), settings, store.corpus_fingerprint())
    index.save(directory)
    return index
