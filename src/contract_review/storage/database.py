"""PostgreSQL + pgvector access: schema, documents, chunks, embeddings, vector search.

All SQL lives in this module, so every query the retriever sends to the
database can be read in one place. psycopg 3 sends parameters separately from
the SQL text (server-side binding), so values are never pasted into SQL
strings. pgvector's adapter (register_vector) converts numpy arrays to and
from the `vector` type.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from string import Template
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.rows import dict_row

from contract_review.config import DatabaseSettings, DenseSettings
from contract_review.models import Chunk, Document, RetrievalHit

log = logging.getLogger(__name__)

SCHEMA_TEMPLATE = Template((Path(__file__).with_name("schema.sql")).read_text(encoding="utf-8"))
HNSW_INDEX_NAME = "chunks_embedding_hnsw_idx"

# Columns every RetrievalHit needs: chunk fields (c) plus source metadata from documents (d).
_HIT_COLUMNS = (
    "c.chunk_id, c.document_id, c.chunk_index, c.text, c.index_text, c.heading_path, "
    "c.char_start, c.char_end, c.page_start, c.page_end, c.chunk_type, c.token_count, c.metadata, "
    "d.title AS document_title, d.source_path"
)
_HIT_FROM = "chunks c JOIN documents d ON d.document_id = c.document_id"


_VECTOR_LITERAL = re.compile(r"'\[[-0-9.e,]+\]'::vector")


class DatabaseError(RuntimeError):
    """Database is unreachable or not initialised; the message says what to run."""


def connect(settings: DatabaseSettings, dbname: str | None = None) -> psycopg.Connection:
    try:
        conn = psycopg.connect(settings.conninfo(dbname), row_factory=dict_row, connect_timeout=5)
    except psycopg.OperationalError as exc:
        raise DatabaseError(
            f"Cannot connect to PostgreSQL at {settings.host}:{settings.port} "
            f"(is the container running? `docker compose up -d`): {exc}"
        ) from exc
    try:
        register_vector(conn)  # teach psycopg the `vector` type (needs the extension)
    except psycopg.ProgrammingError:
        conn.rollback()
        log.debug("vector type not registered yet (extension missing); run `cra db init`")
    return conn


def hit_from_row(row: dict[str, Any], **scores: Any) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        chunk_index=row["chunk_index"],
        text=row["text"],
        index_text=row["index_text"],
        heading_path=row["heading_path"],
        char_start=row["char_start"],
        char_end=row["char_end"],
        page_start=row["page_start"],
        page_end=row["page_end"],
        chunk_type=row["chunk_type"],
        token_count=row.get("token_count"),
        document_title=row.get("document_title"),
        source_path=row.get("source_path"),
        metadata=row.get("metadata") or {},
        **scores,
    )


class ChunkStore:
    def __init__(self, conn: psycopg.Connection) -> None:
        self.conn = conn

    @classmethod
    def open(cls, settings: DatabaseSettings, dbname: str | None = None) -> "ChunkStore":
        return cls(connect(settings, dbname))

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def transaction(self) -> Iterator[psycopg.Cursor]:
        with self.conn.transaction(), self.conn.cursor() as cur:
            yield cur

    # ------------------------------------------------------------------ schema
    def init_schema(self, dimension: int, dense: DenseSettings) -> None:
        ddl = SCHEMA_TEMPLATE.substitute(
            dimension=int(dimension), hnsw_m=int(dense.hnsw_m), hnsw_ef_construction=int(dense.hnsw_ef_construction)
        )
        with self.transaction() as cur:
            cur.execute(ddl)
        register_vector(self.conn)
        existing = self.vector_dimension()
        if existing is not None and existing != dimension:
            raise DatabaseError(
                f"chunks.embedding is vector({existing}) but config says {dimension}. "
                "Changing the embedding model needs `cra db reset --yes` and re-ingestion."
            )

    def reset(self) -> None:
        with self.transaction() as cur:
            cur.execute("DROP TABLE IF EXISTS chunks, documents, index_settings CASCADE")

    def vector_dimension(self) -> int | None:
        with self.transaction() as cur:
            cur.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod) AS type
                FROM pg_attribute a
                WHERE a.attrelid = to_regclass('chunks') AND a.attname = 'embedding' AND NOT a.attisdropped
                """
            )
            row = cur.fetchone()
        if not row:
            return None
        return int(row["type"].removeprefix("vector(").removesuffix(")"))

    def require_schema(self) -> None:
        with self.transaction() as cur:
            cur.execute("SELECT to_regclass('chunks') IS NOT NULL AS ok")
            if not cur.fetchone()["ok"]:
                raise DatabaseError("Tables do not exist yet. Run `cra db init` first.")

    # ------------------------------------------------------------------ settings (key/value)
    def get_setting(self, key: str) -> Any | None:
        with self.transaction() as cur:
            cur.execute("SELECT value FROM index_settings WHERE key = %s", (key,))
            row = cur.fetchone()
        return row["value"] if row else None

    def put_setting(self, key: str, value: Any) -> None:
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO index_settings (key, value) VALUES (%s, %s)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()
                """,
                (key, json.dumps(value)),
            )

    # ------------------------------------------------------------------ documents + chunks
    def document_state(self, document_id: str) -> dict[str, Any] | None:
        with self.transaction() as cur:
            cur.execute(
                "SELECT document_id, sha256, chunker_fingerprint FROM documents WHERE document_id = %s", (document_id,)
            )
            return cur.fetchone()

    def save_document(self, document: Document, chunks: Sequence[Chunk], chunker_fingerprint: str) -> None:
        """Insert or replace one document and ALL its chunks in a single transaction.

        Replacing chunks wholesale (delete + insert) keeps chunk_index contiguous and
        avoids half-updated documents if anything fails part-way.
        """
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO documents (document_id, title, source, source_format, source_path, sha256,
                                       num_chars, num_pages, chunker_fingerprint, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (document_id) DO UPDATE SET
                    title = EXCLUDED.title, source = EXCLUDED.source, source_format = EXCLUDED.source_format,
                    source_path = EXCLUDED.source_path, sha256 = EXCLUDED.sha256, num_chars = EXCLUDED.num_chars,
                    num_pages = EXCLUDED.num_pages, chunker_fingerprint = EXCLUDED.chunker_fingerprint,
                    metadata = EXCLUDED.metadata, ingested_at = now()
                """,
                (
                    document.document_id, document.title, document.source, document.source_format,
                    document.source_path, document.sha256, len(document.text), document.num_pages,
                    chunker_fingerprint, json.dumps(document.metadata),
                ),
            )
            cur.execute("DELETE FROM chunks WHERE document_id = %s", (document.document_id,))
            cur.executemany(
                """
                INSERT INTO chunks (chunk_id, document_id, chunk_index, text, index_text, char_start, char_end,
                                    page_start, page_end, heading_path, chunk_type, token_count, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (
                        c.chunk_id, c.document_id, c.chunk_index, c.text, c.index_text, c.char_start, c.char_end,
                        c.page_start, c.page_end, c.heading_path, c.chunk_type, c.token_count, json.dumps(c.metadata),
                    )
                    for c in chunks
                ],
            )

    def resolve_document(self, reference: str) -> str:
        """Accept an exact document_id, or a case-insensitive substring of exactly one id/title."""
        with self.transaction() as cur:
            cur.execute("SELECT document_id FROM documents WHERE document_id = %s", (reference,))
            row = cur.fetchone()
            if row:
                return row["document_id"]
            cur.execute(
                """
                SELECT document_id FROM documents
                WHERE document_id ILIKE %(p)s OR title ILIKE %(p)s ORDER BY document_id LIMIT 6
                """,
                {"p": f"%{reference}%"},
            )
            rows = [r["document_id"] for r in cur.fetchall()]
        if len(rows) == 1:
            return rows[0]
        if not rows:
            raise LookupError(f"No document matches {reference!r}. List documents with `cra docs`.")
        raise LookupError(f"{reference!r} matches several documents, be more specific: {rows[:5]}")

    def list_documents(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.transaction() as cur:
            cur.execute(
                """
                SELECT d.document_id, d.title, d.source_format, d.num_chars, d.num_pages,
                       count(c.chunk_id) AS chunks, count(c.embedding) AS embedded
                FROM documents d LEFT JOIN chunks c USING (document_id)
                GROUP BY d.document_id ORDER BY d.document_id LIMIT %s
                """,
                (limit,),
            )
            return cur.fetchall()

    def document_chunks(self, document_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        with self.transaction() as cur:
            cur.execute(
                f"SELECT {_HIT_COLUMNS} FROM {_HIT_FROM} WHERE c.document_id = %s ORDER BY c.chunk_index LIMIT %s",
                (document_id, limit),
            )
            return cur.fetchall()

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        with self.transaction() as cur:
            cur.execute(f"SELECT {_HIT_COLUMNS} FROM {_HIT_FROM} WHERE c.chunk_id = ANY(%s)", (list(chunk_ids),))
            return {row["chunk_id"]: row for row in cur.fetchall()}

    def chunk_offsets(self, with_text: bool = False) -> list[dict[str, Any]]:
        """document_id, chunk_id, char_start, char_end (and text) of every chunk, in document order.
        Used by the evaluation to map expert answer spans onto chunks by character offsets."""
        columns = "document_id, chunk_id, chunk_index, char_start, char_end" + (", text" if with_text else "")
        with self.transaction() as cur:
            cur.execute(f"SELECT {columns} FROM chunks ORDER BY document_id, chunk_index")
            return cur.fetchall()

    def document_hashes(self) -> dict[str, dict[str, Any]]:
        """document_id -> sha256 of the stored text and the chunker fingerprint that produced its chunks."""
        with self.transaction() as cur:
            cur.execute("SELECT document_id, sha256, chunker_fingerprint FROM documents")
            return {r["document_id"]: r for r in cur.fetchall()}

    def corpus_rows(self) -> list[tuple[str, str, str]]:
        """(chunk_id, document_id, index_text) for every chunk, in a stable order (for BM25)."""
        with self.transaction() as cur:
            cur.execute("SELECT chunk_id, document_id, index_text FROM chunks ORDER BY chunk_id")
            return [(r["chunk_id"], r["document_id"], r["index_text"]) for r in cur.fetchall()]

    def corpus_fingerprint(self) -> str:
        """Hash of every chunk id + index text. Changes whenever the indexed corpus changes."""
        with self.transaction() as cur:
            cur.execute(
                """
                SELECT count(*) AS n,
                       coalesce(md5(string_agg(chunk_id || ':' || md5(index_text), ',' ORDER BY chunk_id)), '') AS h
                FROM chunks
                """
            )
            row = cur.fetchone()
        return f"{row['n']}:{row['h']}"

    def stats(self) -> dict[str, Any]:
        with self.transaction() as cur:
            cur.execute(
                """
                SELECT (SELECT count(*) FROM documents) AS documents,
                       (SELECT count(*) FROM chunks) AS chunks,
                       (SELECT count(*) FROM chunks WHERE embedding IS NOT NULL) AS embedded,
                       (SELECT pg_size_pretty(pg_total_relation_size('chunks'))) AS chunks_table_size,
                       (SELECT pg_size_pretty(pg_relation_size(to_regclass(%s)))) AS hnsw_index_size,
                       (SELECT extversion FROM pg_extension WHERE extname = 'vector') AS pgvector_version,
                       current_setting('server_version') AS postgres_version
                """,
                (HNSW_INDEX_NAME,),
            )
            return cur.fetchone()

    # ------------------------------------------------------------------ embeddings
    def chunks_without_embedding(self) -> list[tuple[str, str]]:
        with self.transaction() as cur:
            cur.execute("SELECT chunk_id, index_text FROM chunks WHERE embedding IS NULL ORDER BY chunk_id")
            return [(r["chunk_id"], r["index_text"]) for r in cur.fetchall()]

    def clear_embeddings(self) -> None:
        with self.transaction() as cur:
            cur.execute("UPDATE chunks SET embedding = NULL")

    def set_embeddings(self, chunk_ids: Sequence[str], vectors: np.ndarray) -> None:
        if len(chunk_ids) != len(vectors):
            raise ValueError("chunk_ids and vectors must have the same length")
        with self.transaction() as cur:
            cur.executemany(
                "UPDATE chunks SET embedding = %s WHERE chunk_id = %s",
                [(vector, chunk_id) for chunk_id, vector in zip(chunk_ids, vectors)],
            )

    def drop_vector_index(self) -> None:
        with self.transaction() as cur:
            cur.execute(sql.SQL("DROP INDEX IF EXISTS {}").format(sql.Identifier(HNSW_INDEX_NAME)))

    def create_vector_index(self, dense: DenseSettings) -> float:
        """(Re)build the HNSW index. Building once after a bulk load is much faster than
        updating the graph on every row update. Returns seconds taken."""
        started = time.perf_counter()
        with self.transaction() as cur:
            cur.execute("SET LOCAL maintenance_work_mem = '512MB'")
            cur.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {} ON chunks USING hnsw (embedding vector_cosine_ops) "
                    "WITH (m = {}, ef_construction = {})"
                ).format(sql.Identifier(HNSW_INDEX_NAME), sql.Literal(int(dense.hnsw_m)), sql.Literal(int(dense.hnsw_ef_construction)))
            )
        return time.perf_counter() - started

    # ------------------------------------------------------------------ vector search
    def _vector_query(self, document_ids: Sequence[str] | None) -> sql.Composed:
        where = sql.SQL("embedding IS NOT NULL")
        if document_ids:
            where = sql.SQL("{} AND document_id = ANY(%(doc_ids)s)").format(where)
        # The CTE finds the nearest chunk ids (this is where the HNSW index is used);
        # the outer query attaches the chunk data. MATERIALIZED + the final ORDER BY
        # restore exact distance order, which relaxed_order iterative scans may not keep.
        return sql.SQL(
            """
            WITH nearest AS MATERIALIZED (
                SELECT chunk_id, embedding <=> %(q)s AS cosine_distance
                FROM chunks
                WHERE {where}
                ORDER BY embedding <=> %(q)s
                LIMIT %(k)s
            )
            SELECT {columns}, n.cosine_distance
            FROM nearest n
            JOIN chunks c ON c.chunk_id = n.chunk_id
            JOIN documents d ON d.document_id = c.document_id
            ORDER BY n.cosine_distance, c.chunk_id
            """
        ).format(where=where, columns=sql.SQL(_HIT_COLUMNS))

    def _apply_search_settings(self, cur: psycopg.Cursor, dense: DenseSettings) -> None:
        # SET LOCAL lasts until the end of the current transaction only.
        cur.execute(sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(int(dense.hnsw_ef_search))))
        cur.execute(sql.SQL("SET LOCAL hnsw.iterative_scan = {}").format(sql.Literal(dense.iterative_scan)))
        if dense.exact_search:
            # Disables plain index scans (the only way HNSW can be used), forcing exact distances.
            cur.execute("SET LOCAL enable_indexscan = off")

    def vector_search(
        self, query_vector: np.ndarray, top_k: int, dense: DenseSettings, document_ids: Sequence[str] | None = None
    ) -> list[dict[str, Any]]:
        params = {"q": query_vector, "k": int(top_k), "doc_ids": list(document_ids) if document_ids else None}
        with self.transaction() as cur:
            self._apply_search_settings(cur, dense)
            cur.execute(self._vector_query(document_ids), params)
            return cur.fetchall()

    def explain_vector_search(
        self, query_vector: np.ndarray, top_k: int, dense: DenseSettings, document_ids: Sequence[str] | None = None
    ) -> str:
        """EXPLAIN ANALYZE of the exact SQL vector_search runs: shows whether HNSW or an exact scan was used."""
        params = {"q": query_vector, "k": int(top_k), "doc_ids": list(document_ids) if document_ids else None}
        with self.transaction() as cur:
            self._apply_search_settings(cur, dense)
            cur.execute(sql.SQL("EXPLAIN (ANALYZE, BUFFERS, COSTS OFF) ") + self._vector_query(document_ids), params)
            plan = "\n".join(row["QUERY PLAN"] for row in cur.fetchall())
        # The query vector is printed as 768 numbers; shorten it so the plan stays readable.
        return _VECTOR_LITERAL.sub(f"'[{len(query_vector)} numbers]'::vector", plan)

    def vector_search_sql(self, document_ids: Sequence[str] | None = None) -> str:
        """The vector-search SQL as text (for --show-sql); parameters appear as placeholders."""
        return self._vector_query(document_ids).as_string(self.conn)
