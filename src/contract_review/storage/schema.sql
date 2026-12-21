-- Contract Review Agent: retrieval schema (PostgreSQL 17 + pgvector 0.8).
-- $dimension, $hnsw_m and $hnsw_ef_construction are filled in from
-- config/retrieval.toml by storage/database.py (as validated integers).

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per contract.
CREATE TABLE IF NOT EXISTS documents (
    document_id         TEXT PRIMARY KEY,
    title               TEXT NOT NULL,
    source              TEXT NOT NULL,              -- 'cuad' | 'file'
    source_format       TEXT NOT NULL,              -- 'cuad-json' | 'txt' | 'pdf'
    source_path         TEXT,
    sha256              TEXT NOT NULL,              -- hash of the document text (traceability, change detection)
    num_chars           INTEGER NOT NULL,
    num_pages           INTEGER,                    -- NULL when the source has no pages (CUAD text)
    chunker_fingerprint TEXT NOT NULL,              -- which chunking settings/code produced its chunks
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per chunk. `text` is an exact slice of the document text:
-- document_text[char_start:char_end] = text.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,                 -- '<document_id>#c0007'
    document_id  TEXT NOT NULL REFERENCES documents (document_id) ON DELETE CASCADE,
    chunk_index  INTEGER NOT NULL,
    text         TEXT NOT NULL,
    index_text   TEXT NOT NULL,                    -- what BM25 and the embedding model read
    char_start   INTEGER NOT NULL,
    char_end     INTEGER NOT NULL,
    page_start   INTEGER,
    page_end     INTEGER,
    heading_path TEXT,
    chunk_type   TEXT NOT NULL,
    token_count  INTEGER NOT NULL,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding    vector($dimension),              -- NULL until `cra embed` has run
    UNIQUE (document_id, chunk_index),
    CHECK (char_start >= 0 AND char_end > char_start)
);

-- Filtering to one contract ("search only this agreement") uses this B-tree index.
CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);

-- Approximate nearest-neighbour index for cosine distance (operator <=>).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = $hnsw_m, ef_construction = $hnsw_ef_construction);

-- Key/value settings that must stay consistent across runs, e.g. which
-- embedding model produced the stored vectors.
CREATE TABLE IF NOT EXISTS index_settings (
    key        TEXT PRIMARY KEY,
    value      JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
