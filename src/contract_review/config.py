"""Typed settings for the retrieval system.

Two sources, kept deliberately separate:
  * config/retrieval.toml - behaviour (chunk sizes, model names, top-K, RRF k).
    Safe to commit.
  * environment / .env    - database credentials. Never committed.

Usage:
    settings = load_settings()            # reads <project root>/config/retrieval.toml
    settings.chunking.max_tokens          # -> 400
    settings.database.conninfo()          # -> libpq connection string
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def find_project_root(start: Path | None = None) -> Path:
    """Walk upwards from `start` (default: cwd) to the folder holding pyproject.toml."""
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").exists() and (candidate / "config").is_dir():
            return candidate
    # Fall back to the source checkout this module lives in (src/contract_review/config.py).
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PathSettings:
    cuad_json: Path
    bm25_index_dir: Path


@dataclass(frozen=True)
class ChunkingSettings:
    max_tokens: int = 400
    overlap_tokens: int = 50
    min_tokens: int = 12
    token_counter: str = "embedding_model"
    include_heading_in_index_text: bool = True

    def __post_init__(self) -> None:
        if self.max_tokens < 32:
            raise ValueError("chunking.max_tokens must be >= 32")
        if not 0 <= self.overlap_tokens < self.max_tokens // 2:
            raise ValueError("chunking.overlap_tokens must be >= 0 and < max_tokens / 2")
        if not 0 <= self.min_tokens < self.max_tokens:
            raise ValueError("chunking.min_tokens must be >= 0 and < max_tokens")
        if self.token_counter not in {"embedding_model", "whitespace"}:
            raise ValueError("chunking.token_counter must be 'embedding_model' or 'whitespace'")


@dataclass(frozen=True)
class Bm25Settings:
    method: str = "lucene"
    k1: float = 1.2
    b: float = 0.75
    stemmer: str = "english"
    stopwords: str = "en"


@dataclass(frozen=True)
class EmbeddingSettings:
    model_name: str = "BAAI/bge-base-en-v1.5"
    revision: str | None = None
    dimension: int = 768
    query_prefix: str = ""
    document_prefix: str = ""
    normalize: bool = True
    batch_size: int = 32
    device: str = "auto"


@dataclass(frozen=True)
class DenseSettings:
    distance: str = "cosine"
    hnsw_m: int = 16
    hnsw_ef_construction: int = 64
    hnsw_ef_search: int = 100
    iterative_scan: str = "relaxed_order"
    exact_search: bool = False

    def __post_init__(self) -> None:
        if self.distance != "cosine":
            raise ValueError("Only cosine distance is implemented (dense.distance = 'cosine')")
        if self.iterative_scan not in {"off", "strict_order", "relaxed_order"}:
            raise ValueError("dense.iterative_scan must be off, strict_order or relaxed_order")


@dataclass(frozen=True)
class HybridSettings:
    bm25_top_k: int = 50
    dense_top_k: int = 50
    rrf_k: int = 60
    bm25_weight: float = 1.0
    dense_weight: float = 1.0


@dataclass(frozen=True)
class RerankSettings:
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    revision: str | None = None
    candidates: int = 20
    top_k: int = 5
    batch_size: int = 16
    max_length: int = 512
    device: str = "auto"


@dataclass(frozen=True)
class OutputSettings:
    top_k: int = 10
    preview_chars: int = 160


@dataclass(frozen=True)
class DatabaseSettings:
    host: str = "127.0.0.1"
    port: int = 5434
    user: str = "cra"
    password: str = field(default="", repr=False)  # repr=False: never printed in logs/tracebacks
    dbname: str = "contract_review"

    def conninfo(self, dbname: str | None = None) -> str:
        """libpq key=value connection string; make_conninfo quotes values safely."""
        from psycopg.conninfo import make_conninfo

        return make_conninfo(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            dbname=dbname or self.dbname,
        )

    @classmethod
    def from_env(cls) -> "DatabaseSettings":
        password = os.environ.get("POSTGRES_PASSWORD", "")
        if not password:
            raise RuntimeError(
                "POSTGRES_PASSWORD is not set. Copy .env.example to .env and set a password "
                "(see docker-compose.yml)."
            )
        return cls(
            host=os.environ.get("POSTGRES_HOST", "127.0.0.1"),
            port=int(os.environ.get("POSTGRES_PORT", "5434")),
            user=os.environ.get("POSTGRES_USER", "cra"),
            password=password,
            dbname=os.environ.get("CRA_DB_NAME", os.environ.get("POSTGRES_DB", "contract_review")),
        )


@dataclass(frozen=True)
class Settings:
    root: Path
    paths: PathSettings
    chunking: ChunkingSettings
    bm25: Bm25Settings
    embedding: EmbeddingSettings
    dense: DenseSettings
    hybrid: HybridSettings
    rerank: RerankSettings
    output: OutputSettings

    @property
    def database(self) -> DatabaseSettings:
        # Resolved lazily so that commands which never touch the database
        # (e.g. chunking a local file) work without credentials.
        return DatabaseSettings.from_env()


def load_settings(config_path: Path | None = None, root: Path | None = None) -> Settings:
    """Load config/retrieval.toml (or `config_path`) and the project's .env file."""
    root = root or find_project_root()
    load_dotenv(root / ".env", override=False)  # real environment variables win over .env
    config_path = config_path or root / "config" / "retrieval.toml"
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    paths = raw.get("paths", {})
    return Settings(
        root=root,
        paths=PathSettings(
            cuad_json=root / paths.get("cuad_json", "data/raw/cuad_v1/CUAD_v1/CUAD_v1.json"),
            bm25_index_dir=root / paths.get("bm25_index_dir", "data/indexes/bm25"),
        ),
        chunking=ChunkingSettings(**raw.get("chunking", {})),
        bm25=Bm25Settings(**raw.get("bm25", {})),
        embedding=EmbeddingSettings(**raw.get("embedding", {})),
        dense=DenseSettings(**raw.get("dense", {})),
        hybrid=HybridSettings(**raw.get("hybrid", {})),
        rerank=RerankSettings(**raw.get("rerank", {})),
        output=OutputSettings(**raw.get("output", {})),
    )


def resolve_device(requested: str) -> str:
    """'auto' -> 'mps' on Apple Silicon when available, else 'cpu'. Explicit values pass through."""
    if requested != "auto":
        return requested
    import torch  # imported lazily: torch is slow to import and not needed by BM25-only commands

    return "mps" if torch.backends.mps.is_available() else "cpu"
