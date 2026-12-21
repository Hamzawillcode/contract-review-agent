"""Shared fixtures.

Database tests use a SEPARATE database, contract_review_test, created on the
project's own container (127.0.0.1:5434) and dropped afterwards, so tests
never touch the real `contract_review` data. They are skipped when the
container is not running.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from contract_review.config import load_settings

ROOT = Path(__file__).resolve().parents[1]
TEST_DB = "contract_review_test"
TEST_DIMENSION = 4  # synthetic 4-d vectors: exact, fast, no model needed


@pytest.fixture(scope="session")
def settings():
    return load_settings(root=ROOT)


@pytest.fixture(scope="session")
def test_db(settings):
    import psycopg

    try:
        conninfo = settings.database.conninfo("postgres")
        admin = psycopg.connect(conninfo, autocommit=True, connect_timeout=3)
    except (RuntimeError, psycopg.OperationalError) as exc:
        pytest.skip(f"PostgreSQL container not available: {exc}")
    with admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {TEST_DB}")
    yield TEST_DB
    with psycopg.connect(conninfo, autocommit=True) as admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")


@pytest.fixture
def store(settings, test_db):
    from contract_review.storage.database import ChunkStore

    chunk_store = ChunkStore.open(settings.database, dbname=test_db)
    chunk_store.reset()
    chunk_store.init_schema(TEST_DIMENSION, settings.dense)
    yield chunk_store
    chunk_store.close()
