"""The evaluation runner against the REAL index (read-only): it must return exactly what the
production search path returns, and the dataset must line up with the stored chunks.

Needs the container, the ingested CUAD corpus, both models and `cra eval dataset`.
"""

import pytest

from contract_review.evaluation.cli import DATASET_DIR
from contract_review.evaluation.dataset import load_card, load_ground_truth, load_queries
from contract_review.evaluation.runner import run_query

pytestmark = [pytest.mark.db, pytest.mark.models]


@pytest.fixture(scope="module")
def service(settings):
    from contract_review.retrieval.service import RetrievalService
    from contract_review.storage.database import DatabaseError

    if not (settings.root / DATASET_DIR / "queries.jsonl").exists():
        pytest.skip("evaluation dataset not built (cra eval dataset)")
    try:
        svc = RetrievalService(settings)
        svc.store  # connects
    except (DatabaseError, RuntimeError) as exc:
        pytest.skip(f"database not available: {exc}")
    yield svc
    svc.close()


@pytest.fixture(scope="module")
def dev_queries(settings, service):
    queries = load_queries(settings.root / DATASET_DIR, split="dev", setting="contract")
    # A spread of categories and contracts, chosen by position so the test is deterministic.
    return [queries[i] for i in range(0, len(queries), max(1, len(queries) // 6))][:6]


def test_dataset_matches_the_indexed_corpus(settings, service):
    card = load_card(settings.root / DATASET_DIR)
    assert card["corpus_fingerprint"] == service.store.corpus_fingerprint()
    assert card["chunks_offset_checked"] == card["chunks_in_database"] == service.store.stats()["chunks"]


def test_runner_equals_production_search(settings, service, dev_queries):
    for query in dev_queries:
        text, docs = query.question, list(query.document_ids)
        result = run_query(service, query, ["bm25", "dense", "hybrid", "rerank"], "cuad_question")
        ids = {s: [cid for cid, _ in hits] for s, hits in result.lists.items()}
        hybrid = settings.hybrid
        assert ids["bm25"] == [h.chunk_id for h in service.search("bm25", text, hybrid.bm25_top_k, docs).hits]
        assert ids["dense"] == [h.chunk_id for h in service.search("dense", text, hybrid.dense_top_k, docs).hits]
        assert ids["hybrid"][:10] == [h.chunk_id for h in service.search("hybrid", text, 10, docs).hits]
        production = service.search("rerank", text, settings.rerank.top_k, docs, settings.rerank.candidates).hits
        assert ids["rerank"][: settings.rerank.top_k] == [h.chunk_id for h in production]
        assert set(ids["rerank"]) == set(ids["hybrid"][: settings.rerank.candidates])
        # Contract filter respected by every configuration.
        assert all(cid.split("#")[0] == query.document_ids[0] for hits in ids.values() for cid in hits)


def test_ground_truth_chunks_contain_the_expert_text(settings, service, dev_queries):
    truths = load_ground_truth(settings.root / DATASET_DIR)
    for query in dev_queries:
        truth = truths[query.query_id]
        rows = service.store.get_chunks(list(truth.relevant_chunk_ids))
        for span in truth.spans:
            for chunk_id in span["contained_in"]:
                row = rows[chunk_id]
                assert row["char_start"] <= span["start"] and span["end"] <= row["char_end"]
