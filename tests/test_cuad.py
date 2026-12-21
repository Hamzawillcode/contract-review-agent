"""CUAD loader: uses the real CUAD_v1.json when downloaded (skipped otherwise)."""

import json

import pytest

from contract_review.ingestion.cuad import cuad_document, select_cuad_entries
from contract_review.ingestion.errors import EmptyDocumentError


@pytest.fixture(scope="module")
def cuad_path(settings):
    if not settings.paths.cuad_json.exists():
        pytest.skip("CUAD not downloaded (python3 -I scripts/download_cuad.py --dest data/raw)")
    return settings.paths.cuad_json


def test_all_510_contracts_with_unique_ids(cuad_path):
    entries = select_cuad_entries(cuad_path)
    assert len(entries) == 510
    ids = {cuad_document(e, cuad_path).document_id for e in entries}
    assert len(ids) == 510


def test_document_text_is_the_unmodified_context_and_has_no_labels(cuad_path):
    entry = select_cuad_entries(cuad_path, title_filter="LIMEENERGY")[0]
    doc = cuad_document(entry, cuad_path)
    assert doc.text == entry["paragraphs"][0]["context"]  # CUAD answer offsets refer to this string
    assert doc.metadata == {"cuad_title": entry["title"]}  # no ground-truth labels leak into the index
    answer = next(a for qa in entry["paragraphs"][0]["qas"] for a in qa["answers"])
    assert doc.text[answer["answer_start"]:answer["answer_start"] + len(answer["text"])] == answer["text"]


def test_limit_and_filter_are_deterministic(cuad_path):
    first = [e["title"] for e in select_cuad_entries(cuad_path, limit=3)]
    assert first == sorted(first) and first == [e["title"] for e in select_cuad_entries(cuad_path, limit=3)]


def test_empty_context_raises(tmp_path):
    path = tmp_path / "cuad.json"
    path.write_text(json.dumps({"data": [{"title": "Empty", "paragraphs": [{"context": "  ", "qas": []}]}]}))
    entry = select_cuad_entries(path)[0]
    with pytest.raises(EmptyDocumentError):
        cuad_document(entry, path)


def test_missing_file_explains_how_to_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_cuad.py"):
        select_cuad_entries(tmp_path / "missing.json")
