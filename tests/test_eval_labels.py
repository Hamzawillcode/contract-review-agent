"""CUAD annotation parsing, character offsets, relevance rule and the contract-level split."""

import copy
import json

import pytest

from contract_review.evaluation.cuad_labels import (
    AnnotationError,
    AnswerSpan,
    merge_spans,
    parse_entries,
    parse_entry,
    parse_question,
)
from contract_review.evaluation.relevance import ChunkSpan, match_spans, overlap, relevant_chunk_ids
from contract_review.evaluation.splits import load_manifest, make_split, write_manifest

CATEGORIES = [f"Category {i:02d}" for i in range(41)]
CONTEXT = "MASTER AGREEMENT. 1. Term. Five years. 2. Law. This Agreement is governed by Delaware law. 3. Notice."


def question(category: str, details: str = "Some description") -> str:
    return f'Highlight the parts (if any) of this contract related to "{category}" that should be reviewed by a lawyer. Details: {details}'


def make_entry(title: str = "ACME_2020-EX-10-SUPPLY AGREEMENT", answers: dict | None = None) -> dict:
    answers = answers or {}
    qas = []
    for category in CATEGORIES:
        spans = answers.get(category, [])
        qas.append({
            "id": f"{title}__{category}",
            "question": question(category),
            "is_impossible": not spans,
            "answers": [{"text": CONTEXT[s:e], "answer_start": s} for s, e in spans],
        })
    return {"title": title, "paragraphs": [{"context": CONTEXT, "qas": qas}]}


LAW_START = CONTEXT.index("This Agreement")
LAW_END = CONTEXT.index(" 3.")
TERM = (CONTEXT.index("1. Term"), CONTEXT.index(" 2. Law"))


# ---------------------------------------------------------------------- parsing and offsets
def test_parse_question_extracts_category_and_description():
    assert parse_question(question("Governing Law", "Which state's law governs?")) == ("Governing Law", "Which state's law governs?")
    with pytest.raises(AnnotationError):
        parse_question("What is the governing law?")


def test_parse_entry_keeps_exact_offsets_and_multiple_spans():
    entry = make_entry(answers={"Category 03": [(LAW_START, LAW_END), TERM]})
    annotations = parse_entry(entry)
    assert len(annotations) == 41
    law = next(a for a in annotations if a.category == "Category 03")
    assert law.is_present and len(law.spans) == 2
    assert [s.start for s in law.spans] == sorted(s.start for s in law.spans)  # sorted by offset
    for span in law.spans:
        assert CONTEXT[span.start : span.end] == span.text  # the character-offset contract
    assert law.document_id == "cuad-acme-2020-ex-10-supply-agreement"  # same id as ingestion
    absent = next(a for a in annotations if a.category == "Category 00")
    assert not absent.is_present and absent.spans == ()


def test_offset_mismatch_and_inconsistent_flags_are_rejected():
    entry = make_entry(answers={"Category 03": [(LAW_START, LAW_END)]})
    broken = copy.deepcopy(entry)
    broken["paragraphs"][0]["qas"][3]["answers"][0]["answer_start"] += 1
    with pytest.raises(AnnotationError, match="does not match context"):
        parse_entry(broken)
    flagged = copy.deepcopy(entry)
    flagged["paragraphs"][0]["qas"][3]["is_impossible"] = True
    with pytest.raises(AnnotationError, match="is_impossible"):
        parse_entry(flagged)
    short = copy.deepcopy(entry)
    short["paragraphs"][0]["qas"].pop()
    with pytest.raises(AnnotationError, match="41"):
        parse_entry(short)


def test_answer_span_validation_and_merging():
    with pytest.raises(AnnotationError):
        AnswerSpan(5, 5, "")
    with pytest.raises(AnnotationError):
        AnswerSpan(0, 4, "abc")
    spans = [AnswerSpan(40, 80, "x" * 40), AnswerSpan(10, 50, "y" * 40), AnswerSpan(100, 120, "z" * 20)]
    assert merge_spans(spans) == [(10, 80), (100, 120)]


# ---------------------------------------------------------------------- relevance rule
CHUNKS = [ChunkSpan("d#c0", 0, 30), ChunkSpan("d#c1", 31, 60), ChunkSpan("d#c2", 61, 90)]


def test_overlap_is_half_open():
    assert overlap(0, 10, 5, 20) == 5
    assert overlap(0, 10, 10, 20) == 0  # touching ranges share no character
    assert overlap(0, 10, 20, 30) == 0
    assert overlap(5, 8, 0, 100) == 3


def test_relevant_chunks_inside_straddling_and_gap():
    inside = AnswerSpan(35, 50, "x" * 15)
    straddle = AnswerSpan(25, 40, "x" * 15)  # crosses the c0/c1 boundary
    gap = AnswerSpan(30, 31, "x")  # the single character between c0 and c1
    assert relevant_chunk_ids(CHUNKS, [inside]) == ["d#c1"]
    assert relevant_chunk_ids(CHUNKS, [straddle]) == ["d#c0", "d#c1"]
    assert relevant_chunk_ids(CHUNKS, [gap]) == []
    assert relevant_chunk_ids(CHUNKS, [AnswerSpan(65, 70, "x" * 5), inside]) == ["d#c1", "d#c2"]  # document order
    matches = match_spans(CHUNKS, [inside, straddle, gap])
    assert matches[0].contained_in == ("d#c1",) and not matches[0].split_across_chunks
    assert matches[1].split_across_chunks and matches[1].contained_in == ()
    assert not matches[2].matched


# ---------------------------------------------------------------------- split
TITLES = [f"T{i:03d}" for i in range(50)]
TEST = TITLES[:10]


def test_split_is_reproducible_disjoint_and_keeps_the_official_test_set(tmp_path):
    first = make_split(TITLES, TEST, seed=5, dev_size=10)
    assert first.splits == make_split(list(reversed(TITLES)), TEST, seed=5, dev_size=10).splits  # input order irrelevant
    assert first.splits != make_split(TITLES, TEST, seed=6, dev_size=10).splits
    assert first.splits["test"] == tuple(sorted(TEST))
    assert len(first.splits["dev"]) == 10 and len(first.splits["train"]) == 30
    assignment = first.split_of()
    assert len(assignment) == 50  # every contract in exactly one split
    write_manifest(first, tmp_path / "split.json")
    assert load_manifest(tmp_path / "split.json").splits == first.splits


def test_manifest_edits_and_double_assignment_are_detected(tmp_path):
    manifest = make_split(TITLES, TEST, seed=5, dev_size=10)
    path = tmp_path / "split.json"
    write_manifest(manifest, path)
    raw = json.loads(path.read_text())
    raw["splits"]["dev"].append(raw["splits"]["test"][0])
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="edited"):
        load_manifest(path)
    with pytest.raises(ValueError):
        make_split(TITLES, ["NOT-A-TITLE"], seed=1, dev_size=5)


# ---------------------------------------------------------------------- the real CUAD file
@pytest.fixture(scope="module")
def cuad_entries(settings):
    if not settings.paths.cuad_json.exists():
        pytest.skip("CUAD not downloaded")
    return json.loads(settings.paths.cuad_json.read_text(encoding="utf-8"))["data"]


def test_real_cuad_annotations(cuad_entries):
    annotations = parse_entries(cuad_entries)  # raises on any offset mismatch
    assert len(annotations) == 510 * 41
    present = [a for a in annotations if a.is_present]
    assert len(present) == 6702 and sum(len(a.spans) for a in present) == 13823
    assert len({a.category for a in annotations}) == 41


def test_committed_split_manifest_is_reproducible(settings, cuad_entries):
    from contract_review.evaluation.cli import OFFICIAL_TEST_JSON, SPLIT_MANIFEST
    from contract_review.evaluation.splits import official_test_titles

    committed = load_manifest(settings.root / SPLIT_MANIFEST)
    assert {k: len(v) for k, v in committed.splits.items()} == {"train": 306, "dev": 102, "test": 102}
    test_json = settings.root / OFFICIAL_TEST_JSON
    if not test_json.exists():
        pytest.skip("official CUAD test.json not downloaded")
    regenerated = make_split([e["title"] for e in cuad_entries], official_test_titles(test_json), seed=committed.seed)
    assert regenerated.splits == committed.splits
