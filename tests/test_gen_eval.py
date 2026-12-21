"""Phase 1.3 evaluation: normalisation, metrics (hand-computed), dataset helpers, scoring rules."""

from __future__ import annotations

import pytest

from contract_review.evaluation.generation import metrics as gm
from contract_review.evaluation.generation.dataset import GenInput, GenReference, answer_in_text, assert_no_reference_in_questions
from contract_review.evaluation.generation.normalize import canonical_dates, normalize_answer
from contract_review.evaluation.generation.questions import CLAUSE, QUESTIONS, SHORT
from contract_review.evaluation.generation.scoring import example_row


# ------------------------------------------------------------------ normalisation
def test_normalize_answer():
    assert normalize_answer("The State of New York.") == "state of new york"
    assert normalize_answer("thirty (30) days") == "30 day"
    assert normalize_answer("one hundred twenty (120) days") == "120 day"
    assert normalize_answer("BIOCEPT, INC. (“Biocept”)") == "biocept inc biocept"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("March 12, 1999", (1999, 3, 12)),
        ("the 1st day of April, 2018", (2018, 4, 1)),
        ("3/12/99", (1999, 3, 12)),
        ("12-23-2019", (2019, 12, 23)),
        ("[]/[]/2000", (2000, None, None)),
        ("April __, 2005", (2005, 4, None)),
        ("29/3/18", (2018, 3, 29)),
        ("17t h day of February 2016", (2016, 2, 17)),
    ],
)
def test_canonical_dates(text, expected):
    assert canonical_dates(text)[0] == expected


# ------------------------------------------------------------------ short-answer metrics (hand-computed)
def test_exact_match_and_f1():
    assert gm.exact_match("New York", "New York", "Governing Law") == 1.0
    assert gm.exact_match("the State of New York", "New York", "Governing Law") == 0.0  # EM penalises extra words
    # tokens: pred {state, of, new, york} vs ref {new, york}: P = 2/4, R = 2/2, F1 = 2*0.5*1/1.5 = 0.667
    assert gm.token_f1("the State of New York", "New York", "Governing Law") == pytest.approx(2 / 3)
    assert gm.exact_match("March 12, 1999", "3/12/99", "Agreement Date") == 1.0  # dates compared canonically
    # date tokens: pred {y1999, m3, d13} vs ref {y1999, m3, d12}: 2 common -> P = R = 2/3
    assert gm.token_f1("March 13, 1999", "3/12/99", "Agreement Date") == pytest.approx(2 / 3)
    assert gm.exact_match(None, "New York", "Governing Law") == 0.0 and gm.token_f1("", "x", "Parties") == 0.0


# ------------------------------------------------------------------ quote metrics
def _check(status, start=None, end=None, claim=0):
    return {"status": status, "doc_start": start, "doc_end": end, "claim_index": claim}


def test_quote_stats_on_span_and_coverage():
    checks = [_check("exact", 10, 20), _check("whitespace", 50, 60, 1), _check("fabricated", claim=1), _check("invalid_evidence_id", claim=2)]
    stats = gm.quote_stats(checks)
    assert (stats["citations"], stats["valid_ids"], stats["exact"], stats["verified"]) == (4, 3, 1, 2)
    spans = [{"start": 15, "end": 30}, {"start": 200, "end": 210}]
    assert gm.quote_on_span(checks, spans) == 0.5  # 1 of 2 verified quotes overlaps a span
    # span 1 visible and covered, span 2 not visible -> 1/1
    assert gm.span_coverage(checks, spans, [(0, 100)]) == 1.0
    assert gm.span_coverage(checks, spans, [(0, 100), (190, 220)]) == 0.5
    assert gm.span_coverage(checks, spans, [(500, 600)]) is None


def test_abstention_outcomes():
    assert gm.abstention_outcome("abstain", True) == "correct_abstention"
    assert gm.abstention_outcome("abstain", False) == "unsupported_answer"
    assert gm.abstention_outcome("answer", True) == "incorrect_abstention"
    assert gm.abstention_outcome("answer", False) == "correct_answer_attempt"


def test_judge_based_metrics():
    grounding = {
        "claims": [{"verdict": "supported"}, {"verdict": "partially_supported"}, {"verdict": "not_supported"}],
        "citations": [{"citation": "C1", "supports": "full"}, {"citation": "C2", "supports": "partial"}, {"citation": "C3", "supports": "full"}],
        "answer_relevance": 4,
    }
    assert gm.faithfulness(grounding) == pytest.approx(0.5)  # (1 + 0.5 + 0) / 3
    assert gm.has_unsupported_claim(grounding) is True
    assert gm.answer_relevance(grounding) == 0.75  # (4 - 1) / 4
    checks = [_check("exact", 0, 1, 0), _check("exact", 0, 1, 1), _check("fabricated", claim=1)]
    precision, coverage = gm.citation_scores(checks, grounding)
    # per citation: 1.0, 0.5, 0.0 (fabricated quote scores 0 even if "supports") -> precision 0.5
    # per claim: claim0 max 1.0, claim1 max(0.5, 0.0) = 0.5 -> coverage 0.75
    assert precision == pytest.approx(0.5) and coverage == pytest.approx(0.75)
    assert gm.correctness({"verdict": "partially_correct"}) == 0.5 and gm.faithfulness(None) is None


# ------------------------------------------------------------------ dataset helpers
def test_questions_cover_41_categories_with_two_types():
    assert len(QUESTIONS) == 41
    assert sum(t == SHORT for _, t in QUESTIONS.values()) == 7 and sum(t == CLAUSE for _, t in QUESTIONS.values()) == 34
    assert QUESTIONS["Expiration Date"][1] == CLAUSE  # its CSV answer is often a computed date


def test_answer_in_text_checks():
    assert answer_in_text("3/12/99", "dated as of March 12, 1999", "Agreement Date")["found"]
    assert not answer_in_text("7/7/99", "this 7th day of September, 1999", "Agreement Date")["found"]
    assert answer_in_text("[]/[]/2000", "this ____ day of ______, 2000", "Agreement Date")["found"]
    assert answer_in_text("successive 1 year", "renew for additional one (1) year periods", "Renewal Term")["found"]
    assert answer_in_text("30 days", "upon thirty (30) days notice", "Notice Period To Terminate Renewal")["found"]
    assert not answer_in_text("England", "governed by English law", "Governing Law")["found"]


def test_leak_check_rejects_questions_containing_references():
    item = GenInput("dev-001", "dev", "d", "Governing Law", "Is Delaware law governing?")
    ref = _reference(csv_answer="Delaware")
    with pytest.raises(ValueError):
        assert_no_reference_in_questions([item], [ref])
    assert_no_reference_in_questions([GenInput("dev-001", "dev", "d", "Governing Law", "Which law governs?")], [ref])


# ------------------------------------------------------------------ scoring rules
def _reference(answerable=True, answer_type="short", csv_answer="New York", relevant=("d#c1",), category="Governing Law"):
    return GenReference(
        example_id="dev-001", split="dev", document_id="d", category=category, answer_type=answer_type, answerable=answerable,
        oracle_kind="expert_chunks" if answerable else "retrieved_distractors",
        reference_short=csv_answer if answerable else None, reference_text=csv_answer if answerable else None,
        spans=({"start": 0, "end": 20, "text": "governed by New York"},) if answerable else (),
        relevant_chunk_ids=relevant if answerable else (), oracle_span_coverage=1.0 if answerable else None,
        cuad_question="Highlight ...", csv_answer=csv_answer if answerable else None,
    )


CHUNKS = {"d#c1": {"text": "This is governed by New York law.", "char_start": 0, "char_end": 33}, "d#c9": {"text": "Unrelated payment terms.", "char_start": 500, "char_end": 524}}


def _record(setting, shown, answerability="answered", short="New York"):
    output = None if answerability is None else {
        "answerability": answerability, "short_answer": short if answerability == "answered" else None, "answer": "a", "claims": [], "uncertainty": None,
    }
    attempt = {"output": output, "verification": {"checks": []}, "parse_error_kind": None if output else "no_json"}
    return {
        "example_id": "dev-001", "evidence_setting": setting, "evidence_chunk_ids": shown,
        "result": {"question": "q", "attempts": [attempt], "final_output": output, "final_verification": {"checks": []}, "final_index": 0 if output else None,
                   "usage": {"prompt_tokens": 100, "output_tokens": 20, "thoughts_tokens": 0, "total_tokens": 120, "calls": 1},
                   "seconds": {"generation": 1.0, "verification": 0.001, "reflection": 0.0, "total": 1.001}, "enforcement": [], "dropped_chunk_ids": []},
    }


def test_expected_behaviour_rules():
    # oracle + answerable -> answer
    row = example_row(_record("oracle", ["d#c1"]), _reference(), None, CHUNKS)
    assert row["expected"] == "answer" and row["outcome"] == "correct_answer_attempt" and row["em"] == 1.0
    # retrieved without the relevant chunk or the value -> abstain expected; answering is unsupported
    row = example_row(_record("retrieved", ["d#c9"]), _reference(), None, CHUNKS)
    assert row["expected"] == "abstain" and row["outcome"] == "unsupported_answer" and row["em"] is None
    # unanswerable -> abstain; abstaining is correct
    row = example_row(_record("oracle", ["d#c9"], "insufficient_evidence"), _reference(answerable=False), None, CHUNKS)
    assert row["outcome"] == "correct_abstention" and row["abstain_when_expected"] == 1.0
    # abstaining on an answerable example scores 0 correctness and counts as incorrect abstention
    row = example_row(_record("oracle", ["d#c1"], "insufficient_evidence"), _reference(), None, CHUNKS)
    assert row["outcome"] == "incorrect_abstention" and row["em"] == 0.0 and row["judge_correctness"] == 0.0
    # malformed output counts as no usable answer
    row = example_row(_record("oracle", ["d#c1"], None), _reference(), None, CHUNKS)
    assert row["final_output_valid"] == 0.0 and row["schema_valid_first"] == 0.0


def test_span_hit_needs_a_verified_quote_on_the_expert_span():
    def with_check(record, status, start, end):
        check = {"status": status, "doc_start": start, "doc_end": end}
        record["result"]["final_verification"] = {"checks": [check]}
        return record

    # verified quote overlapping the expert span (0-20) -> hit
    row = example_row(with_check(_record("oracle", ["d#c1"]), "exact", 5, 25), _reference(), None, CHUNKS)
    assert row["span_hit"] == 1.0
    # verified quote elsewhere -> miss; an unverified quote on the span -> miss
    assert example_row(with_check(_record("oracle", ["d#c1"]), "exact", 21, 30), _reference(), None, CHUNKS)["span_hit"] == 0.0
    assert example_row(with_check(_record("oracle", ["d#c1"]), "altered", None, None), _reference(), None, CHUNKS)["span_hit"] == 0.0
    # abstaining scores 0; no expert span visible (retrieved, wrong chunk) or unanswerable -> not in the population
    assert example_row(_record("oracle", ["d#c1"], "insufficient_evidence"), _reference(), None, CHUNKS)["span_hit"] == 0.0
    assert example_row(_record("retrieved", ["d#c9"]), _reference(), None, CHUNKS)["span_hit"] is None
    assert example_row(_record("oracle", ["d#c9"], "insufficient_evidence"), _reference(answerable=False), None, CHUNKS)["span_hit"] is None
