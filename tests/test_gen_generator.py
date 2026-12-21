"""Phase 1.3 generator pipeline: generation, malformed output, reflection limits, runner isolation, judge."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from contract_review.evaluation.generation import runner as runner_module
from contract_review.evaluation.generation.judge import JudgeSettings, judge_example
from contract_review.evaluation.generation.runner import ExperimentConfig, load_experiment, load_outputs, run_generation
from contract_review.generation.generator import GroundedGenerator
from contract_review.generation.llm import FakeClient, LLMError, QuotaExhaustedError
from contract_review.generation.schemas import EvidenceChunk, GeneratorInput
from contract_review.generation.settings import load_generation_settings

GOV = "This Agreement shall be governed by the laws of the State of New York."
TERM = "Either party may terminate this Agreement on thirty (30) days' notice."
EVIDENCE = (
    EvidenceChunk(chunk_id="d#c1", document_id="d", text=GOV, char_start=0, char_end=len(GOV)),
    EvidenceChunk(chunk_id="d#c2", document_id="d", text=TERM, char_start=100, char_end=100 + len(TERM)),
)


def reply(quote: str = "the laws of the State of New York", label: str = "E1", answerability: str = "answered") -> dict:
    if answerability != "answered":
        return {"answerability": answerability, "short_answer": None, "answer": "The excerpts do not say.", "claims": [], "uncertainty": "missing"}
    return {
        "answerability": "answered",
        "short_answer": "New York",
        "answer": "New York law governs.",
        "claims": [{"statement": "New York law governs", "kind": "explicit", "citations": [{"evidence_id": label, "quote": quote}]}],
        "uncertainty": None,
    }


def make(replies, **overrides):
    settings = load_generation_settings(overrides=overrides)
    fake = FakeClient(replies)
    return GroundedGenerator(fake, settings), fake


QUESTION = GeneratorInput(question="Which law governs?", evidence=EVIDENCE, request_id="t-1")


def test_happy_path_one_call_and_verified_answer():
    generator, fake = make([reply()])
    result = generator.generate(QUESTION)
    assert len(fake.requests) == 1 and result.final_index == 0
    assert result.final_output.short_answer == "New York" and result.final_verification.passed
    assert result.evidence_ids == {"E1": "d#c1", "E2": "d#c2"}
    assert result.usage.calls == 1 and result.seconds["total"] >= result.seconds["generation"]
    request = fake.requests[0]
    assert request.response_schema is not None and "Which law governs?" in request.user
    assert "t-1" not in request.user  # request ids never reach the model


def test_prompt_mode_has_no_schema_and_describes_json():
    generator, fake = make([reply()], generator={"output_mode": "prompt", "prompt_version": "v1-baseline"})
    generator.generate(QUESTION)
    assert fake.requests[0].response_schema is None and "Return only a JSON object" in fake.requests[0].system


def test_malformed_output_is_recorded_not_raised():
    generator, _ = make(["Sure! New York law governs."])
    result = generator.generate(QUESTION)
    assert result.final_output is None and result.attempts[0].parse_error_kind == "no_json"


def test_insufficient_evidence_and_empty_evidence():
    generator, _ = make([reply(answerability="insufficient_evidence")])
    result = generator.generate(QUESTION)
    assert result.final_output.answerability == "insufficient_evidence" and result.final_verification.passed
    generator, fake = make([])
    empty = generator.generate(GeneratorInput(question="Which law governs?", evidence=()))
    assert empty.final_output.answerability == "insufficient_evidence" and fake.requests == [] and empty.attempts == []


def test_api_error_is_captured_and_quota_error_propagates():
    generator, _ = make([LLMError("Gemini API error 400")])
    result = generator.generate(QUESTION)
    assert result.final_output is None and "400" in result.error
    generator, _ = make([QuotaExhaustedError("daily")])
    with pytest.raises(QuotaExhaustedError):
        generator.generate(QUESTION)


def test_verifier_reflection_fixes_a_bad_quote_with_same_evidence():
    generator, fake = make([reply("the laws of New York"), reply()], reflection={"mode": "verifier", "max_revisions": 2})
    result = generator.generate(QUESTION)
    assert [a.kind for a in result.attempts] == ["generate", "revise"] and result.final_index == 1
    revise = fake.requests[1].user
    assert "does not appear in E1" in revise and GOV in revise and TERM in revise  # same evidence, problem listed
    assert result.original_output.claims[0].citations[0].quote == "the laws of New York"  # original kept
    assert result.seconds["reflection"] > 0 and result.usage.calls == 2


def test_reflection_is_bounded_even_if_never_fixed():
    bad = reply("the laws of New York")
    generator, fake = make([bad, bad, bad, bad], reflection={"mode": "verifier", "max_revisions": 2})
    result = generator.generate(QUESTION)
    assert len(fake.requests) == 3 and len(result.attempts) == 3  # 1 generation + max 2 revisions
    assert result.final_index == 2  # equally bad: the latest is kept


def test_reflection_not_triggered_when_verification_passes_and_off_mode():
    generator, fake = make([reply()], reflection={"mode": "verifier", "max_revisions": 3})
    assert len(generator.generate(QUESTION).attempts) == 1 and len(fake.requests) == 1
    generator, fake = make([reply("bad quote here xyz")], reflection={"mode": "off"})
    assert len(generator.generate(QUESTION).attempts) == 1


def test_reflection_keeps_better_earlier_attempt():
    # Request order: generation, critique (plain-text review), revision.
    generator, fake = make([reply(), "- the answer omits the conflict-of-laws carve-out", reply("invented text not in evidence")], reflection={"mode": "critique", "max_revisions": 1})
    result = generator.generate(QUESTION)
    assert len(fake.requests) == 3 and result.attempts[1].critique.startswith("- the answer omits")
    assert result.final_index == 0  # the revision broke a quote; the verified original is kept


def test_critique_no_problems_stops_without_revision():
    generator, fake = make([reply(), "NO PROBLEMS"], reflection={"mode": "critique", "max_revisions": 2})
    result = generator.generate(QUESTION)
    assert len(fake.requests) == 2 and len(result.attempts) == 1 and result.attempts[0].critique == "NO PROBLEMS"
    assert result.seconds["reflection"] > 0 and result.usage.calls == 2


def test_enforce_policy_changes_final_but_keeps_attempt():
    generator, _ = make([reply("governed by the laws of Delaware")], generator={"verification_policy": "enforce"})
    result = generator.generate(QUESTION)
    assert result.final_output.answerability == "insufficient_evidence" and result.enforcement
    assert result.attempts[0].output.answerability == "answered"


# ------------------------------------------------------------------ runner
def _tiny_dataset(directory: Path) -> None:
    directory.mkdir(parents=True)
    rows = [{"example_id": f"dev-00{i}", "split": "dev", "document_id": "d", "category": "Governing Law", "question": "Which law governs?", "question_source": "constructed"} for i in (1, 2)]
    (directory / "inputs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ev = [{"example_id": "dev-001", "oracle": ["d#c1"], "retrieved": ["d#c2", "d#c1"]}, {"example_id": "dev-002", "oracle": ["d#c2"], "retrieved": ["d#c2"]}]
    (directory / "evidence.jsonl").write_text("\n".join(json.dumps(r) for r in ev) + "\n")
    (directory / "references.jsonl").write_text('{"example_id": "dev-001", "reference_short": "SECRET-REFERENCE"}\n')
    (directory / "dataset_card.json").write_text('{"files_sha256": {}}')


def _lookup(ids):
    rows = {c.chunk_id: {**c.model_dump(), "chunk_type": "clause"} for c in EVIDENCE}
    return {i: rows[i] for i in ids}


def test_runner_uses_selected_evidence_resumes_and_never_reads_references(tmp_path):
    _tiny_dataset(tmp_path / "ds")
    config = ExperimentConfig(id="T01", title="t", split="dev", evidence=["retrieved"], retrieved_k=1)
    settings = load_generation_settings(overrides={"llm": {"max_concurrency": 1}})
    fake = FakeClient([reply(), reply()])
    run_dir = run_generation(config, "retrieved", fake, _lookup, tmp_path, settings, dataset_dir=tmp_path / "ds", runs_dir=tmp_path / "runs", progress=False)
    outputs = load_outputs(run_dir)
    assert {o["example_id"]: o["evidence_chunk_ids"] for o in outputs} == {"dev-001": ["d#c2"], "dev-002": ["d#c2"]}
    assert all("SECRET-REFERENCE" not in r.user and "SECRET-REFERENCE" not in r.system for r in fake.requests)
    run = json.loads((run_dir / "run.json").read_text())
    assert run["status"] == "complete" and run["model"] == settings.llm.model and "api_key" not in json.dumps(run).lower()
    again = run_generation(config, "retrieved", FakeClient([]), _lookup, tmp_path, settings, dataset_dir=tmp_path / "ds", runs_dir=tmp_path / "runs", progress=False)
    assert len(load_outputs(again)) == 2  # resumed: nothing re-generated


def test_runner_module_does_not_import_reference_loaders():
    tree = ast.parse(Path(runner_module.__file__).read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert not imported & {"load_references", "load_traces", "REFERENCES_FILE", "TRACE_FILE"}
    assert "references.jsonl" not in Path(runner_module.__file__).read_text()


def test_test_split_configs_must_be_marked_final(tmp_path):
    path = tmp_path / "x.toml"
    path.write_text('id = "X"\nsplit = "test"\n')
    with pytest.raises(ValueError, match="final"):
        load_experiment(path)
    path.write_text('id = "X"\nsplit = "test"\nfinal = true\nevidence = "oracle"\n')
    assert load_experiment(path).evidence == ["oracle"]


# ------------------------------------------------------------------ judge
def test_judge_hides_reference_from_grounding_call():
    grounding = {"claims": [{"claim": "NY law governs", "verdict": "supported", "evidence_ids": ["E1"], "reason": "r"}], "citations": [{"citation": "C1", "supports": "full"}], "answer_relevance": 5, "relevance_reason": "r", "missing_qualification": False, "missing_qualification_detail": None}
    fake = FakeClient([grounding, {"verdict": "correct", "reason": "same"}])
    record = judge_example(fake, JudgeSettings(model="judge-model"), "Which law governs?", reply(), {"E1": "d#c1"}, {"d#c1": GOV}, {"kind": "CUAD answer", "text": "REF-NEW-YORK"})
    assert "REF-NEW-YORK" not in fake.requests[0].user and GOV in fake.requests[0].user
    assert "REF-NEW-YORK" in fake.requests[1].user and GOV not in fake.requests[1].user
    assert 'C1. claim: New York law governs' in fake.requests[0].user
    assert record["grounding"]["n_generator_citations"] == 1 and record["correctness"]["verdict"] == "correct"
    assert fake.requests[0].temperature == 0.0 and fake.requests[0].model == "judge-model"


def test_judge_records_invalid_reply():
    fake = FakeClient(["not json"])
    record = judge_example(fake, JudgeSettings(), "q", reply(), {"E1": "d#c1"}, {"d#c1": GOV}, None)
    assert record["grounding"] is None and record["errors"]
