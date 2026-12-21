"""LLM-as-a-judge for the generator evaluation. Its scores are model judgements, not ground truth.

Two calls per answered example, kept separate so the reference cannot bias the grounding check:

  1. GROUNDING (reference-free). Sees: the question, the SAME excerpts the generator saw, the
     generated answer and its citations. Does NOT see the reference answer.
       * splits the answer into atomic claims and labels each supported / partially_supported /
         not_supported by the excerpts                     -> faithfulness
       * labels each generator citation: does its quote support its claim? full / partial / none
                                                           -> citation precision and coverage
       * rates how directly the answer addresses the question (1-5) -> answer relevance
       * flags a condition, exception or limit that the excerpts attach but the answer omits
  2. CORRECTNESS (reference-based). Sees: the question, the reference (CUAD's short answer, or the
     expert-highlighted clause text) and the generated answer. Does NOT see the excerpts.
       * correct / partially_correct / incorrect           -> answer correctness

Abstentions (insufficient_evidence) are not sent to the judge: whether abstaining was right is
decided from the labels (see scoring.py), and an abstention makes no claims to check.

Known judge biases (see the PDF): self-preference when the judge and generator share a model
family, leniency towards fluent text, sensitivity to answer length, position effects in long
inputs. Mitigations here: temperature 0, a fixed rubric with definitions, structured output,
reference hidden from the grounding call, and a manual agreement check on sampled verdicts.
"""

from __future__ import annotations

import json
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from contract_review.generation.llm import LLMClient, LLMRequest, QuotaExhaustedError, LLMError
from contract_review.generation.parsing import extract_json_object

JUDGE_FILE = "judge.jsonl"
JUDGE_PROMPT_VERSION = "judge-v1"


# --------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class JudgeSettings:
    model: str = "gemini-2.5-pro"
    temperature: float = 0.0
    max_output_tokens: int = 8192
    thinking_budget: int | None = None  # None: the model's default
    thinking_level: str = ""
    seed: int | None = 7
    max_concurrency: int = 4

    def fingerprint(self) -> dict[str, Any]:
        return {**asdict(self), "prompt_version": JUDGE_PROMPT_VERSION}


def load_judge_settings(root: Path, overrides: dict[str, Any] | None = None) -> JudgeSettings:
    with (root / "config" / "generation.toml").open("rb") as handle:
        raw = tomllib.load(handle).get("judge", {})
    raw = {**raw, **(overrides or {})}
    return JudgeSettings(**raw)


# --------------------------------------------------------------------------- schemas
class ClaimVerdict(BaseModel):
    claim: str = Field(description="One atomic factual statement made by the answer.")
    verdict: Literal["supported", "partially_supported", "not_supported"] = Field(
        description="supported: the excerpts state or directly entail it; partially_supported: part of it is "
        "supported and part is not; not_supported: the excerpts do not support it or contradict it."
    )
    evidence_ids: list[str] = Field(description="Excerpt labels that support the claim (empty if none).")
    reason: str = Field(description="One short sentence.")


class CitationVerdict(BaseModel):
    citation: str = Field(description='The citation label as given, e.g. "C1".')
    supports: Literal["full", "partial", "none"] = Field(
        description="Does this quote, on its own, support the statement it is attached to? "
        "full: yes; partial: it supports only part of it; none: it does not."
    )


class GroundingJudgement(BaseModel):
    claims: list[ClaimVerdict]
    citations: list[CitationVerdict]
    answer_relevance: int = Field(
        description="1-5. 5: directly and completely answers the question asked; 4: answers it with minor "
        "gaps or some irrelevant content; 3: partly answers it; 2: mostly off the question; 1: does not address it."
    )
    relevance_reason: str
    missing_qualification: bool = Field(
        description="True if the excerpts attach a condition, exception, time limit or carve-out to the "
        "answer that the answer leaves out or changes."
    )
    missing_qualification_detail: str | None


class CorrectnessJudgement(BaseModel):
    verdict: Literal["correct", "partially_correct", "incorrect"] = Field(
        description="correct: conveys what the reference says on the question (wording and formatting may differ); "
        "partially_correct: right in part, but misses an important element of the reference or adds a minor error; "
        "incorrect: contradicts the reference, or describes something else."
    )
    reason: str


GROUNDING_SYSTEM = """You are a meticulous legal-text reviewer. You check whether an answer about a contract is supported by the contract excerpts that were given to the answer's author. Judge only against the excerpts: not against your own knowledge, and not against what you think the full contract says. Be strict: a statement is supported only if the excerpts state it or it follows directly from them."""

GROUNDING_USER = """Question: {question}

Contract excerpts:
{context}

Answer under review:
short answer: {short_answer}
answer: {answer}

Citations made by the answer (claim, excerpt label, quote):
{citations}

Tasks:
1. Split the ANSWER text (not the citations) into atomic factual claims and judge each against the excerpts.
2. For each citation C1, C2, ...: does its quote support its claim?
3. Rate how directly the answer addresses the question (1-5).
4. Say whether the excerpts attach a condition, exception, time limit or carve-out to the answer that the answer omits or changes."""

CORRECTNESS_SYSTEM = """You grade answers about contracts against a reference provided by expert annotators. Compare meaning, not wording: a date written differently, "State of New York" versus "New York", or a faithful paraphrase of a clause are all fine. Do not reward length. If the reference is clause text, the answer is correct when it accurately states what that clause provides with respect to the question."""

CORRECTNESS_USER = """Question: {question}

Reference ({reference_kind}):
{reference}

Answer to grade:
short answer: {short_answer}
answer: {answer}

Grade the answer."""


def _context_block(labels: dict[str, str], chunk_text: dict[str, str]) -> str:
    return "\n\n".join(f"[{label}]\n{chunk_text[chunk_id].strip()}" for label, chunk_id in labels.items())


def _citations_block(output: dict[str, Any]) -> tuple[str, int]:
    lines = []
    n = 0
    for claim in output.get("claims", []):
        for citation in claim.get("citations", []):
            n += 1
            lines.append(f'C{n}. claim: {claim["statement"]}\n    excerpt: {citation["evidence_id"]}\n    quote: "{citation["quote"]}"')
    return ("\n".join(lines) if lines else "(none)"), n


def _request(settings: JudgeSettings, system: str, user: str, schema: type[BaseModel]) -> LLMRequest:
    return LLMRequest(
        model=settings.model,
        system=system,
        user=user,
        temperature=settings.temperature,
        max_output_tokens=settings.max_output_tokens,
        response_schema=schema,
        thinking_budget=None if settings.thinking_level else settings.thinking_budget,
        thinking_level=settings.thinking_level,
        seed=settings.seed,
    )


def _parse(schema: type[BaseModel], text: str | None) -> tuple[BaseModel | None, str | None]:
    candidate = extract_json_object(text or "")
    if candidate is None:
        return None, "no JSON in judge reply"
    try:
        return schema.model_validate(json.loads(candidate)), None
    except (json.JSONDecodeError, ValidationError) as error:
        return None, f"judge reply invalid: {str(error)[:200]}"


def judge_example(
    client: LLMClient,
    settings: JudgeSettings,
    question: str,
    output: dict[str, Any],
    labels: dict[str, str],
    chunk_text: dict[str, str],
    reference: dict[str, Any] | None,
) -> dict[str, Any]:
    """Judge one answered output. `reference` = {"kind": ..., "text": ...} or None (no correctness call)."""
    record: dict[str, Any] = {"grounding": None, "correctness": None, "errors": [], "served_model_versions": [], "usage": {"prompt_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0, "calls": 0}, "seconds": 0.0}

    def call(system: str, user: str, schema: type[BaseModel]):
        response = client.generate(_request(settings, system, user, schema))
        for key in ("prompt_tokens", "output_tokens", "thoughts_tokens"):
            record["usage"][key] += getattr(response.usage, key)
        record["usage"]["calls"] += 1
        record["seconds"] += response.seconds
        record["served_model_versions"].append(response.model_version)
        return _parse(schema, response.text)

    citations, n_citations = _citations_block(output)
    user = GROUNDING_USER.format(
        question=question,
        context=_context_block(labels, chunk_text),
        short_answer=output.get("short_answer") or "(none)",
        answer=output.get("answer", ""),
        citations=citations,
    )
    try:
        grounding, error = call(GROUNDING_SYSTEM, user, GroundingJudgement)
        if grounding is not None:
            record["grounding"] = grounding.model_dump()
            record["grounding"]["n_generator_citations"] = n_citations
        else:
            record["errors"].append(f"grounding: {error}")
        if reference is not None:
            user = CORRECTNESS_USER.format(
                question=question,
                reference_kind=reference["kind"],
                reference=reference["text"],
                short_answer=output.get("short_answer") or "(none)",
                answer=output.get("answer", ""),
            )
            correctness, error = call(CORRECTNESS_SYSTEM, user, CorrectnessJudgement)
            if correctness is not None:
                record["correctness"] = correctness.model_dump()
            else:
                record["errors"].append(f"correctness: {error}")
    except QuotaExhaustedError:
        raise
    except LLMError as error:
        record["errors"].append(f"api: {error}")
    return record


def reference_for_judge(reference) -> dict[str, Any] | None:
    """The reference shown to the correctness judge (None for unanswerable examples)."""
    if not reference.answerable or not reference.reference_text:
        return None
    if reference.answer_type == "short":
        return {"kind": "CUAD annotators' normalised answer", "text": reference.reference_text}
    return {"kind": "contract text highlighted by CUAD expert annotators as the relevant clause", "text": reference.reference_text[:6000]}


def judge_run(
    run_dir: Path,
    client: LLMClient,
    settings: JudgeSettings,
    references: dict[str, Any],
    chunk_lookup,
    final_key: str = "final_output",
    progress: bool = True,
) -> Path:
    """Judge every answered final output of a run; write judge.jsonl (resumable)."""
    from contract_review.evaluation.generation.runner import load_outputs

    out_path = run_dir / JUDGE_FILE
    done: set[str] = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as handle:
            done = {json.loads(line)["example_id"] for line in handle if line.strip()}
    records = [r for r in load_outputs(run_dir) if r["example_id"] not in done]
    rows = chunk_lookup(sorted({c for r in records for c in r["result"]["evidence_ids"].values()}))
    texts = {cid: row["text"] for cid, row in rows.items()}

    def work(record):
        result = record["result"]
        output = result.get(final_key)
        base = {"example_id": record["example_id"], "judge": settings.fingerprint()}
        if output is None or output["answerability"] != "answered":
            return {**base, "skipped": "no answered output", "grounding": None, "correctness": None, "errors": [], "usage": None, "seconds": 0.0}
        judged = judge_example(client, settings, result["question"], output, result["evidence_ids"], texts, reference_for_judge(references[record["example_id"]]))
        return {**base, "skipped": None, **judged}

    started = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=settings.max_concurrency) as pool:
        for n, judged in enumerate(pool.map(work, records), 1):
            handle.write(json.dumps(judged, ensure_ascii=False) + "\n")
            handle.flush()
            if progress and n % 20 == 0:
                print(f"  judged {len(done) + n}/{len(done) + len(records)} ({time.perf_counter() - started:.0f} s)", flush=True)
    return out_path


def load_judgements(run_dir: Path) -> dict[str, dict[str, Any]]:
    path = run_dir / JUDGE_FILE
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {r["example_id"]: r for r in (json.loads(line) for line in handle if line.strip())}
