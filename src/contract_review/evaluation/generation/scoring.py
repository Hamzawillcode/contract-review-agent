"""Score a generation run: join outputs (runner), references (dataset) and judgements (judge).

This is the first place the references are read, after generation has finished.

Expected behaviour per example (what a perfect grounded generator should do with the evidence
it was SHOWN):
  * unanswerable example (clause absent from the contract)                -> abstain
  * answerable, oracle evidence                                           -> answer
  * answerable, retrieved evidence containing a relevant chunk            -> answer
    (or, for short answers, containing the reference value somewhere)
  * answerable, retrieved evidence with neither                           -> abstain (retrieval miss)

Writes scores.json (summary with contract-cluster bootstrap intervals) and per_example.jsonl.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from contract_review.evaluation.generation import metrics as gm
from contract_review.evaluation.generation.dataset import GenReference, answer_in_text
from contract_review.evaluation.generation.judge import load_judgements
from contract_review.evaluation.generation.runner import load_outputs, load_run
from contract_review.evaluation.metrics import cluster_bootstrap

SCORES_FILE = "scores.json"
PER_EXAMPLE_FILE = "per_example.jsonl"

# Metrics summarised with bootstrap intervals, and the population each is averaged over.
SUMMARY_METRICS: dict[str, str] = {
    "judge_correctness": "examples whose expected behaviour is to answer (abstaining scores 0)",
    "em": "short-answer examples expected to answer (abstaining scores 0)",
    "f1": "short-answer examples expected to answer (abstaining scores 0)",
    "semantic_similarity": "answered examples expected to answer",
    "faithfulness": "answered examples with a judgement",
    "unsupported_claim": "answered examples with a judgement (share with >= 1 not-supported claim)",
    "answer_relevance": "answered examples with a judgement",
    "citation_precision": "answered examples with citations and a judgement",
    "citation_coverage": "answered examples with citations and a judgement",
    "quote_exact_rate": "examples with at least one citation (exact quotes / citations)",
    "quote_verified_rate": "examples with at least one citation (exact + whitespace + typography / citations)",
    "invalid_id_rate": "examples with at least one citation",
    "span_hit": "answerable examples with an expert span visible in the evidence (abstaining scores 0)",
    "quote_on_span": "answerable examples with a verified quote",
    "span_coverage": "answerable examples with an expert span visible in the evidence",
    "abstain_when_expected": "examples expected to abstain (= correct abstention rate)",
    "abstain_when_answerable": "examples expected to answer (= incorrect abstention rate)",
    "answer_when_unanswerable": "examples expected to abstain (= unsupported answer rate)",
    "schema_valid_first": "all examples (first attempt parsed and validated)",
    "final_output_valid": "all examples (a usable final answer exists)",
}


def _shown_ranges(record: dict[str, Any], chunk_offsets: dict[str, tuple[int, int]]) -> list[tuple[int, int]]:
    return [chunk_offsets[c] for c in record["evidence_chunk_ids"] if c in chunk_offsets]


def example_row(record: dict[str, Any], reference: GenReference, judgement: dict[str, Any] | None, chunk_rows: dict[str, dict[str, Any]], output_key: str = "final_output", judged_run: bool = True) -> dict[str, Any]:
    result = record["result"]
    setting = record["evidence_setting"]
    shown = record["evidence_chunk_ids"]
    shown_text = "\n".join(chunk_rows[c]["text"] for c in shown if c in chunk_rows)
    relevant_shown = bool(set(shown) & set(reference.relevant_chunk_ids))
    value_shown = None
    if reference.answerable and reference.answer_type == "short" and reference.reference_short:
        value_shown = answer_in_text(reference.reference_short, shown_text, reference.category)["found"]

    if not reference.answerable:
        expected = "abstain"
    elif setting == "oracle" or relevant_shown or value_shown:
        expected = "answer"
    else:
        expected = "abstain"

    if output_key == "final_output":
        output = result.get("final_output")
        verification = result.get("final_verification")
    else:  # "original": the first attempt, before reflection and policy
        first = result["attempts"][0] if result.get("attempts") else {}
        output = first.get("output")
        verification = first.get("verification")
    checks = (verification or {}).get("checks", [])
    abstained = output is None or output["answerability"] == "insufficient_evidence"
    outcome = gm.abstention_outcome(expected, abstained)

    row: dict[str, Any] = {
        "query_id": record["example_id"],  # name used by evaluation.scoring.paired_difference
        "example_id": record["example_id"],
        "cluster": reference.document_id,
        "category": reference.category,
        "answer_type": reference.answer_type,
        "answerable": reference.answerable,
        "evidence_setting": setting,
        "n_evidence": len(shown),
        "relevant_shown": relevant_shown if reference.answerable else None,
        "value_shown": value_shown,
        "expected": expected,
        "answerability": output["answerability"] if output else None,
        "abstained": abstained,
        "outcome": outcome,
        "error": result.get("error"),
        "first_parse_error": (result["attempts"][0].get("parse_error_kind") if result.get("attempts") else None),
        "schema_valid_first": float(bool(result.get("attempts")) and result["attempts"][0].get("output") is not None),
        "final_output_valid": float(output is not None),
        "revisions": max(0, len(result.get("attempts", [])) - 1),
        "final_index": result.get("final_index"),
        "enforcement": len(result.get("enforcement", [])),
        "dropped_chunks": len(result.get("dropped_chunk_ids", [])),
    }
    # Abstention indicators (None when the example is not in the metric's population).
    row["abstain_when_expected"] = float(abstained) if expected == "abstain" else None
    row["answer_when_unanswerable"] = float(not abstained) if expected == "abstain" else None
    row["abstain_when_answerable"] = float(abstained) if expected == "answer" else None

    # Short-answer metrics.
    if reference.answer_type == "short" and expected == "answer":
        prediction = None if abstained else output.get("short_answer")
        row["em"] = gm.exact_match(prediction, reference.reference_short, reference.category)
        row["f1"] = gm.token_f1(prediction, reference.reference_short, reference.category)
    else:
        row["em"] = row["f1"] = None
    row["short_answer"] = output.get("short_answer") if output else None

    # Quotes (deterministic).
    stats = gm.quote_stats(checks)
    row["citations"] = stats["citations"]
    row["quote_statuses"] = stats["statuses"]
    if stats["citations"]:
        row["quote_exact_rate"] = stats["exact"] / stats["citations"]
        row["quote_verified_rate"] = stats["verified"] / stats["citations"]
        row["invalid_id_rate"] = (stats["citations"] - stats["valid_ids"]) / stats["citations"]
    else:
        row["quote_exact_rate"] = row["quote_verified_rate"] = row["invalid_id_rate"] = None
    spans = list(reference.spans)
    offsets = {c: (r["char_start"], r["char_end"]) for c, r in chunk_rows.items()}
    row["quote_on_span"] = gm.quote_on_span(checks, spans) if reference.answerable and not abstained else None
    row["span_coverage"] = gm.span_coverage(checks, spans, _shown_ranges(record, offsets)) if reference.answerable else None
    # Deterministic correctness proxy (the dev decision metric, DECISION_RULES.md amendment 1): did
    # the model answer AND back the answer with a verified quote of the expert-annotated text?
    # Population: answerable examples whose expert span is visible in the shown evidence.
    if row["span_coverage"] is None:
        row["span_hit"] = None
    else:
        row["span_hit"] = 0.0 if abstained else float(row["span_coverage"] > 0)

    # Judge-based.
    grounding = (judgement or {}).get("grounding") if not abstained else None
    correctness_judgement = (judgement or {}).get("correctness") if not abstained else None
    row["faithfulness"] = gm.faithfulness(grounding)
    unsupported = gm.has_unsupported_claim(grounding)
    row["unsupported_claim"] = None if unsupported is None else float(unsupported)
    row["answer_relevance"] = gm.answer_relevance(grounding)
    precision, coverage = gm.citation_scores(checks, grounding) if grounding else (None, None)
    row["citation_precision"], row["citation_coverage"] = precision, coverage
    row["missing_qualification"] = (None if not grounding else float(bool(grounding.get("missing_qualification"))))
    # Abstaining on an answerable example scores 0; an answer scores the judge's verdict. The metric is
    # defined only for examples the judge has reached (judge.jsonl also records the abstentions it
    # skipped), so a run that is unjudged or partly judged does not count only the zeros.
    if expected == "answer" and (judged_run or judgement is not None):
        row["judge_correctness"] = 0.0 if abstained else gm.correctness(correctness_judgement)
    else:
        row["judge_correctness"] = None
    row["judge_errors"] = len((judgement or {}).get("errors", []) or [])

    # Efficiency.
    usage = result.get("usage", {})
    seconds = result.get("seconds", {})
    for key in ("prompt_tokens", "output_tokens", "thoughts_tokens", "total_tokens", "calls"):
        row[key] = usage.get(key, 0)
    for key in ("generation", "verification", "reflection", "total"):
        row[f"seconds_{key}"] = seconds.get(key, 0.0)
    row["semantic_similarity"] = None  # filled by add_semantic_similarity
    row["_answer_text"] = None if abstained else output.get("answer")
    row["_reference_text"] = reference.reference_text if reference.answerable else None
    return row


def add_semantic_similarity(rows: list[dict[str, Any]], embed) -> None:
    """Cosine similarity of the answer and the reference text (BGE embeddings, normalised).
    `embed(texts) -> np.ndarray` of unit vectors."""
    targets = [r for r in rows if r["expected"] == "answer" and r["_answer_text"] and r["_reference_text"]]
    if not targets:
        return
    answers = embed([r["_answer_text"] for r in targets])
    references = embed([r["_reference_text"] for r in targets])
    for r, a, b in zip(targets, answers, references):
        r["semantic_similarity"] = float(np.dot(a, b))


def summarize(rows: Sequence[dict[str, Any]], n_resamples: int = 2000, seed: int = 0) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for metric in SUMMARY_METRICS:
        values = [(r[metric], r["cluster"]) for r in rows if r.get(metric) is not None]
        if not values:
            out[metric] = None
            continue
        interval = cluster_bootstrap([v for v, _ in values], [c for _, c in values], n_resamples, seed)
        out[metric] = {"mean": interval.mean, "low": interval.low, "high": interval.high, "n": len(values)}
    return out


def efficiency(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def stats(key: str) -> dict[str, float]:
        values = np.array([r[key] for r in rows], dtype=float)
        return {"mean": float(values.mean()), "median": float(np.median(values)), "p95": float(np.quantile(values, 0.95)), "sum": float(values.sum())}

    keys = ("prompt_tokens", "output_tokens", "thoughts_tokens", "total_tokens", "calls", "seconds_generation", "seconds_verification", "seconds_reflection", "seconds_total")
    return {k: stats(k) for k in keys} if rows else {}


def counts(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = defaultdict(int)
    for r in rows:
        out[f"outcome:{r['outcome']}"] += 1
        out[f"expected:{r['expected']}"] += 1
        if r["first_parse_error"]:
            out[f"first_parse_error:{r['first_parse_error']}"] += 1
        if r["error"]:
            out["api_errors"] += 1
        for status, n in (r.get("quote_statuses") or {}).items():
            out[f"quote:{status}"] += n
        out["citations"] += r["citations"]
        out["revisions"] += r["revisions"]
        out["examples_revised"] += int(r["revisions"] > 0)
        out["enforcement_changes"] += r["enforcement"]
        out["dropped_chunks"] += r["dropped_chunks"]
        if r.get("missing_qualification"):
            out["missing_qualification"] += 1
        if r.get("unsupported_claim"):
            out["answers_with_unsupported_claim"] += 1
        out["judge_errors"] += r["judge_errors"]
    return dict(sorted(out.items()))


def breakdown(rows: Sequence[dict[str, Any]], key, metrics: Sequence[str]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(key(r))].append(r)
    out = {}
    for name, members in sorted(groups.items()):
        entry: dict[str, Any] = {"n": len(members)}
        for metric in metrics:
            values = [m[metric] for m in members if m.get(metric) is not None]
            entry[metric] = float(np.mean(values)) if values else None
            entry[f"{metric}_n"] = len(values)
        out[name] = entry
    return out


BREAKDOWN_METRICS = ("span_hit", "judge_correctness", "em", "f1", "faithfulness", "answer_relevance", "citation_precision", "quote_verified_rate", "abstain_when_expected", "abstain_when_answerable")


def score_run(run_dir: Path, references: dict[str, GenReference], chunk_rows: dict[str, dict[str, Any]], embed=None, output_key: str = "final_output") -> dict[str, Any]:
    records = load_outputs(run_dir)
    judgements = load_judgements(run_dir) if output_key == "final_output" else {}
    complete = bool(records) and all(r["example_id"] in judgements for r in records)  # every example judged or skipped
    rows = [example_row(r, references[r["example_id"]], judgements.get(r["example_id"]), chunk_rows, output_key, judged_run=complete) for r in records]
    if embed is not None:
        add_semantic_similarity(rows, embed)
    run = load_run(run_dir)
    scores = {
        "run_id": run["run_id"],
        "output_scored": output_key,
        "model": run["model"],
        "evidence_setting": run["evidence_setting"],
        "examples": len(rows),
        "judged": sum(1 for r in rows if r["faithfulness"] is not None),
        "judge_complete": complete,
        "judge": next((j.get("judge") for j in judgements.values() if j.get("judge")), None),
        "summary": summarize(rows),
        "efficiency": efficiency(rows),
        "counts": counts(rows),
        "by_answer_type": breakdown(rows, lambda r: r["answer_type"] if r["answerable"] else "unanswerable", BREAKDOWN_METRICS),
        "by_expected": breakdown(rows, lambda r: r["expected"], BREAKDOWN_METRICS),
        "by_relevant_shown": breakdown([r for r in rows if r["answerable"]], lambda r: "relevant chunk shown" if r["relevant_shown"] else "no relevant chunk shown", BREAKDOWN_METRICS),
        "by_category": breakdown(rows, lambda r: r["category"], BREAKDOWN_METRICS),
        "metric_populations": SUMMARY_METRICS,
    }
    suffix = "" if output_key == "final_output" else f".{output_key}"
    (run_dir / f"scores{suffix}.json").write_text(json.dumps(scores, indent=1) + "\n")
    with (run_dir / f"per_example{suffix}.jsonl").open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
    return scores


def load_rows(run_dir: Path, output_key: str = "final_output") -> list[dict[str, Any]]:
    suffix = "" if output_key == "final_output" else f".{output_key}"
    with (run_dir / f"per_example{suffix}.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
