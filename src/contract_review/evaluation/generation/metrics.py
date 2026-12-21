"""Generator metrics as pure functions (each is unit-tested with a hand-computed example).

Deterministic (no model):
  exact_match, token_f1            short answers vs CUAD's normalised answer
  quote statistics                 from the verifier's CitationCheck statuses
  quote_on_span, span_coverage     verified quotes vs the expert-highlighted spans (character offsets)
  abstention outcome               from the final answerability and the expected behaviour
Model-based (LLM judge; see judge.py):
  faithfulness, answer relevance, citation support, judged correctness
Embedding-based:
  semantic similarity              cosine of BGE embeddings (scoring.py computes the vectors)
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from contract_review.evaluation.generation.normalize import canonical_dates, date_tokens, normalize_answer
from contract_review.evaluation.generation.questions import DATE_CATEGORIES

SUPPORT_SCORE = {"supported": 1.0, "partially_supported": 0.5, "not_supported": 0.0}
CITATION_SCORE = {"full": 1.0, "partial": 0.5, "none": 0.0}
CORRECTNESS_SCORE = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}
VERIFIED = ("exact", "whitespace", "typography")


# --------------------------------------------------------------------------- short answers
def _tokens(text: str | None, category: str) -> list[str]:
    if category in DATE_CATEGORIES:
        dates = canonical_dates(text)
        if dates:
            return date_tokens(dates[0])
    return normalize_answer(text).split()


def exact_match(prediction: str | None, reference: str | None, category: str) -> float:
    """1.0 if the normalised strings are equal (dates: the first canonical date is equal)."""
    if not prediction or not reference:
        return 0.0
    if category in DATE_CATEGORIES:
        p, r = canonical_dates(prediction), canonical_dates(reference)
        if p and r:
            return float(p[0] == r[0])
    return float(normalize_answer(prediction) == normalize_answer(reference))


def token_f1(prediction: str | None, reference: str | None, category: str) -> float:
    """SQuAD token F1: harmonic mean of token precision and recall (multiset overlap)."""
    p = _tokens(prediction, category)
    r = _tokens(reference, category)
    if not p or not r:
        return 0.0
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(p)
    recall = same / len(r)
    return 2 * precision * recall / (precision + recall)


# --------------------------------------------------------------------------- quotes and spans
def quote_stats(checks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    statuses = Counter(c["status"] for c in checks)
    n = len(checks)
    return {
        "citations": n,
        "valid_ids": n - statuses.get("invalid_evidence_id", 0),
        "exact": statuses.get("exact", 0),
        "verified": sum(statuses.get(s, 0) for s in VERIFIED),
        "statuses": dict(statuses),
    }


def _overlaps(start: int, end: int, spans: Sequence[dict[str, Any]]) -> bool:
    return any(start < s["end"] and s["start"] < end for s in spans)


def quote_on_span(checks: Sequence[dict[str, Any]], spans: Sequence[dict[str, Any]]) -> float | None:
    """Share of verified quotes whose source text overlaps an expert span. None if no verified quote."""
    located = [c for c in checks if c["status"] in VERIFIED and c.get("doc_start") is not None]
    if not located or not spans:
        return None
    return sum(_overlaps(c["doc_start"], c["doc_end"], spans) for c in located) / len(located)


def span_coverage(checks: Sequence[dict[str, Any]], spans: Sequence[dict[str, Any]], shown_ranges: Sequence[tuple[int, int]]) -> float | None:
    """Share of the expert spans VISIBLE in the shown evidence that at least one verified quote
    overlaps. None if no expert span was visible."""
    visible = [s for s in spans if any(s["start"] < b and a < s["end"] for a, b in shown_ranges)]
    if not visible:
        return None
    located = [c for c in checks if c["status"] in VERIFIED and c.get("doc_start") is not None]
    covered = sum(any(c["doc_start"] < s["end"] and s["start"] < c["doc_end"] for c in located) for s in visible)
    return covered / len(visible)


# --------------------------------------------------------------------------- abstention
def abstention_outcome(expected: str, abstained: bool) -> str:
    """expected in {answer, abstain}. Returns one of:
    correct_answer_attempt, incorrect_abstention, correct_abstention, unsupported_answer."""
    if expected == "abstain":
        return "correct_abstention" if abstained else "unsupported_answer"
    return "incorrect_abstention" if abstained else "correct_answer_attempt"


# --------------------------------------------------------------------------- judge-based
def faithfulness(grounding: dict[str, Any] | None) -> float | None:
    """Mean claim support (supported 1, partial 0.5, not 0) over the judge's atomic claims."""
    if not grounding or not grounding.get("claims"):
        return None
    scores = [SUPPORT_SCORE[c["verdict"]] for c in grounding["claims"]]
    return sum(scores) / len(scores)


def has_unsupported_claim(grounding: dict[str, Any] | None) -> bool | None:
    if not grounding or not grounding.get("claims"):
        return None
    return any(c["verdict"] == "not_supported" for c in grounding["claims"])


def answer_relevance(grounding: dict[str, Any] | None) -> float | None:
    """Judge's 1-5 rating mapped to [0, 1] by (score - 1) / 4."""
    if not grounding or grounding.get("answer_relevance") is None:
        return None
    score = min(5, max(1, int(grounding["answer_relevance"])))
    return (score - 1) / 4


def citation_scores(checks: Sequence[dict[str, Any]], grounding: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """(citation precision, citation coverage), ALCE-style but requiring the quote to be REAL:
      a citation counts only if the verifier found its quote (verified status) AND the judge says
      the quote supports its claim (full 1, partial 0.5).
      precision = mean of that score over all citations;
      coverage  = mean over the answer's claims of the best such score among the claim's citations.
    None when there are no citations or no judgement."""
    if not checks or not grounding:
        return None, None
    verdicts = {v["citation"]: v["supports"] for v in grounding.get("citations", [])}
    per_citation = []
    per_claim: dict[int, float] = {}
    for n, check in enumerate(checks, 1):
        support = CITATION_SCORE.get(verdicts.get(f"C{n}", "none"), 0.0)
        score = support if check["status"] in VERIFIED else 0.0
        per_citation.append(score)
        per_claim[check["claim_index"]] = max(per_claim.get(check["claim_index"], 0.0), score)
    precision = sum(per_citation) / len(per_citation)
    coverage = sum(per_claim.values()) / len(per_claim) if per_claim else None
    return precision, coverage


def correctness(judgement: dict[str, Any] | None) -> float | None:
    if not judgement:
        return None
    return CORRECTNESS_SCORE[judgement["verdict"]]
