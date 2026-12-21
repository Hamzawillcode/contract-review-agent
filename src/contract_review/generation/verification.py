"""Code-based verification of citations and quotations (no model involved).

What it checks, per citation:
  1. Citation validity - the evidence label exists in the context the model was given.
  2. Quote validity    - the quote is really in the ORIGINAL text of the cited chunk.

What it deliberately does NOT check: whether the quote supports the claim (semantic support).
That needs language understanding and is measured separately by the LLM judge.

Quote tiers, strictest first (the first that matches decides the status):
  exact       quote.strip() is a substring of chunk.text
  whitespace  equal after collapsing every whitespace run to one space
  typography  equal after also mapping curly quotes, dashes, the ellipsis character and
              non-breaking spaces to plain ASCII, and dropping quote marks around the quote
A quote that fails all three is checked against the OTHER chunks (wrong_chunk), then for
"..." joins of real passages (elided), and is finally classified by how much of it appears in
the cited chunk in order: altered (>= ALTERED_THRESHOLD) or fabricated.

For every verified quote the report also records the exact source text it matched and its
character offsets in the contract, so the evaluator can compare quotes with expert spans.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from difflib import SequenceMatcher

from contract_review.generation.schemas import (
    CitationCheck,
    Citation,
    Claim,
    EvidenceChunk,
    GroundedAnswer,
    VerificationReport,
)

ALTERED_THRESHOLD = 0.75  # word-sequence similarity to the best-matching passage

_TYPOGRAPHY = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
    "…": "...", " ": " ", " ": " ", " ": " ",
}
_WORD = re.compile(r"\w+", re.UNICODE)


def _normalize_with_map(text: str, typography: bool) -> tuple[str, list[int]]:
    """Collapse whitespace (and optionally map typography); return the text and, for each output
    character, the index of the original character it came from."""
    out: list[str] = []
    index: list[int] = []
    previous_space = True  # drops leading whitespace
    for i, ch in enumerate(text):
        mapped = _TYPOGRAPHY.get(ch, ch) if typography else ch
        if mapped.isspace():
            if not previous_space:
                out.append(" ")
                index.append(i)
            previous_space = True
            continue
        for c in mapped:
            out.append(c)
            index.append(i)
        previous_space = False
    while out and out[-1] == " ":
        out.pop()
        index.pop()
    return "".join(out), index


def _strip_outer_quotes(text: str) -> str:
    text = text.strip()
    while len(text) >= 2 and text[0] in "\"'" and text[-1] in "\"'":
        text = text[1:-1].strip()
    return text


def locate_quote(quote: str, source: str) -> tuple[str, int, int] | None:
    """Find `quote` in `source`. Returns (tier, start, end) with offsets into `source`, or None."""
    exact = quote.strip()
    if exact:
        position = source.find(exact)
        if position >= 0:
            return "exact", position, position + len(exact)
    for tier, typography in (("whitespace", False), ("typography", True)):
        needle = quote
        if typography:
            needle = _strip_outer_quotes("".join(_TYPOGRAPHY.get(c, c) for c in quote))
        norm_quote, _ = _normalize_with_map(needle, typography)
        if not norm_quote:
            return None
        norm_source, index = _normalize_with_map(source, typography)
        position = norm_source.find(norm_quote)
        if position >= 0:
            start = index[position]
            end = index[position + len(norm_quote) - 1] + 1
            return tier, start, end
    return None


def _elided(quote: str, source: str) -> bool:
    """True if the quote is several real passages of `source`, in order, joined by '...'."""
    normalized = "".join(_TYPOGRAPHY.get(c, c) for c in quote)
    if "..." not in normalized:
        return False
    parts = [p.strip(" ,;.") for p in normalized.split("...")]
    parts = [p for p in parts if len(_WORD.findall(p)) >= 2]
    if len(parts) < 1:
        return False
    norm_source, _ = _normalize_with_map(source, True)
    cursor = 0
    for part in parts:
        norm_part, _ = _normalize_with_map(part, True)
        position = norm_source.find(norm_part, cursor)
        if position < 0:
            return False
        cursor = position + len(norm_part)
    return True


def word_similarity(quote: str, source: str) -> float:
    """Best SequenceMatcher ratio between the quote's words and any equally long run of the
    source's words (lower-cased). 1.0 = the same words in the same order somewhere."""
    q = [w.lower() for w in _WORD.findall(quote)]
    s = [w.lower() for w in _WORD.findall(source)]
    if not q or not s:
        return 0.0
    best = 0.0
    sizes = {max(1, len(q) - 2), len(q), len(q) + 2}
    for size in sizes:
        if size > len(s):
            size = len(s)
        for start in range(0, len(s) - size + 1):
            ratio = SequenceMatcher(None, q, s[start : start + size], autojunk=False).ratio()
            if ratio > best:
                best = ratio
                if best == 1.0:
                    return best
    return best


def check_citation(
    claim_index: int,
    citation_index: int,
    citation: Citation,
    chunks: Mapping[str, EvidenceChunk],
) -> CitationCheck:
    base = dict(claim_index=claim_index, citation_index=citation_index, evidence_id=citation.evidence_id, quote=citation.quote)
    label = citation.evidence_id.strip().strip("[]")
    chunk = chunks.get(label)
    if chunk is None:
        return CitationCheck(**base, chunk_id=None, status="invalid_evidence_id")
    found = locate_quote(citation.quote, chunk.text)
    if found:
        tier, start, end = found
        return CitationCheck(
            **base,
            chunk_id=chunk.chunk_id,
            status=tier,
            matched_text=chunk.text[start:end],
            doc_start=chunk.char_start + start,
            doc_end=chunk.char_start + end,
        )
    for other_label, other in chunks.items():
        if other_label == label:
            continue
        found = locate_quote(citation.quote, other.text)
        if found:
            _, start, end = found
            return CitationCheck(
                **base,
                chunk_id=chunk.chunk_id,
                status="wrong_chunk",
                found_in_chunk_id=other.chunk_id,
                matched_text=other.text[start:end],
                doc_start=other.char_start + start,
                doc_end=other.char_start + end,
            )
    if _elided(citation.quote, chunk.text):
        return CitationCheck(**base, chunk_id=chunk.chunk_id, status="elided")
    similarity = round(word_similarity(citation.quote, chunk.text), 4)
    status = "altered" if similarity >= ALTERED_THRESHOLD else "fabricated"
    return CitationCheck(**base, chunk_id=chunk.chunk_id, status=status, similarity=similarity)


def verify(output: GroundedAnswer, chunks: Mapping[str, EvidenceChunk]) -> VerificationReport:
    """Check every citation of `output` against the labelled evidence it was generated from."""
    checks = [check_citation(ci, qi, cit, chunks) for ci, qi, cit in output.citations()]
    problems: list[str] = []
    if output.answerability == "answered" and not checks:
        problems.append("the answer has no citations")
    return VerificationReport(checks=checks, structural_problems=problems)


def enforce(output: GroundedAnswer, report: VerificationReport, chunks: Mapping[str, EvidenceChunk]) -> tuple[GroundedAnswer, list[str]]:
    """The "enforce" verification policy, applied after generation (and after any reflection).

      * a quote verified at the whitespace/typography tier is replaced by the exact source text;
      * a quote found in a different supplied chunk is re-pointed to that chunk;
      * any other failed citation is removed, then any claim left without a citation;
      * an answer left with no claim becomes insufficient_evidence.

    Limitation: the free-text `answer` field is not rewritten, so a removed claim may still be
    mentioned there. The notes record every change.
    """
    label_of = {chunk.chunk_id: label for label, chunk in chunks.items()}
    by_position = {(c.claim_index, c.citation_index): c for c in report.checks}
    notes: list[str] = []
    claims: list[Claim] = []
    for ci, claim in enumerate(output.claims):
        kept: list[Citation] = []
        for qi, citation in enumerate(claim.citations):
            check = by_position[(ci, qi)]
            if check.verified:
                if check.status != "exact":
                    notes.append(f"claim {ci + 1} citation {qi + 1}: quote replaced by exact source text ({check.status})")
                kept.append(Citation(evidence_id=citation.evidence_id.strip().strip("[]"), quote=check.matched_text or citation.quote))
            elif check.status == "wrong_chunk" and check.found_in_chunk_id in label_of:
                notes.append(f"claim {ci + 1} citation {qi + 1}: re-pointed from {citation.evidence_id} to {label_of[check.found_in_chunk_id]}")
                kept.append(Citation(evidence_id=label_of[check.found_in_chunk_id], quote=check.matched_text or citation.quote))
            else:
                notes.append(f"claim {ci + 1} citation {qi + 1}: removed ({check.status})")
        if kept:
            claims.append(claim.model_copy(update={"citations": kept}))
        else:
            notes.append(f"claim {ci + 1}: removed (no verified citation left)")
    if output.answerability == "answered" and not claims:
        notes.append("answer changed to insufficient_evidence: no claim had a verified quote")
        return (
            GroundedAnswer(
                answerability="insufficient_evidence",
                short_answer=None,
                answer="No statement in the generated answer could be matched to an exact quote from the excerpts, so no answer is given.",
                claims=[],
                uncertainty=output.uncertainty,
            ),
            notes,
        )
    return output.model_copy(update={"claims": claims}), notes
