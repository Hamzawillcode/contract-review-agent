"""Data contracts of the generator: what goes in, what the model must return, what we record.

Three groups, kept apart on purpose:

  * Generator INPUT (EvidenceChunk, GeneratorInput): only what a model may see. There are no
    relevance labels, retrieval scores, reference answers or evidence-source tags here, so
    nothing an evaluator knows can reach the prompt by accident.
  * Model OUTPUT (GroundedAnswer, Claim, Citation): the JSON the model must produce. Its
    validators enforce the shape (an answer must have claims, every claim a citation). They
    do NOT check that cited evidence exists or that quotes are real: that is the verifier's
    job (verification.py), because a schema cannot know what the evidence says.
  * RECORDS (CitationCheck, VerificationReport, Attempt, GenerationResult): what happened,
    for evaluation and debugging.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contract_review.models import RetrievalHit

SCHEMA_VERSION = "grounded-answer-v1"


# --------------------------------------------------------------------------- generator input
class EvidenceChunk(BaseModel):
    """One piece of evidence: a stored chunk's ORIGINAL text plus where it came from."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    document_id: str
    text: str  # exact slice of the contract (Chunk.text), never index_text
    char_start: int  # offset of `text` inside the contract, used to map quotes back to the document
    char_end: int
    heading_path: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    document_title: str | None = None
    chunk_type: str | None = None

    @classmethod
    def from_hit(cls, hit: RetrievalHit) -> "EvidenceChunk":
        """Drop every retrieval score: the generator must not see how relevant a chunk looked."""
        return cls(
            chunk_id=hit.chunk_id,
            document_id=hit.document_id,
            text=hit.text,
            char_start=hit.char_start,
            char_end=hit.char_end,
            heading_path=hit.heading_path,
            page_start=hit.page_start,
            page_end=hit.page_end,
            document_title=hit.document_title,
            chunk_type=hit.chunk_type,
        )

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "EvidenceChunk":
        """From a ChunkStore row (get_chunks / document_chunks)."""
        return cls(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            text=row["text"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            heading_path=row.get("heading_path"),
            page_start=row.get("page_start"),
            page_end=row.get("page_end"),
            document_title=row.get("document_title"),
            chunk_type=row.get("chunk_type"),
        )


class GeneratorInput(BaseModel):
    """Everything the generator is given for one question."""

    model_config = ConfigDict(frozen=True)

    question: str = Field(min_length=1)
    evidence: tuple[EvidenceChunk, ...]
    request_id: str | None = None  # opaque id for logs; never shown to the model


# --------------------------------------------------------------------------- model output
class Citation(BaseModel):
    evidence_id: str = Field(
        description='Label of the excerpt this quote comes from, exactly as shown in the excerpt header, e.g. "E2".'
    )
    quote: str = Field(
        description="Text copied character for character from that excerpt: one contiguous passage, "
        "no ellipses, no added or changed words. Use the shortest passage that supports the claim."
    )


class Claim(BaseModel):
    statement: str = Field(description="One factual statement that the answer relies on.")
    kind: Literal["explicit", "interpretation"] = Field(
        description='"explicit" if the excerpt states it directly; "interpretation" if it is a reading '
        "or consequence of the text that the excerpt does not state in so many words."
    )
    citations: list[Citation] = Field(description="At least one excerpt quote that supports the statement.")


Answerability = Literal["answered", "insufficient_evidence"]


class GroundedAnswer(BaseModel):
    """The structured answer the model must return (also sent to Gemini as the response schema)."""

    answerability: Answerability = Field(
        description='"answered" if the excerpts contain the information needed to answer; '
        '"insufficient_evidence" if they do not.'
    )
    short_answer: str | None = Field(
        description="The shortest phrase that answers the question (a name, date, place, duration, or Yes), "
        "or null when the evidence is insufficient."
    )
    answer: str = Field(
        description="The complete answer in plain language, keeping every condition, exception, time limit "
        "and defined term that the excerpts attach to it. If the evidence is insufficient, say what is missing."
    )
    claims: list[Claim] = Field(
        description="The statements the answer makes, each with its supporting quotes. Empty only when the "
        "evidence is insufficient."
    )
    uncertainty: str | None = Field(
        description="Anything ambiguous, interpretive or not covered by the excerpts; null if nothing."
    )

    @model_validator(mode="after")
    def _consistent(self) -> "GroundedAnswer":
        if self.answerability == "answered":
            if not self.claims:
                raise ValueError("an answered response must contain at least one claim")
            for index, claim in enumerate(self.claims, 1):
                if not claim.citations:
                    raise ValueError(f"claim {index} has no citation")
        for claim in self.claims:
            for citation in claim.citations:
                if not citation.quote.strip():
                    raise ValueError("a citation has an empty quote")
        return self

    def citations(self) -> list[tuple[int, int, Citation]]:
        """(claim index, citation index, citation), both 0-based, in output order."""
        return [(ci, qi, cit) for ci, claim in enumerate(self.claims) for qi, cit in enumerate(claim.citations)]


# --------------------------------------------------------------------------- records
QuoteStatus = Literal[
    "exact",  # character-for-character substring of the cited chunk's original text
    "whitespace",  # matches only after collapsing whitespace (CUAD text has runs of spaces/newlines)
    "typography",  # matches only after also normalising quote marks, dashes and the ellipsis character
    "wrong_chunk",  # the text exists (at most typography-normalised) in ANOTHER supplied chunk
    "elided",  # the quote joins several real passages with "..." (not one contiguous quote)
    "altered",  # not found; most of its words appear in the cited chunk in order (edited quote)
    "fabricated",  # not found; little of it appears in the cited chunk
    "invalid_evidence_id",  # the cited evidence label does not exist
]
VERIFIED_STATUSES = ("exact", "whitespace", "typography")


class CitationCheck(BaseModel):
    claim_index: int
    citation_index: int
    evidence_id: str
    chunk_id: str | None  # resolved from evidence_id; None when the label is invalid
    quote: str
    status: QuoteStatus
    matched_text: str | None = None  # the exact source text the quote matched (verified statuses)
    doc_start: int | None = None  # matched_text's offsets in the contract
    doc_end: int | None = None
    found_in_chunk_id: str | None = None  # for wrong_chunk
    similarity: float | None = None  # in-order word overlap with the cited chunk (altered/fabricated)

    @property
    def verified(self) -> bool:
        return self.status in VERIFIED_STATUSES


class VerificationReport(BaseModel):
    """Programmatic checks only: citation validity and quote validity. Not semantic support."""

    checks: list[CitationCheck]
    structural_problems: list[str] = Field(default_factory=list)  # e.g. a claim without a citation

    @property
    def n_citations(self) -> int:
        return len(self.checks)

    @property
    def n_verified(self) -> int:
        return sum(c.verified for c in self.checks)

    @property
    def n_exact(self) -> int:
        return sum(c.status == "exact" for c in self.checks)

    @property
    def n_invalid_ids(self) -> int:
        return sum(c.status == "invalid_evidence_id" for c in self.checks)

    @property
    def passed(self) -> bool:
        return not self.structural_problems and all(c.verified for c in self.checks)

    def problems(self) -> list[str]:
        """Human-readable problem list (fed to the revision prompt)."""
        lines = list(self.structural_problems)
        for c in self.checks:
            if c.verified:
                continue
            where = f"claim {c.claim_index + 1}, citation {c.citation_index + 1} ({c.evidence_id})"
            if c.status == "invalid_evidence_id":
                lines.append(f"{where}: there is no excerpt labelled {c.evidence_id!r}.")
            elif c.status == "wrong_chunk":
                lines.append(f"{where}: the quote is not in {c.evidence_id}; it appears in a different excerpt.")
            elif c.status == "elided":
                lines.append(f"{where}: the quote joins separate passages with an ellipsis; quote one contiguous passage.")
            else:
                lines.append(f"{where}: the quote does not appear in {c.evidence_id} as written ({c.status}).")
        return lines

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.checks:
            out[c.status] = out.get(c.status, 0) + 1
        return out


class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    output_tokens: int = 0  # visible output (candidates)
    thoughts_tokens: int = 0  # thinking tokens (billed as output)
    total_tokens: int = 0
    calls: int = 0
    # Time of the calls (summed over calls, so parallel calls can add up to more than wall time):
    retries: int = 0  # retried attempts (rate limits, 503 overload, network errors)
    retry_wait_seconds: float = 0.0  # backoff slept before retries
    api_seconds: float = 0.0  # duration of the successful attempts

    def add(self, other: "LLMUsage") -> "LLMUsage":
        return LLMUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            thoughts_tokens=self.thoughts_tokens + other.thoughts_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            calls=self.calls + other.calls,
            retries=self.retries + other.retries,
            retry_wait_seconds=round(self.retry_wait_seconds + other.retry_wait_seconds, 3),
            api_seconds=round(self.api_seconds + other.api_seconds, 3),
        )


class Attempt(BaseModel):
    """One model call and what came of it (attempt 0 = first generation, 1.. = revisions)."""

    index: int
    kind: Literal["generate", "revise"]
    raw_text: str | None  # the model's reply as returned (JSON text)
    output: GroundedAnswer | None  # None when parsing or validation failed
    parse_error: str | None = None
    parse_error_kind: str | None = None  # empty_response | no_json | invalid_json | schema_error
    verification: VerificationReport | None = None
    usage: LLMUsage = Field(default_factory=LLMUsage)
    llm_seconds: float = 0.0
    verify_seconds: float = 0.0
    finish_reason: str | None = None
    model_version: str | None = None  # the model that actually served the call (from the response)
    cached: bool = False
    critique: str | None = None  # critique-mode reflection: the model's review notes
    critique_seconds: float = 0.0  # wall time of the critique call that preceded this attempt


class GenerationResult(BaseModel):
    request_id: str | None
    question: str
    evidence_ids: dict[str, str]  # label -> chunk_id, in prompt order
    dropped_chunk_ids: list[str] = Field(default_factory=list)  # removed by the context budget
    attempts: list[Attempt]
    final_index: int | None  # which attempt became the final answer (None: none parsed)
    final_output: GroundedAnswer | None  # after the verification policy
    final_verification: VerificationReport | None
    enforcement: list[str] = Field(default_factory=list)  # what the "enforce" policy removed
    usage: LLMUsage
    # context, generation, verification, reflection, total (= sum of the four, from recorded call
    # times, so a cached replay reports the original latency) and wall (this run's elapsed time)
    seconds: dict[str, float]
    settings_fingerprint: str
    prompt_version: str
    schema_version: str = SCHEMA_VERSION
    error: str | None = None  # an API failure that left no answer

    @property
    def original_output(self) -> GroundedAnswer | None:
        return self.attempts[0].output if self.attempts else None
