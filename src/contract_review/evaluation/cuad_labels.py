"""Parse CUAD's SQuAD-format annotations into typed records.

What one CUAD_v1.json entry looks like (verified on the real file, 2026-12-17):

    {"title": "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT",
     "paragraphs": [{                       # always exactly ONE paragraph per contract
        "context": "<the whole contract text, 54,290 characters>",
        "qas": [                            # always exactly 41 questions, one per category
          {"id": "LIMEENERGYCO_..._AGREEMENT__Document Name",     # "<title>__<category>"
           "question": "Highlight the parts (if any) of this contract related to "
                       "\\"Document Name\\" that should be reviewed by a lawyer. "
                       "Details: The name of the contract",
           "is_impossible": false,          # true  <=> answers == []  (category absent)
           "answers": [{"text": "DISTRIBUTOR AGREEMENT", "answer_start": 44}]},
          ...]}]}

An answer is a character span: context[answer_start : answer_start + len(text)] == text.
That holds for all 13,823 answers in CUAD v1. One question can have many answers
(up to 55), and 264 questions have answers whose spans overlap each other.

Nothing in this module is ever passed to a retriever. The retriever-facing view of
an annotation is dataset.EvalQuery, which has no answer fields.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from contract_review.ingestion.cuad import CUAD_ID_PREFIX
from contract_review.ingestion.loaders import make_document_id

# Every CUAD question uses this template; only the category name and the description change.
QUESTION_TEMPLATE = re.compile(
    r'^Highlight the parts \(if any\) of this contract related to "(?P<category>[^"]+)" '
    r"that should be reviewed by a lawyer\. Details: (?P<description>.+)$",
    re.S,
)
CATEGORIES_PER_CONTRACT = 41


class AnnotationError(ValueError):
    """CUAD data that breaks an assumption the evaluation relies on."""


@dataclass(frozen=True)
class AnswerSpan:
    """One expert-labelled span: [start, end) character offsets into the contract text."""

    start: int
    end: int
    text: str

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise AnnotationError(f"invalid span [{self.start}, {self.end})")
        if self.end - self.start != len(self.text):
            raise AnnotationError("span length does not match its text")


@dataclass(frozen=True)
class CuadAnnotation:
    """One (contract, category) pair: CUAD's question and the expert answer spans (maybe none)."""

    cuad_id: str  # CUAD's own qa id: "<title>__<category>"
    title: str
    document_id: str  # the id our ingestion gave the contract ("cuad-<slug>")
    category: str
    question: str  # verbatim CUAD question
    description: str  # the "Details:" part of the question
    spans: tuple[AnswerSpan, ...]  # sorted by (start, end); empty when the clause is absent

    @property
    def is_present(self) -> bool:
        return bool(self.spans)


def parse_question(question: str) -> tuple[str, str]:
    """'Highlight the parts ... related to "Governing Law" ... Details: Which state...?'
    -> ("Governing Law", "Which state...?")."""
    match = QUESTION_TEMPLATE.match(question)
    if not match:
        raise AnnotationError(f"question does not follow the CUAD template: {question[:80]!r}")
    return match.group("category"), match.group("description").strip()


def parse_entry(entry: dict) -> list[CuadAnnotation]:
    """All 41 annotations of one CUAD contract, with every offset checked against the text."""
    title = entry["title"]
    if len(entry["paragraphs"]) != 1:
        raise AnnotationError(f"{title}: expected 1 paragraph, found {len(entry['paragraphs'])}")
    paragraph = entry["paragraphs"][0]
    context = paragraph["context"]
    document_id = make_document_id(title, prefix=CUAD_ID_PREFIX)  # same function ingestion uses
    annotations = []
    for qa in paragraph["qas"]:
        category, description = parse_question(qa["question"])
        id_category = qa["id"].rsplit("__", 1)[-1]
        if id_category != category:
            raise AnnotationError(f"{qa['id']}: id category {id_category!r} != question category {category!r}")
        spans = []
        for answer in qa["answers"]:
            start, text = answer["answer_start"], answer["text"]
            if context[start : start + len(text)] != text:
                raise AnnotationError(f"{qa['id']}: answer text does not match context at offset {start}")
            spans.append(AnswerSpan(start, start + len(text), text))
        if bool(qa.get("is_impossible")) == bool(spans):
            raise AnnotationError(f"{qa['id']}: is_impossible={qa.get('is_impossible')} but {len(spans)} answers")
        if len({(s.start, s.end) for s in spans}) != len(spans):
            raise AnnotationError(f"{qa['id']}: duplicate answer spans")
        annotations.append(
            CuadAnnotation(
                cuad_id=qa["id"],
                title=title,
                document_id=document_id,
                category=category,
                question=qa["question"],
                description=description,
                spans=tuple(sorted(spans, key=lambda s: (s.start, s.end))),
            )
        )
    categories = [a.category for a in annotations]
    if len(categories) != CATEGORIES_PER_CONTRACT or len(set(categories)) != CATEGORIES_PER_CONTRACT:
        raise AnnotationError(f"{title}: expected {CATEGORIES_PER_CONTRACT} distinct categories, found {len(set(categories))}")
    return annotations


def parse_entries(entries: Iterable[dict]) -> list[CuadAnnotation]:
    annotations: list[CuadAnnotation] = []
    for entry in entries:
        annotations.extend(parse_entry(entry))
    return annotations


def merge_spans(spans: Sequence[AnswerSpan]) -> list[tuple[int, int]]:
    """Union of possibly overlapping spans as disjoint [start, end) intervals.

    [(10, 50), (40, 80), (100, 120)] -> [(10, 80), (100, 120)]. Touching spans
    (end == next start) are merged too, because together they cover one region.
    """
    merged: list[list[int]] = []
    for span in sorted(spans, key=lambda s: (s.start, s.end)):
        if merged and span.start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], span.end)
        else:
            merged.append([span.start, span.end])
    return [(a, b) for a, b in merged]
