"""The generator evaluation dataset (cuad-generation-v1).

One example = one (contract, category) pair with a constructed question. Files, kept apart so
that nothing an evaluator knows can reach the generator:

  inputs.jsonl       generator side: example_id, split, document_id, category, question,
                     question_source. No answers, no labels.
  evidence.jsonl     runner side: the chunk ids to show for each evidence setting.
                       oracle    - answerable: up to ORACLE_MAX chunks that overlap the expert spans
                                   (relevance-v1), most-overlapping first, shown in document order;
                                   unanswerable: there is no expert evidence, so the retriever's
                                   top 5 are used (they are distractors by construction).
                       retrieved - the optimized retriever's top 10 (hybrid + cross-encoder,
                                   query "<category>. <description>", searched within the contract).
                     The runner passes chunk TEXT only; it never sees why a chunk was chosen.
  references.jsonl   evaluator side: answer type, answerable flag, reference answers, expert spans,
                     relevant chunk ids, CUAD's own question and CSV answer, answer-in-evidence check.
  retrieval_trace.jsonl  evaluator side: retrieval scores of the top 10 (for analysis only).
  dataset_card.json  counts, seeds, exclusions with reasons, file hashes, provenance.

Splits (contract-level, from cuad-split-v1):
  dev  - examples from the 102 Phase 1.2 dev contracts. All generator tuning happens here.
  test - examples from the 306 reserved contracts ("train" in cuad-split-v1), never used in
         Phase 1.2. The official CUAD test contracts are NOT used: Phase 1.2 already evaluated
         and inspected them.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from contract_review.evaluation.cuad_labels import CuadAnnotation, parse_entries
from contract_review.evaluation.generation.normalize import canonical_dates, normalize_answer
from contract_review.evaluation.generation.questions import (
    CLAUSE,
    DATE_CATEGORIES,
    QUESTION_SOURCE,
    QUESTIONS,
    SHORT,
)
from contract_review.evaluation.relevance import ChunkSpan, overlap, relevant_chunk_ids
from contract_review.evaluation.splits import SplitManifest

DATASET_VERSION = "cuad-generation-v1"
ORACLE_MAX = 5
RETRIEVED_DEPTH = 10
DISTRACTOR_K = 5
DEFAULT_SEED = 20261218
SAMPLING = {  # split -> (answerable per category, unanswerable per category, source split in cuad-split-v1)
    "dev": (3, 1, "dev"),
    "test": (4, 1, "train"),
}
CONTAINMENT_MIN = 0.75  # share of reference tokens that must appear in the evidence (short answers)

INPUTS_FILE = "inputs.jsonl"
EVIDENCE_FILE = "evidence.jsonl"
REFERENCES_FILE = "references.jsonl"
TRACE_FILE = "retrieval_trace.jsonl"
CARD_FILE = "dataset_card.json"


# --------------------------------------------------------------------------- records
@dataclass(frozen=True)
class GenInput:
    example_id: str
    split: str
    document_id: str
    category: str
    question: str
    question_source: str = QUESTION_SOURCE


@dataclass(frozen=True)
class GenEvidence:
    example_id: str
    oracle: tuple[str, ...]
    retrieved: tuple[str, ...]  # ranked, RETRIEVED_DEPTH long (or shorter for tiny contracts)


@dataclass(frozen=True)
class GenReference:
    example_id: str
    split: str
    document_id: str
    category: str
    answer_type: str  # short | clause
    answerable: bool  # the clause/value is present in the contract (CUAD)
    oracle_kind: str  # expert_chunks | retrieved_distractors
    reference_short: str | None  # CSV human-input answer (short type) or "Yes" (clause type); None if unanswerable
    reference_text: str | None  # short type: CSV answer; clause type: the expert spans joined
    spans: tuple[dict[str, Any], ...]  # expert spans: start, end, text
    relevant_chunk_ids: tuple[str, ...]  # every chunk overlapping an expert span (relevance-v1)
    oracle_span_coverage: float | None  # share of expert-span characters inside the oracle chunks
    cuad_question: str
    csv_answer: str | None
    evidence_check: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- CUAD CSV answers
def _title_key(text: str) -> str:
    text = text.strip().strip("'")
    for ext in (".pdf", ".PDF", ".txt"):
        if text.endswith(ext):
            text = text[: -len(ext)]
    return re.sub(r"[^a-z0-9]", "", text.lower())


def load_csv_answers(path: Path, titles: Sequence[str]) -> dict[tuple[str, str], str]:
    """(title, category) -> CUAD human-input answer from master_clauses.csv ('' when blank)."""
    by_key = {_title_key(t): t for t in titles}
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    answer_columns: dict[str, str] = {}
    for header in rows[0]:
        if "answer" in header.lower():
            answer_columns[norm(re.split(r"-\s*answer", header, flags=re.I)[0])] = header
    out: dict[tuple[str, str], str] = {}
    unmatched = []
    for row in rows:
        title = by_key.get(_title_key(row["Filename"]))
        if title is None:
            unmatched.append(row["Filename"])
            continue
        for category in QUESTIONS:
            column = answer_columns.get(norm(category))
            if column is None:
                raise ValueError(f"master_clauses.csv has no answer column for {category!r}")
            out[(title, category)] = (row[column] or "").strip()
    if unmatched:
        raise ValueError(f"{len(unmatched)} CSV rows match no CUAD title, e.g. {unmatched[:3]}")
    return out


# --------------------------------------------------------------------------- answer-in-evidence check
def answer_in_text(reference: str, text: str, category: str) -> dict[str, Any]:
    """Does `text` contain the short reference answer? Dates: the canonical date appears;
    other values: at least CONTAINMENT_MIN of the reference's normalised tokens appear."""
    if category in DATE_CATEGORIES:
        ref_dates = canonical_dates(reference)
        if not ref_dates:
            return {"method": "date", "found": False, "detail": "reference has no parseable date"}
        target = ref_dates[0]
        found = canonical_dates(text)
        if target[1] is None:  # year only (blank day and month)
            ok = any(d[0] == target[0] for d in found)
        else:
            ok = target in found
        return {"method": "date", "found": ok, "target": list(target)}
    ref_tokens = normalize_answer(reference).split()
    if category == "Renewal Term":
        # "successive" is CUAD's unified-form marker for repeated renewals ("successive 1 year"),
        # not contract wording ("renew for additional one (1) year periods"), so it is not required.
        ref_tokens = [t for t in ref_tokens if t != "successive"]
    text_tokens = set(normalize_answer(text).split())
    if not ref_tokens:
        return {"method": "tokens", "found": False, "detail": "empty reference"}
    share = sum(t in text_tokens for t in ref_tokens) / len(ref_tokens)
    return {"method": "tokens", "found": share >= CONTAINMENT_MIN, "containment": round(share, 3)}


# --------------------------------------------------------------------------- building
def _oracle_chunks(chunks: Sequence[ChunkSpan], annotation: CuadAnnotation) -> tuple[list[str], float]:
    """Up to ORACLE_MAX relevant chunks (most span characters first), returned in document order,
    and the share of span characters they cover."""
    spans = annotation.spans
    scored = []
    for chunk in chunks:
        chars = sum(overlap(chunk.char_start, chunk.char_end, s.start, s.end) for s in spans)
        if chars > 0:
            scored.append((chars, chunk))
    scored.sort(key=lambda item: (-item[0], item[1].char_start))
    chosen = sorted((c for _, c in scored[:ORACLE_MAX]), key=lambda c: c.char_start)
    total = sum(s.end - s.start for s in spans)
    covered = sum(overlap(c.char_start, c.char_end, s.start, s.end) for c in chosen for s in spans)
    return [c.chunk_id for c in chosen], round(min(1.0, covered / total), 4) if total else 0.0


def build_generation_dataset(
    entries: Sequence[dict],
    manifest: SplitManifest,
    csv_answers: dict[tuple[str, str], str],
    chunk_rows: Sequence[dict],
    retrieve: Callable[[str, str], list[dict[str, Any]]],
    seed: int = DEFAULT_SEED,
    sampling: dict[str, tuple[int, int, str]] = SAMPLING,
) -> dict[str, Any]:
    """`retrieve(document_id, category)` returns the optimized retriever's ranked hits as dicts with
    chunk_id and scores (called only for sampled examples)."""
    annotations = parse_entries(entries)
    by_document: dict[str, list[ChunkSpan]] = defaultdict(list)
    text_of: dict[str, str] = {}
    for row in chunk_rows:
        by_document[row["document_id"]].append(ChunkSpan(row["chunk_id"], row["char_start"], row["char_end"]))
        text_of[row["chunk_id"]] = row["text"]
    split_of = manifest.split_of()
    title_of_doc = {a.document_id: a.title for a in annotations}

    rng = random.Random(seed)
    inputs: list[GenInput] = []
    evidence: list[GenEvidence] = []
    references: list[GenReference] = []
    traces: list[dict[str, Any]] = []
    exclusions: Counter = Counter()
    pool_sizes: dict[str, dict[str, Any]] = {}

    for split, (n_answerable, n_unanswerable, source_split) in sampling.items():
        answerable_pool: dict[str, list[tuple[CuadAnnotation, dict]]] = defaultdict(list)
        unanswerable_pool: dict[str, list[CuadAnnotation]] = defaultdict(list)
        for a in annotations:
            if split_of.get(a.title) != source_split:
                continue
            qtype = QUESTIONS[a.category][1]
            csv_answer = csv_answers.get((a.title, a.category), "")
            if a.is_present:
                if qtype == SHORT:
                    if not csv_answer:
                        exclusions[f"{split}: short answer missing in master_clauses.csv"] += 1
                        continue
                    oracle_ids, _ = _oracle_chunks(by_document[a.document_id], a)
                    check = answer_in_text(csv_answer, "\n".join(text_of[c] for c in oracle_ids), a.category)
                    if not check["found"]:
                        exclusions[f"{split}: CSV answer not found in the expert evidence ({a.category})"] += 1
                        continue
                    answerable_pool[a.category].append((a, check))
                else:
                    if qtype == CLAUSE and csv_answer == "No":
                        exclusions[f"{split}: spans present but CSV says No"] += 1
                        continue
                    answerable_pool[a.category].append((a, {"method": "expert_spans", "found": True}))
            else:
                # Absent in the JSON; also require the CSV to agree (blank, or "No").
                if csv_answer and csv_answer != "No":
                    exclusions[f"{split}: no spans but the CSV has an answer"] += 1
                    continue
                unanswerable_pool[a.category].append(a)

        pool_sizes[split] = {
            "answerable": {c: len(v) for c, v in sorted(answerable_pool.items())},
            "unanswerable": {c: len(v) for c, v in sorted(unanswerable_pool.items())},
        }
        sampled: list[tuple[CuadAnnotation, bool, dict]] = []
        for category in QUESTIONS:  # fixed category order, then a seeded sample within each
            pool = sorted(answerable_pool.get(category, []), key=lambda item: item[0].document_id)
            for a, check in rng.sample(pool, min(n_answerable, len(pool))):
                sampled.append((a, True, check))
            negatives = sorted(unanswerable_pool.get(category, []), key=lambda a: a.document_id)
            for a in rng.sample(negatives, min(n_unanswerable, len(negatives))):
                sampled.append((a, False, {}))

        for number, (a, answerable, check) in enumerate(sampled, 1):
            example_id = f"{split}-{number:03d}"
            hits = retrieve(a.document_id, a.category)
            retrieved_ids = tuple(h["chunk_id"] for h in hits[:RETRIEVED_DEPTH])
            relevant = tuple(relevant_chunk_ids(by_document[a.document_id], a.spans)) if answerable else ()
            if answerable:
                oracle_ids, coverage = _oracle_chunks(by_document[a.document_id], a)
                oracle_kind = "expert_chunks"
            else:
                oracle_ids, coverage = list(retrieved_ids[:DISTRACTOR_K]), None
                oracle_kind = "retrieved_distractors"
            qtype = QUESTIONS[a.category][1]
            csv_answer = csv_answers.get((a.title, a.category), "") or None
            if answerable:
                reference_short = csv_answer if qtype == SHORT else "Yes"
                reference_text = csv_answer if qtype == SHORT else "\n".join(s.text for s in a.spans)
            else:
                reference_short = reference_text = None
            inputs.append(GenInput(example_id, split, a.document_id, a.category, QUESTIONS[a.category][0]))
            evidence.append(GenEvidence(example_id, tuple(oracle_ids), retrieved_ids))
            references.append(
                GenReference(
                    example_id=example_id,
                    split=split,
                    document_id=a.document_id,
                    category=a.category,
                    answer_type=qtype,
                    answerable=answerable,
                    oracle_kind=oracle_kind,
                    reference_short=reference_short,
                    reference_text=reference_text,
                    spans=tuple({"start": s.start, "end": s.end, "text": s.text} for s in a.spans),
                    relevant_chunk_ids=relevant,
                    oracle_span_coverage=coverage,
                    cuad_question=a.question,
                    csv_answer=csv_answer,
                    evidence_check=check,
                )
            )
            traces.append({"example_id": example_id, "hits": hits[:RETRIEVED_DEPTH]})

    assert_no_reference_in_questions(inputs, references)
    card = {
        "version": DATASET_VERSION,
        "seed": seed,
        "split_manifest": {"version": manifest.version, "sha256": manifest.sha256},
        "sampling": {s: {"answerable_per_category": a, "unanswerable_per_category": u, "contracts_from": src} for s, (a, u, src) in sampling.items()},
        "oracle_max_chunks": ORACLE_MAX,
        "retrieved_depth": RETRIEVED_DEPTH,
        "question_source": QUESTION_SOURCE,
        "counts": _counts(references),
        "exclusions": dict(sorted(exclusions.items())),
        "pool_sizes": pool_sizes,
        "contracts": {s: len({r.document_id for r in references if r.split == s}) for s in sampling},
        "titles_used": sorted({title_of_doc[r.document_id] for r in references}),
    }
    return {"inputs": inputs, "evidence": evidence, "references": references, "traces": traces, "card": card}


def _counts(references: Sequence[GenReference]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in sorted({r.split for r in references}):
        rows = [r for r in references if r.split == split]
        out[split] = {
            "examples": len(rows),
            "answerable": sum(r.answerable for r in rows),
            "unanswerable": sum(not r.answerable for r in rows),
            "short": sum(r.answer_type == SHORT and r.answerable for r in rows),
            "clause": sum(r.answer_type == CLAUSE and r.answerable for r in rows),
            "categories": len({r.category for r in rows}),
        }
    return out


def assert_no_reference_in_questions(inputs: Sequence[GenInput], references: Sequence[GenReference], min_chars: int = 4) -> None:
    """Leak check: no question contains its own reference answer."""
    by_id = {r.example_id: r for r in references}
    for item in inputs:
        reference = by_id[item.example_id]
        for value in (reference.csv_answer, *(s["text"] for s in reference.spans)):
            if value and len(value) >= min_chars and value.lower() in item.question.lower():
                raise ValueError(f"{item.example_id}: the question contains reference text {value[:40]!r}")


# --------------------------------------------------------------------------- files
def _write_jsonl(path: Path, rows: Sequence[Any]) -> str:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            data = asdict(row) if hasattr(row, "__dataclass_fields__") else row
            handle.write(json.dumps(data, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_generation_dataset(dataset: dict[str, Any], directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {
        INPUTS_FILE: _write_jsonl(directory / INPUTS_FILE, dataset["inputs"]),
        EVIDENCE_FILE: _write_jsonl(directory / EVIDENCE_FILE, dataset["evidence"]),
        REFERENCES_FILE: _write_jsonl(directory / REFERENCES_FILE, dataset["references"]),
        TRACE_FILE: _write_jsonl(directory / TRACE_FILE, dataset["traces"]),
    }
    card = {**dataset["card"], "files_sha256": hashes}
    (directory / CARD_FILE).write_text(json.dumps(card, indent=1, ensure_ascii=False) + "\n")
    return hashes


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_inputs(directory: Path, split: str | None = None) -> list[GenInput]:
    rows = [GenInput(**r) for r in _read_jsonl(directory / INPUTS_FILE)]
    return [r for r in rows if split is None or r.split == split]


def load_evidence(directory: Path) -> dict[str, GenEvidence]:
    return {r["example_id"]: GenEvidence(r["example_id"], tuple(r["oracle"]), tuple(r["retrieved"])) for r in _read_jsonl(directory / EVIDENCE_FILE)}


def load_references(directory: Path) -> dict[str, GenReference]:
    """Evaluator only. The runner module never imports this function (checked by a test)."""
    out = {}
    for r in _read_jsonl(directory / REFERENCES_FILE):
        r["spans"] = tuple(r["spans"])
        r["relevant_chunk_ids"] = tuple(r["relevant_chunk_ids"])
        out[r["example_id"]] = GenReference(**r)
    return out


def load_traces(directory: Path) -> dict[str, list[dict[str, Any]]]:
    return {r["example_id"]: r["hits"] for r in _read_jsonl(directory / TRACE_FILE)}


def load_card(directory: Path) -> dict[str, Any]:
    return json.loads((directory / CARD_FILE).read_text())
