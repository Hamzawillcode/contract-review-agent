"""Build the CUAD retrieval evaluation dataset.

Two files, deliberately separate (TREC-style "topics" and "qrels"):

    queries.jsonl       what the RETRIEVER may see: query id, setting, split, category,
                        the document filter and CUAD's question. No answers, no offsets.
    ground_truth.jsonl  what only the SCORER reads: answer spans, their offsets and the
                        relevant chunk ids derived from them (relevance.py).

Two evaluation settings:

    contract  one query per (contract, category) with >= 1 expert answer. The search is
              filtered to that contract: "find the governing-law clause in THIS agreement".
              This is how the Contract Review Agent uses retrieval, so it is the primary setting.
    corpus    one query per (split, category). The search covers every contract of the split
              with no contract filter: "find governing-law clauses across this portfolio".
              Relevant = every chunk of any contract in the split that overlaps a span of
              that category. Secondary setting, reported separately.

(contract, category) pairs whose clause is absent (14,208 of 20,910) have no relevant
chunk, so Recall, MRR and nDCG are undefined for them; they are counted in the dataset
card but are not retrieval queries.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from contract_review.evaluation.cuad_labels import CuadAnnotation, parse_entries
from contract_review.evaluation.relevance import RELEVANCE_RULE, ChunkSpan, match_spans
from contract_review.evaluation.splits import SplitManifest
from contract_review.ingestion.cuad import CUAD_ID_PREFIX
from contract_review.ingestion.loaders import make_document_id

DATASET_VERSION = "cuad-retrieval-v1"
SETTINGS = ("contract", "corpus")

# How the query TEXT is formed. Only the first is CUAD's original wording. The other two are
# deterministic rewrites of that same question (no model, no hand-written text), used in the
# query-formulation experiment. None of them is derived from the answers.
FORMULATIONS = {
    "cuad_question": "CUAD's original question, verbatim (the CUAD template plus the category description)",
    "category_description": "rule-based rewrite of the CUAD question: '<category>. <description>' (template words removed)",
    "category_name": "rule-based rewrite of the CUAD question: the category name only",
}


@dataclass(frozen=True)
class EvalQuery:
    """Everything a retriever is allowed to know about a query. There are no answer fields."""

    query_id: str
    setting: str  # "contract" | "corpus"
    split: str
    category: str
    document_ids: tuple[str, ...]  # the search filter
    question: str  # CUAD's verbatim question
    description: str  # the "Details:" part of that question

    def text(self, formulation: str = "cuad_question") -> str:
        if formulation == "cuad_question":
            return self.question
        if formulation == "category_description":
            return f"{self.category}. {self.description}"
        if formulation == "category_name":
            return self.category
        raise ValueError(f"unknown query formulation {formulation!r}; choose from {sorted(FORMULATIONS)}")


@dataclass(frozen=True)
class GroundTruth:
    """Scorer-only view of a query: the relevant chunks and where they came from."""

    query_id: str
    setting: str
    split: str
    category: str
    relevant_chunk_ids: tuple[str, ...]
    # Contract setting: one entry per expert span (start, end, chunk_ids, contained_in).
    # Corpus setting: empty (the per-contract records hold the spans).
    spans: tuple[dict[str, Any], ...] = ()
    n_spans: int = 0
    unmatched_spans: int = 0  # spans that overlap no stored chunk
    n_documents_with_clause: int = 1
    n_candidates: int = 0  # chunks the search can return (the contract's, or the split's); for the random baseline

    @property
    def evaluable(self) -> bool:
        return bool(self.relevant_chunk_ids)


@dataclass
class Dataset:
    queries: list[EvalQuery]
    ground_truth: dict[str, GroundTruth]
    card: dict[str, Any] = field(default_factory=dict)


def contract_query_id(document_id: str, category: str) -> str:
    return f"{document_id}::{category}"


def corpus_query_id(split: str, category: str) -> str:
    return f"corpus::{split}::{category}"


# ---------------------------------------------------------------------- building
def _chunk_spans_by_document(rows: Iterable[dict]) -> dict[str, list[ChunkSpan]]:
    by_document: dict[str, list[ChunkSpan]] = defaultdict(list)
    for row in rows:
        by_document[row["document_id"]].append(ChunkSpan(row["chunk_id"], row["char_start"], row["char_end"]))
    return by_document


def verify_chunk_offsets(rows: Iterable[dict], contexts: dict[str, str]) -> int:
    """Check context[char_start:char_end] == stored chunk text for every chunk. Returns the count."""
    checked = 0
    for row in rows:
        context = contexts.get(row["document_id"])
        if context is None:
            raise ValueError(f"chunk {row['chunk_id']} belongs to a document that is not in CUAD")
        if context[row["char_start"] : row["char_end"]] != row["text"]:
            raise ValueError(f"chunk {row['chunk_id']}: stored text is not the CUAD context slice [{row['char_start']}:{row['char_end']}]")
        checked += 1
    return checked


def build_dataset(entries: Sequence[dict], manifest: SplitManifest, chunk_rows: Sequence[dict], extra_card: dict | None = None) -> Dataset:
    """entries: CUAD_v1.json "data"; chunk_rows: ChunkStore.chunk_offsets(with_text=True)."""
    annotations = parse_entries(entries)
    contexts = {make_document_id(e["title"], prefix=CUAD_ID_PREFIX): e["paragraphs"][0]["context"] for e in entries}
    checked_chunks = verify_chunk_offsets(chunk_rows, contexts) if chunk_rows and "text" in chunk_rows[0] else 0
    chunks_by_document = _chunk_spans_by_document(chunk_rows)
    split_of_title = manifest.split_of()
    missing = sorted({a.document_id for a in annotations} - chunks_by_document.keys())
    if missing:
        raise ValueError(f"{len(missing)} CUAD contracts have no chunks in the database (run `cra ingest cuad`), e.g. {missing[:2]}")

    queries: list[EvalQuery] = []
    truths: dict[str, GroundTruth] = {}
    by_split_category: dict[tuple[str, str], list[GroundTruth]] = defaultdict(list)
    category_info: dict[str, CuadAnnotation] = {}
    for annotation in annotations:
        category_info.setdefault(annotation.category, annotation)
        split = split_of_title.get(annotation.title)
        if split is None:
            raise ValueError(f"{annotation.title!r} is not in the split manifest")
        if not annotation.is_present:
            continue
        matches = match_spans(chunks_by_document[annotation.document_id], annotation.spans)
        relevant: dict[str, None] = {}
        for match in matches:
            for chunk_id in match.chunk_ids:
                relevant.setdefault(chunk_id, None)
        query_id = contract_query_id(annotation.document_id, annotation.category)
        queries.append(
            EvalQuery(query_id, "contract", split, annotation.category, (annotation.document_id,), annotation.question, annotation.description)
        )
        truth = GroundTruth(
            query_id=query_id,
            setting="contract",
            split=split,
            category=annotation.category,
            relevant_chunk_ids=tuple(relevant),
            spans=tuple(
                {"start": s.start, "end": s.end, "chunk_ids": list(m.chunk_ids), "contained_in": list(m.contained_in)}
                for s, m in zip(annotation.spans, matches)
            ),
            n_spans=len(annotation.spans),
            unmatched_spans=sum(1 for m in matches if not m.matched),
            n_candidates=len(chunks_by_document[annotation.document_id]),
        )
        truths[query_id] = truth
        by_split_category[(split, annotation.category)].append(truth)

    for split, titles in manifest.splits.items():
        document_ids = tuple(sorted(manifest.document_ids(split)))
        for category in sorted(category_info):
            members = by_split_category.get((split, category), [])
            query_id = corpus_query_id(split, category)
            info = category_info[category]
            queries.append(EvalQuery(query_id, "corpus", split, category, document_ids, info.question, info.description))
            relevant = tuple(chunk_id for truth in members for chunk_id in truth.relevant_chunk_ids)
            truths[query_id] = GroundTruth(
                query_id=query_id, setting="corpus", split=split, category=category, relevant_chunk_ids=relevant,
                n_spans=sum(t.n_spans for t in members), unmatched_spans=sum(t.unmatched_spans for t in members),
                n_documents_with_clause=len(members),
                n_candidates=sum(len(chunks_by_document[d]) for d in document_ids),
            )

    queries.sort(key=lambda q: (q.setting, q.split, q.query_id))
    assert_no_answer_text_in_queries(queries, annotations)
    card = dataset_card(queries, truths, annotations, manifest, checked_chunks)
    card.update(extra_card or {})
    return Dataset(queries=queries, ground_truth=truths, card=card)


def assert_no_answer_text_in_queries(queries: Sequence[EvalQuery], annotations: Sequence[CuadAnnotation], min_chars: int = 20) -> None:
    """Leakage guard: no expert answer (>= min_chars) may appear inside any query text we can send."""
    texts = {f: {q.text(f) for q in queries} for f in FORMULATIONS}
    all_text = "\n".join(t for group in texts.values() for t in group)
    for annotation in annotations:
        for span in annotation.spans:
            if len(span.text) >= min_chars and span.text in all_text:
                raise ValueError(f"answer text of {annotation.cuad_id} appears in a query text: ground-truth leakage")


def dataset_card(queries, truths, annotations, manifest: SplitManifest, checked_chunks: int) -> dict[str, Any]:
    split_of_title = manifest.split_of()
    per_split: dict[str, dict[str, Any]] = {}
    for split in manifest.splits:
        anns = [a for a in annotations if split_of_title[a.title] == split]
        contract_truths = [t for t in truths.values() if t.setting == "contract" and t.split == split]
        rel_counts = Counter(min(len(t.relevant_chunk_ids), 10) for t in contract_truths)
        span_total = sum(t.n_spans for t in contract_truths)
        split_spans = sum(1 for t in contract_truths for s in t.spans if s["chunk_ids"] and not s["contained_in"])
        per_split[split] = {
            "contracts": len(manifest.splits[split]),
            "category_pairs": len(anns),
            "present_pairs (contract queries)": len(contract_truths),
            "absent_pairs (not queries)": len(anns) - len(contract_truths),
            "answer_spans": span_total,
            "spans_inside_one_chunk": sum(1 for t in contract_truths for s in t.spans if s["contained_in"]),
            "spans_split_across_chunks": split_spans,
            "spans_matching_no_chunk": sum(t.unmatched_spans for t in contract_truths),
            "contract_queries_without_relevant_chunk": sum(1 for t in contract_truths if not t.evaluable),
            "relevant_chunks_per_contract_query (10 = 10+)": dict(sorted(rel_counts.items())),
            "corpus_queries_evaluable": sum(1 for t in truths.values() if t.setting == "corpus" and t.split == split and t.evaluable),
            "present_pairs_by_category": dict(sorted(Counter(t.category for t in contract_truths).items())),
        }
    return {
        "version": DATASET_VERSION,
        "relevance_rule": RELEVANCE_RULE,
        "formulations": FORMULATIONS,
        "split_version": manifest.version,
        "split_sha256": manifest.sha256,
        "split_seed": manifest.seed,
        "chunks_offset_checked": checked_chunks,
        "queries": {s: sum(1 for q in queries if q.setting == s) for s in SETTINGS},
        "per_split": per_split,
    }


# ---------------------------------------------------------------------- files
QUERIES_FILE = "queries.jsonl"
GROUND_TRUTH_FILE = "ground_truth.jsonl"
CARD_FILE = "dataset_card.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(dataset: Dataset, directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / QUERIES_FILE).open("w", encoding="utf-8") as handle:
        for query in dataset.queries:
            handle.write(json.dumps(asdict(query), ensure_ascii=False) + "\n")
    with (directory / GROUND_TRUTH_FILE).open("w", encoding="utf-8") as handle:
        for query_id in sorted(dataset.ground_truth):
            handle.write(json.dumps(asdict(dataset.ground_truth[query_id]), ensure_ascii=False) + "\n")
    hashes = {QUERIES_FILE: _sha256(directory / QUERIES_FILE), GROUND_TRUTH_FILE: _sha256(directory / GROUND_TRUTH_FILE)}
    dataset.card["files_sha256"] = hashes
    (directory / CARD_FILE).write_text(json.dumps(dataset.card, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return hashes


def load_queries(directory: Path, split: str | None = None, setting: str | None = None) -> list[EvalQuery]:
    """Retriever input only. Reads queries.jsonl and nothing else."""
    path = directory / QUERIES_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build the dataset with `cra eval dataset`.")
    queries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        query = EvalQuery(**{**raw, "document_ids": tuple(raw["document_ids"])})
        if (split is None or query.split == split) and (setting is None or query.setting == setting):
            queries.append(query)
    return queries


def load_ground_truth(directory: Path) -> dict[str, GroundTruth]:
    """Scorer input only."""
    path = directory / GROUND_TRUTH_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build the dataset with `cra eval dataset`.")
    truths = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        raw["relevant_chunk_ids"] = tuple(raw["relevant_chunk_ids"])
        raw["spans"] = tuple(raw["spans"])
        truths[raw["query_id"]] = GroundTruth(**raw)
    return truths


def load_card(directory: Path) -> dict[str, Any]:
    return json.loads((directory / CARD_FILE).read_text(encoding="utf-8"))
