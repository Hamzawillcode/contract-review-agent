"""Load CUAD v1 contracts as Documents.

Why the JSON and not the .txt files?
  CUAD's labels are SQuAD-style answers with `answer_start` character offsets
  into each contract's JSON `context`. Using that exact string as
  Document.text keeps chunk offsets and label offsets in the same coordinate
  system for Phase 1.2. (We checked: the .txt files are byte-identical to the
  JSON contexts for 509 of 510 contracts; the remaining one, "LECLANCHÉ S.A. ...",
  only has its file name stored in a different Unicode form.)

CUAD's text has no page breaks, so CUAD documents carry no page information.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from contract_review.ingestion.errors import EmptyDocumentError
from contract_review.ingestion.loaders import make_document_id
from contract_review.models import Document

CUAD_ID_PREFIX = "cuad-"


def load_cuad_json(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"CUAD JSON not found at {path}. Download it with: python3 -I scripts/download_cuad.py --dest data/raw"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["data"]


def select_cuad_entries(path: Path, limit: int | None = None, title_filter: str | None = None) -> list[dict]:
    """CUAD entries sorted by title (deterministic order).

    limit         take the first N contracts after sorting/filtering.
    title_filter  case-insensitive substring a title must contain.
    """
    entries = sorted(load_cuad_json(path), key=lambda entry: entry["title"])
    if title_filter:
        needle = title_filter.lower()
        entries = [e for e in entries if needle in e["title"].lower()]
    if limit is not None:
        entries = entries[:limit]
    return entries


def cuad_document(entry: dict, path: Path) -> Document:
    """Turn one CUAD JSON entry into a Document. Raises EmptyDocumentError for empty text."""
    title = entry["title"]
    context = entry["paragraphs"][0]["context"]
    if not context.strip():
        raise EmptyDocumentError(f"CUAD:{title}", "empty contract text")
    # Labels (qas/answers) are deliberately NOT copied into the document: ground truth
    # must stay out of the retrieval index so Phase 1.2's evaluation cannot leak.
    return Document(
        document_id=make_document_id(title, prefix=CUAD_ID_PREFIX),
        title=title,
        text=context,  # unmodified: CUAD answer offsets refer to this exact string
        source="cuad",
        source_format="cuad-json",
        source_path=str(path),
        metadata={"cuad_title": title},
    )


def iter_cuad_documents(path: Path, limit: int | None = None, title_filter: str | None = None) -> Iterator[Document]:
    for entry in select_cuad_entries(path, limit, title_filter):
        yield cuad_document(entry, path)
