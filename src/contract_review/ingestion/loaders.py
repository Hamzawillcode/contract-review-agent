"""Turn contract files into Document objects: text extraction with page tracking.

Supported formats:
  .txt  read as UTF-8 (BOM tolerated), falling back to Windows-1252 with a warning.
  .pdf  pypdf, page by page. Page boundaries are recorded as PageSpan offsets so
        every chunk can report the page(s) it came from.

Every failure raises a specific DocumentError subclass (see errors.py) instead
of returning partial or garbled text.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from pathlib import Path

from contract_review.ingestion.errors import (
    CorruptedDocumentError,
    DocumentNotFoundError,
    EmptyDocumentError,
    NoExtractableTextError,
    UnsupportedFormatError,
)
from contract_review.models import Document, PageSpan

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".txt", ".pdf"}
PAGE_SEPARATOR = "\n\n"  # inserted between PDF pages in Document.text
_MAX_ID_LENGTH = 80


def make_document_id(name: str, prefix: str = "") -> str:
    """Stable, readable, URL/shell-safe ID derived from a title or file stem.

    "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT"
        -> "limeenergyco-09-09-1999-ex-10-distributor-agreement"
    Accents are folded (LECLANCHÉ -> leclanche). Long names are truncated and
    given a short hash suffix so they stay unique.
    """
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", folded.lower()).strip("-") or "document"
    if len(slug) > _MAX_ID_LENGTH:
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
        slug = f"{slug[:_MAX_ID_LENGTH].rstrip('-')}-{digest}"
    return f"{prefix}{slug}"


def load_txt(path: Path, document_id: str | None = None) -> Document:
    raw = path.read_bytes()
    if not raw.strip():
        raise EmptyDocumentError(str(path), "file is empty or whitespace only")
    if b"\x00" in raw:
        raise CorruptedDocumentError(str(path), "contains NUL bytes; this is binary data, not text")
    encoding = "utf-8-sig"
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp1252"
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError as exc:
            raise CorruptedDocumentError(str(path), f"not valid UTF-8 or Windows-1252 text ({exc})") from exc
        log.warning("%s is not UTF-8; decoded as Windows-1252", path.name)
    # Normalise line endings only. Offsets are defined on this normalised text.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise EmptyDocumentError(str(path), "no visible text after decoding")
    return Document(
        document_id=document_id or make_document_id(path.stem),
        title=path.stem,
        text=text,
        source="file",
        source_format="txt",
        source_path=str(path),
        metadata={"encoding": encoding, "file_bytes": len(raw)},
    )


def load_pdf(path: Path, document_id: str | None = None) -> Document:
    from pypdf import PdfReader  # imported lazily so .txt-only use does not import pypdf
    from pypdf.errors import EmptyFileError, FileNotDecryptedError, PyPdfError

    if path.stat().st_size == 0:
        raise EmptyDocumentError(str(path), "file is 0 bytes")
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            # Many "encrypted" PDFs use an empty user password (print/copy restrictions only).
            if not reader.decrypt(""):
                raise CorruptedDocumentError(str(path), "PDF is password-protected")
        page_texts = [page.extract_text() or "" for page in reader.pages]
    except EmptyFileError as exc:
        raise EmptyDocumentError(str(path), "PDF has no content") from exc
    except FileNotDecryptedError as exc:
        raise CorruptedDocumentError(str(path), "PDF is password-protected") from exc
    except PyPdfError as exc:
        raise CorruptedDocumentError(str(path), f"PDF could not be parsed: {exc}") from exc
    except (ValueError, KeyError, TypeError, OSError) as exc:  # malformed object trees
        raise CorruptedDocumentError(str(path), f"PDF could not be parsed: {exc!r}") from exc

    if not page_texts:
        raise EmptyDocumentError(str(path), "PDF has 0 pages")
    empty_pages = [i + 1 for i, t in enumerate(page_texts) if not t.strip()]
    if len(empty_pages) == len(page_texts):
        raise NoExtractableTextError(
            str(path), f"none of the {len(page_texts)} pages has a text layer (scanned image? OCR is not supported)"
        )
    if empty_pages:
        log.warning("%s: %d of %d pages have no extractable text: %s", path.name, len(empty_pages), len(page_texts), empty_pages[:10])

    # Join pages and remember where each page starts and ends inside the joined text.
    parts: list[str] = []
    spans: list[PageSpan] = []
    cursor = 0
    for number, page_text in enumerate(page_texts, start=1):
        if parts:
            parts.append(PAGE_SEPARATOR)
            cursor += len(PAGE_SEPARATOR)
        parts.append(page_text)
        spans.append(PageSpan(page_number=number, char_start=cursor, char_end=cursor + len(page_text)))
        cursor += len(page_text)

    return Document(
        document_id=document_id or make_document_id(path.stem),
        title=path.stem,
        text="".join(parts),
        source="file",
        source_format="pdf",
        source_path=str(path),
        pages=tuple(spans),
        metadata={"empty_pages": empty_pages, "file_bytes": path.stat().st_size},
    )


def load_document(path: Path, document_id: str | None = None) -> Document:
    """Dispatch on file suffix. Raises a DocumentError subclass on failure."""
    path = Path(path)
    if not path.is_file():
        raise DocumentNotFoundError(str(path), "file does not exist")
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return load_txt(path, document_id)
    if suffix == ".pdf":
        return load_pdf(path, document_id)
    raise UnsupportedFormatError(str(path), f"unsupported file type {suffix!r}; supported: {sorted(SUPPORTED_SUFFIXES)}")
