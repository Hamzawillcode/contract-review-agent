"""Explicit error types for documents that cannot be ingested.

The ingestion pipeline catches DocumentError per document, records the reason
and continues, so one bad file never aborts a whole batch.
"""


class DocumentError(Exception):
    """Base class: this document cannot be turned into text."""

    reason = "unreadable"

    def __init__(self, source: str, detail: str) -> None:
        super().__init__(f"{source}: {detail}")
        self.source = source
        self.detail = detail


class DocumentNotFoundError(DocumentError):
    reason = "not_found"


class UnsupportedFormatError(DocumentError):
    reason = "unsupported_format"


class EmptyDocumentError(DocumentError):
    """The file exists but contains no text (0 bytes or whitespace only)."""

    reason = "empty"


class CorruptedDocumentError(DocumentError):
    """The file cannot be parsed (broken PDF, binary data in a .txt, wrong encoding)."""

    reason = "corrupted"


class NoExtractableTextError(DocumentError):
    """A valid PDF with no text layer, e.g. a scanned contract (OCR is out of scope)."""

    reason = "no_extractable_text"
