"""Document processor: text extraction, page tracking and explicit errors."""

import pytest

from contract_review.ingestion.errors import (
    CorruptedDocumentError,
    DocumentNotFoundError,
    EmptyDocumentError,
    NoExtractableTextError,
    UnsupportedFormatError,
)
from contract_review.ingestion.loaders import PAGE_SEPARATOR, load_document, make_document_id
from tests.helpers import make_pdf


def test_txt_utf8_with_bom_and_crlf(tmp_path):
    path = tmp_path / "Supply Agreement.txt"
    path.write_bytes("﻿Section 1. Term.\r\nThe term is two years.\r\n".encode("utf-8"))
    doc = load_document(path)
    assert doc.text == "Section 1. Term.\nThe term is two years.\n"  # BOM dropped, CRLF -> LF
    assert doc.source_format == "txt" and doc.metadata["encoding"] == "utf-8-sig"
    assert doc.pages == () and doc.num_pages is None


def test_txt_cp1252_fallback(tmp_path):
    path = tmp_path / "legacy.txt"
    path.write_bytes("Licensor\x92s fee is \x80100.".encode("latin-1"))  # cp1252 apostrophe and euro sign
    doc = load_document(path)
    assert doc.text == "Licensor’s fee is €100." and doc.metadata["encoding"] == "cp1252"


@pytest.mark.parametrize("content", [b"", b"   \n\t  \n"])
def test_txt_empty(tmp_path, content):
    path = tmp_path / "empty.txt"
    path.write_bytes(content)
    with pytest.raises(EmptyDocumentError) as info:
        load_document(path)
    assert info.value.reason == "empty"


def test_txt_binary_is_corrupted(tmp_path):
    path = tmp_path / "binary.txt"
    path.write_bytes(b"PK\x03\x04\x00\x00binary zip data")
    with pytest.raises(CorruptedDocumentError):
        load_document(path)


def test_unsupported_and_missing(tmp_path):
    docx = tmp_path / "contract.docx"
    docx.write_bytes(b"not really a docx")
    with pytest.raises(UnsupportedFormatError):
        load_document(docx)
    with pytest.raises(DocumentNotFoundError):
        load_document(tmp_path / "does-not-exist.pdf")


def test_pdf_text_and_page_spans(tmp_path):
    path = tmp_path / "two_pages.pdf"
    path.write_bytes(make_pdf(["1. Term. The term is two years.", "2. Payment. Fees are due monthly."]))
    doc = load_document(path)
    assert doc.source_format == "pdf" and doc.num_pages == 2
    first, second = doc.pages
    assert "Term" in doc.text[first.char_start:first.char_end]
    assert "Payment" in doc.text[second.char_start:second.char_end]
    assert doc.text[first.char_end:second.char_start] == PAGE_SEPARATOR
    assert doc.page_at(doc.text.index("Payment")) == 2
    assert doc.page_at(doc.text.index("Term")) == 1


def test_pdf_partly_scanned_keeps_text_pages(tmp_path, caplog):
    path = tmp_path / "partly_scanned.pdf"
    path.write_bytes(make_pdf(["1. Term. Two years.", None]))
    doc = load_document(path)
    assert doc.metadata["empty_pages"] == [2]
    assert "no extractable text" in caplog.text


def test_pdf_without_text_layer(tmp_path):
    path = tmp_path / "scanned.pdf"
    path.write_bytes(make_pdf([None, None]))
    with pytest.raises(NoExtractableTextError) as info:
        load_document(path)
    assert info.value.reason == "no_extractable_text"


def test_pdf_corrupted_and_empty(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\nthis is not a real pdf body \x00\x01\x02")
    with pytest.raises((CorruptedDocumentError, EmptyDocumentError)):
        load_document(broken)
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(EmptyDocumentError):
        load_document(empty)


def test_document_ids_are_stable_ascii_slugs():
    assert make_document_id("LECLANCHÉ S.A. - Supply Agreement") == make_document_id("LECLANCHÉ S.A. - Supply Agreement")
    slug = make_document_id("LECLANCHÉ S.A. - Supply Agreement", prefix="cuad-")
    assert slug.startswith("cuad-") and slug.isascii() and " " not in slug
    long_id = make_document_id("x" * 300)
    assert len(long_id) <= 90  # truncated slug + hash suffix keeps ids unique
    assert make_document_id("a" * 300) != make_document_id("a" * 299 + "b")
