"""Test helpers: a minimal PDF writer, fake models and small synthetic contracts."""

from __future__ import annotations

import hashlib

import numpy as np

from contract_review.models import Document, RetrievalHit


def make_pdf(pages: list[str | None]) -> bytes:
    """A minimal valid PDF 1.4 with one Helvetica text block per page.

    `None` makes a page with no text layer (like a scanned page). Written by hand
    so tests know exactly what text the PDF contains.
    """
    page_ids = [4 + 2 * i for i in range(len(pages))]
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {len(pages)} >>".encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for text, page_id in zip(pages, page_ids):
        content_id = page_id + 1
        if text is None:
            stream = b""
        else:
            ops = ["BT", "/F1 11 Tf", "72 720 Td", "14 TL"]
            for line in text.split("\n"):
                escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                ops.append(f"({escaped}) Tj T*")
            ops.append("ET")
            stream = "\n".join(ops).encode("latin-1")
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode()
        objects[content_id] = b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for object_id in sorted(objects):
        offsets[object_id] = len(out)
        out += f"{object_id} 0 obj\n".encode() + objects[object_id] + b"\nendobj\n"
    xref = len(out)
    size = max(objects) + 1
    out += f"xref\n0 {size}\n0000000000 65535 f \n".encode()
    for object_id in range(1, size):
        out += f"{offsets[object_id]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


SAMPLE_CONTRACT = """MASTER SERVICES AGREEMENT

This Master Services Agreement is entered into by Alpha Corp and Beta LLC on the Effective Date.

ARTICLE 5 TERMINATION

5.1 Term. This Agreement starts on the Effective Date and continues for three years unless terminated earlier.

5.2 Notice. Either party may terminate this Agreement for convenience upon ninety days prior written notice to the other party.

ARTICLE 6 GOVERNING LAW

6.1 Governing Law. This Agreement is governed by the laws of the State of Delaware without regard to conflicts of law.
"""


def make_document(text: str = SAMPLE_CONTRACT, document_id: str = "doc-sample", title: str = "Sample MSA", pages=()) -> Document:
    return Document(document_id=document_id, title=title, text=text, source="file", source_format="txt", pages=tuple(pages))


def unit_vector(seed_text: str, dimension: int = 4) -> np.ndarray:
    """Deterministic pseudo-random unit vector derived from a string."""
    seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)
    vector = np.random.default_rng(seed).normal(size=dimension).astype(np.float32)
    return vector / np.linalg.norm(vector)


class FakeEmbedder:
    """Stands in for Embedder in database tests: 4-d deterministic vectors, no model download."""

    device = "cpu"

    def __init__(self, dimension: int = 4, revision: str = "fake-rev-1") -> None:
        self.dimension = dimension
        self.revision = revision

    def config_record(self) -> dict:
        return {
            "model_name": "fake-embedder", "revision": self.revision, "dimension": self.dimension,
            "normalize": True, "document_prefix": "", "query_prefix": "q: ", "max_seq_length": 512,
        }

    def embed_documents(self, texts, show_progress: bool = False) -> np.ndarray:
        return np.stack([unit_vector(t, self.dimension) for t in texts]) if texts else np.zeros((0, self.dimension), np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return unit_vector("q: " + query, self.dimension)


def make_hit(chunk_id: str, **scores) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id, document_id=chunk_id.split("#")[0], chunk_index=0, text=f"text of {chunk_id}",
        index_text=f"index text of {chunk_id}", heading_path=None, char_start=0, char_end=10,
        page_start=None, page_end=None, chunk_type="clause", **scores,
    )
