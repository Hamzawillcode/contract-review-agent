"""CLI commands that need neither the database nor neural models."""

from contract_review.cli import main
from tests.helpers import make_pdf


def test_fuse_prints_the_formula(capsys):
    assert main(["fuse", "bm25=A,B,C", "dense=C,A,D"]) == 0
    out = capsys.readouterr().out
    assert "#1   A            0.03252 = 1/(60+1) + 1/(60+2)" in out
    assert out.index(" C ") < out.index(" B ") < out.index(" D ")


def test_fuse_rejects_bad_input(capsys):
    assert main(["fuse", "bm25"]) == 2
    assert main(["fuse", "bm25=A,A"]) == 2  # duplicate ids -> ValueError -> exit code 2
    assert "duplicate" in capsys.readouterr().err


def test_extract_reports_pages_without_printing_text(tmp_path, capsys):
    path = tmp_path / "contract.pdf"
    path.write_bytes(make_pdf(["1. Term. Two years.", "2. Fees. Monthly."]))
    assert main(["extract", str(path)]) == 0
    out = capsys.readouterr().out
    assert "pages       : 2" in out and "page   2:" in out and "Fees" not in out


def test_extract_errors_are_reported_cleanly(tmp_path, capsys):
    path = tmp_path / "empty.txt"
    path.write_text("")
    assert main(["extract", str(path)]) == 2
    assert "error:" in capsys.readouterr().err
