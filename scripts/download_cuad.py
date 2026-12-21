"""Download and extract CUAD v1 (Contract Understanding Atticus Dataset).

Source : Zenodo record 4595826 (DOI 10.5281/zenodo.4595826), licence CC BY 4.0.
Verify : the archive's MD5 must match the checksum Zenodo publishes for the file.

Uses only the Python standard library, so it runs before the project
environment exists:

    python3 -I scripts/download_cuad.py --dest data/raw

The script is idempotent. It skips the download if a verified archive is
already present, and skips extraction if the extracted folder is complete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ZENODO_RECORD = "4595826"
FILE_NAME = "CUAD_v1.zip"
DOWNLOAD_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{FILE_NAME}/content"
EXPECTED_MD5 = "c38f490a984420b8a62600db401fafd5"
EXPECTED_BYTES_APPROX = 105_900_000
CHUNK_BYTES = 1 << 20  # 1 MiB


def md5_of_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path) -> str:
    """Stream the file to <target>.part while hashing it. Returns the MD5 hex digest."""
    partial = target.with_suffix(target.suffix + ".part")
    digest = hashlib.md5()
    request = urllib.request.Request(url, headers={"User-Agent": "cuad-downloader/1.0"})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
        total = int(response.headers.get("Content-Length") or EXPECTED_BYTES_APPROX)
        received, next_report = 0, 0.1
        while block := response.read(CHUNK_BYTES):
            out.write(block)
            digest.update(block)
            received += len(block)
            if received / total >= next_report:
                rate = received / max(time.monotonic() - started, 1e-6) / 1e6
                print(f"  downloaded {received / 1e6:6.1f} / {total / 1e6:.1f} MB ({rate:.1f} MB/s)", flush=True)
                next_report += 0.1
    partial.replace(target)
    return digest.hexdigest()


def safe_extract(archive: Path, dest: Path) -> int:
    """Extract the archive, rejecting absolute paths and '..' (path traversal) and skipping macOS junk."""
    extracted = 0
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise RuntimeError(f"Unsafe path in archive: {member.filename!r}")
            if name.parts and (name.parts[0] == "__MACOSX" or name.name == ".DS_Store"):
                continue
            zf.extract(member, dest)
            extracted += 1
    return extracted


def summarise(root: Path) -> dict:
    return {
        "txt_files": len(list(root.rglob("*.txt"))),
        "pdf_files": len(list(root.rglob("*.pdf"))) + len(list(root.rglob("*.PDF"))),
        "has_CUAD_v1_json": any(root.rglob("CUAD_v1.json")),
        "has_master_clauses_csv": any(root.rglob("master_clauses.csv")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=Path("data/raw"), help="Folder for the archive and extracted data")
    args = parser.parse_args()

    dest: Path = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / FILE_NAME
    extract_root = dest / "cuad_v1"
    marker = extract_root / ".extracted_ok"

    if archive.exists() and md5_of_file(archive) == EXPECTED_MD5:
        print(f"[skip] {archive} already present and verified (md5 {EXPECTED_MD5})")
    else:
        print(f"[download] {DOWNLOAD_URL}")
        actual = download(DOWNLOAD_URL, archive)
        if actual != EXPECTED_MD5:
            archive.unlink(missing_ok=True)
            print(f"[error] MD5 mismatch: expected {EXPECTED_MD5}, got {actual}. Archive deleted.", file=sys.stderr)
            return 1
        print(f"[verified] md5 {actual}")

    if marker.exists():
        print(f"[skip] already extracted to {extract_root}")
    else:
        extract_root.mkdir(parents=True, exist_ok=True)
        count = safe_extract(archive, extract_root)
        marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
        print(f"[extracted] {count} entries -> {extract_root}")

    summary = summarise(extract_root)
    provenance = {
        "dataset": "CUAD v1 (Contract Understanding Atticus Dataset)",
        "source": f"https://zenodo.org/records/{ZENODO_RECORD}",
        "doi": "10.5281/zenodo.4595826",
        "license": "CC BY 4.0",
        "file": FILE_NAME,
        "md5": EXPECTED_MD5,
        **summary,
    }
    (dest / "CUAD_v1.provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
