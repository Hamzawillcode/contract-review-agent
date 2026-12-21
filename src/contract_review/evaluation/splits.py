"""Contract-level train / dev / test split of CUAD.

Why split by CONTRACT, never by query or chunk? The 41 queries of one contract
share its drafting style, its defined terms and its chunk boundaries. If some of
them were used for tuning and others for the final test, the test would partly
re-measure what tuning already saw. So every query of a contract goes to the
same split.

How the split is made (version cuad-split-v1):
  * test  = CUAD's official test set (102 contracts, test.json in the CUAD GitHub
            data.zip). Keeping the official test set makes later extraction results
            comparable with the CUAD paper.
  * dev   = DEV_SIZE contracts drawn from the 408 official training contracts with
            random.Random(seed).shuffle over the sorted titles: reproducible on any
            machine and any Python version that keeps the Mersenne Twister shuffle.
  * train = the remaining training contracts. Phase 1.2 never reads them; they are
            kept untouched for later phases (for example few-shot examples).

Phase 1.2 tunes on dev and reports final numbers on test.
The committed manifest (config/eval/cuad_split_v1.json) is the source of truth;
make_split() regenerates it, and a test checks the two agree.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from contract_review.ingestion.cuad import CUAD_ID_PREFIX
from contract_review.ingestion.loaders import make_document_id

SPLIT_VERSION = "cuad-split-v1"
SPLITS = ("train", "dev", "test")
DEFAULT_SEED = 20261217
DEV_SIZE = 102  # same size as the official test set (20% of 510)


@dataclass(frozen=True)
class SplitManifest:
    version: str
    seed: int
    method: str
    splits: dict[str, tuple[str, ...]]  # split -> sorted CUAD titles

    def split_of(self) -> dict[str, str]:
        """title -> split."""
        return {title: name for name, titles in self.splits.items() for title in titles}

    def document_ids(self, split: str) -> list[str]:
        return [make_document_id(t, prefix=CUAD_ID_PREFIX) for t in self.splits[split]]

    @property
    def sha256(self) -> str:
        payload = json.dumps({k: list(v) for k, v in sorted(self.splits.items())}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


def make_split(all_titles: Iterable[str], official_test_titles: Iterable[str], seed: int = DEFAULT_SEED, dev_size: int = DEV_SIZE) -> SplitManifest:
    titles = sorted(set(all_titles))
    test = sorted(set(official_test_titles))
    unknown = set(test) - set(titles)
    if unknown:
        raise ValueError(f"{len(unknown)} official test titles are not in CUAD_v1.json, e.g. {sorted(unknown)[:2]}")
    pool = [t for t in titles if t not in set(test)]  # sorted, so the shuffle input is fixed
    if not 0 < dev_size < len(pool):
        raise ValueError(f"dev_size must be between 1 and {len(pool) - 1}")
    rng = random.Random(seed)
    shuffled = pool[:]
    rng.shuffle(shuffled)
    dev = sorted(shuffled[:dev_size])
    train = sorted(shuffled[dev_size:])
    return SplitManifest(
        version=SPLIT_VERSION,
        seed=seed,
        method="test = official CUAD test.json; dev = random.Random(seed).shuffle(sorted official train titles)[:dev_size]; train = rest",
        splits={"train": tuple(train), "dev": tuple(dev), "test": tuple(test)},
    )


def write_manifest(manifest: SplitManifest, path: Path, source: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": manifest.version,
        "seed": manifest.seed,
        "method": manifest.method,
        "source": source or {},
        "counts": {name: len(titles) for name, titles in manifest.splits.items()},
        "sha256": manifest.sha256,
        "splits": {name: list(manifest.splits[name]) for name in SPLITS},
    }
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> SplitManifest:
    if not path.exists():
        raise FileNotFoundError(f"Split manifest not found at {path}. Create it with `cra eval split`.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    manifest = SplitManifest(
        version=raw["version"], seed=raw["seed"], method=raw["method"],
        splits={name: tuple(raw["splits"][name]) for name in SPLITS},
    )
    if raw.get("sha256") and raw["sha256"] != manifest.sha256:
        raise ValueError(f"{path} was edited by hand: its sha256 does not match its contents")
    seen: dict[str, str] = {}
    for name, titles in manifest.splits.items():
        for title in titles:
            if title in seen:
                raise ValueError(f"{title!r} is in both {seen[title]} and {name}")
            seen[title] = name
    return manifest


def official_test_titles(test_json: Path) -> list[str]:
    """Titles in CUAD's official test.json (from data.zip in the CUAD GitHub repository)."""
    if not test_json.exists():
        raise FileNotFoundError(
            f"{test_json} not found. Download data.zip from https://github.com/The-Atticus-Project/cuad "
            "into data/raw/cuad_official_split/ and extract it (see its provenance.json)."
        )
    return [entry["title"] for entry in json.loads(test_json.read_text(encoding="utf-8"))["data"]]
