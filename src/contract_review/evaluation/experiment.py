"""Experiment configs, run directories and reproducibility metadata.

An experiment is a small TOML file in experiments/retrieval/configs/:

    [experiment]
    id = "E00"
    name = "baseline"
    question = "How well does the unchanged Phase 1.1 retriever find CUAD clauses?"

    [eval]
    split = "dev"                 # train | dev | test
    setting = "contract"          # contract | corpus
    formulation = "cuad_question" # see dataset.FORMULATIONS
    systems = ["bm25", "dense", "hybrid", "rerank"]
    warmup = 10

    [overrides.bm25]              # optional: any field of a config/retrieval.toml section
    k1 = 0.9

Overrides change ONE copy of the settings in memory; config/retrieval.toml is never
edited by an experiment. A run writes experiments/retrieval/runs/<id>-<name>__<split>-<setting>/:

    run.json                 config, resolved settings, environment, fingerprints, timings
    retrieval.jsonl.gz       per query: every system's ranked (chunk_id, score) list + stage ms
    metrics_per_query.csv    per (query, system): every metric, rank of first relevant, latency
    summary.json             per system: means with 95% bootstrap intervals, latency
    per_category.csv         per (system, category) means

An existing run directory is never overwritten unless --overwrite is given.
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import gzip
import hashlib
import importlib.metadata
import itertools
import json
import logging
import os
import platform
import subprocess
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contract_review.config import Settings
from contract_review.evaluation import scoring
from contract_review.evaluation.dataset import FORMULATIONS, SETTINGS, load_card, load_ground_truth, load_queries
from contract_review.evaluation.runner import SYSTEMS, QueryResult, run_queries

log = logging.getLogger(__name__)

OVERRIDABLE = ("bm25", "embedding", "dense", "hybrid", "rerank")
PACKAGES = ("bm25s", "PyStemmer", "sentence-transformers", "transformers", "torch", "numpy", "psycopg", "pgvector", "scipy")


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    path: Path
    id: str
    name: str
    question: str
    split: str
    setting: str
    formulation: str
    systems: tuple[str, ...]
    warmup: int
    limit: int
    overrides: dict[str, dict[str, Any]]
    raw: dict[str, Any]

    @property
    def run_name(self) -> str:
        return f"{self.id}-{self.name}__{self.split}-{self.setting}"


def load_experiments(path: Path) -> list[ExperimentConfig]:
    """One config, or several when the file has a [sweep] table:

        [sweep]
        "bm25.k1" = [0.9, 1.2]
        "bm25.b"  = [0.5, 0.75]

    gives four runs (every combination). Each is an ordinary run with its own directory,
    named <id>-<name>_k1-0.9_b-0.5, and only the swept fields differ between them.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    sweep = raw.pop("sweep", None)
    if not sweep:
        return [load_experiment(path, raw)]
    keys = list(sweep)
    configs = []
    for values in itertools.product(*(sweep[key] for key in keys)):
        variant = copy.deepcopy(raw)
        suffix = []
        for key, value in zip(keys, values):
            section, _, field_name = key.partition(".")
            variant.setdefault("overrides", {}).setdefault(section, {})[field_name] = value
            suffix.append(f"{field_name}-{value if value != '' else 'none'}")
        variant["experiment"]["name"] = f"{raw['experiment']['name']}_" + "_".join(suffix)
        variant["experiment"]["sweep"] = dict(zip(keys, values))
        configs.append(load_experiment(path, variant))
    return configs


def load_experiment(path: Path, raw: dict[str, Any] | None = None) -> ExperimentConfig:
    raw = raw if raw is not None else tomllib.loads(path.read_text(encoding="utf-8"))
    experiment, evaluation = raw.get("experiment", {}), raw.get("eval", {})
    overrides = raw.get("overrides", {})
    config = ExperimentConfig(
        path=path,
        id=experiment["id"],
        name=experiment["name"],
        question=experiment.get("question", ""),
        split=evaluation.get("split", "dev"),
        setting=evaluation.get("setting", "contract"),
        formulation=evaluation.get("formulation", "cuad_question"),
        systems=tuple(evaluation.get("systems", SYSTEMS)),
        warmup=int(evaluation.get("warmup", 10)),
        limit=int(evaluation.get("limit", 0)),
        overrides=overrides,
        raw=raw,
    )
    if config.split not in ("train", "dev", "test"):
        raise ValueError(f"{path}: eval.split must be train, dev or test")
    if config.setting not in SETTINGS:
        raise ValueError(f"{path}: eval.setting must be one of {SETTINGS}")
    if config.formulation not in FORMULATIONS:
        raise ValueError(f"{path}: eval.formulation must be one of {sorted(FORMULATIONS)}")
    unknown = set(overrides) - set(OVERRIDABLE)
    if unknown:
        raise ValueError(f"{path}: cannot override {sorted(unknown)} (chunking changes need re-ingestion into another database)")
    return config


def apply_overrides(settings: Settings, overrides: dict[str, dict[str, Any]]) -> Settings:
    """A copy of `settings` with the given section fields replaced (the dataclasses re-validate)."""
    changed = {}
    for section, values in overrides.items():
        current = getattr(settings, section)
        bad = set(values) - {f.name for f in dataclasses.fields(current)}
        if bad:
            raise ValueError(f"unknown {section} setting(s): {sorted(bad)}")
        changed[section] = dataclasses.replace(current, **values)
    return dataclasses.replace(settings, **changed)


def settings_record(settings: Settings) -> dict[str, Any]:
    record = dataclasses.asdict(settings)
    record["root"] = str(settings.root)
    record["paths"] = {k: str(Path(v).relative_to(settings.root)) for k, v in record["paths"].items()}
    return record


# ---------------------------------------------------------------------- environment / fingerprints
def _command(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def code_fingerprint(root: Path) -> str:
    """sha256 over the source, config and lock files: identifies the code version without a git commit."""
    digest = hashlib.sha256()
    files = sorted([*(root / "src").rglob("*.py"), *(root / "src").rglob("*.sql"), *(root / "config").rglob("*"), root / "pyproject.toml", root / "uv.lock"])
    for path in files:
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def environment_record(root: Path, service) -> dict[str, Any]:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    stats = service.store.stats()
    try:
        memory_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError):
        memory_gb = None
    head = _command(["git", "rev-parse", "HEAD"], root)
    status = _command(["git", "status", "--porcelain"], root)
    return {
        "git_commit": head,
        "git_note": None if head else "repository has no commits yet; use code_sha256 to identify the code",
        "git_changed_paths": len(status.splitlines()) if status else 0,
        "code_sha256": code_fingerprint(root),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _command(["sysctl", "-n", "machdep.cpu.brand_string"], root) or platform.processor(),
        "cpu_count": os.cpu_count(),
        "memory_gb": memory_gb,
        "embedding_device": service.describe_loaded()["embedding_device"],
        "reranker_device": service.describe_loaded()["reranker_device"],
        "packages": versions,
        "postgres": stats["postgres_version"],
        "pgvector": stats["pgvector_version"],
    }


def index_record(service) -> dict[str, Any]:
    store = service.store
    hashes = store.document_hashes()
    record = {
        "corpus_fingerprint": store.corpus_fingerprint(),
        "documents": len(hashes),
        "chunker_fingerprints": sorted({r["chunker_fingerprint"] for r in hashes.values()}),
        "embedding_config_in_db": store.get_setting("embedding_config"),
    }
    record["bm25_manifest"] = service.describe_loaded()["bm25_manifest"]
    return record


# ---------------------------------------------------------------------- running
def run_dir_for(config: ExperimentConfig, runs_root: Path) -> Path:
    return runs_root / config.run_name


def run_experiment(config: ExperimentConfig, base_settings: Settings, dataset_dir: Path, runs_root: Path, overwrite: bool = False, n_resamples: int = 2000) -> Path:
    from contract_review.retrieval.bm25 import Bm25Analyzer
    from contract_review.retrieval.service import RetrievalService

    run_dir = run_dir_for(config, runs_root)
    if run_dir.exists() and any(run_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{run_dir} already exists; results are never overwritten (pass --overwrite to replace them)")
    settings = apply_overrides(base_settings, config.overrides)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()

    queries = load_queries(dataset_dir, split=config.split, setting=config.setting)
    if config.limit:
        queries = queries[: config.limit]
    card = load_card(dataset_dir)

    service = RetrievalService(settings)
    try:
        if service.store.corpus_fingerprint() != card.get("corpus_fingerprint"):
            raise RuntimeError("The chunks in the database changed since the dataset was built; rebuild it with `cra eval dataset`.")
        needs_bm25 = any(s in config.systems for s in ("bm25", "hybrid", "rerank"))
        on_disk = _bm25_manifest(settings)
        live = {"analyzer": Bm25Analyzer(settings.bm25).config(), "bm25": {"method": settings.bm25.method, "k1": settings.bm25.k1, "b": settings.bm25.b}} if needs_bm25 else None
        bm25_source = None
        if needs_bm25:
            if on_disk and on_disk.get("analyzer") == live["analyzer"] and on_disk.get("bm25") == live["bm25"]:
                bm25_source = "disk"
            else:
                service.build_bm25_in_memory()  # other BM25 settings: never overwrite the production index
                bm25_source = "memory"
        log.info("%s: %d %s queries on %s, systems %s", config.run_name, len(queries), config.setting, config.split, ",".join(config.systems))

        def progress(done: int, total: int) -> None:
            if done % 250 == 0 or done == total:
                log.info("  %d/%d queries", done, total)

        results, timings = run_queries(service, queries, config.systems, config.formulation, config.warmup, progress)
        environment = environment_record(base_settings.root, service)
        indexes = index_record(service)
        indexes["bm25_source"] = bm25_source
    finally:
        service.close()

    truths = load_ground_truth(dataset_dir)  # only now, after retrieval has finished
    rows, skipped = scoring.score_results(results, truths, config.setting)
    rows += scoring.random_rows(truths.values(), config.setting, {r.query_id for r in results})
    summary = scoring.summarize(rows, config.setting, n_resamples=n_resamples)
    categories = scoring.per_category(rows, config.setting)

    run_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(run_dir / "retrieval.jsonl.gz", "wt", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.to_json()) + "\n")
    _write_csv(run_dir / "metrics_per_query.csv", rows)
    _write_csv(run_dir / "per_category.csv", categories)
    (run_dir / "summary.json").write_text(json.dumps({"setting": config.setting, "systems": summary}, indent=1) + "\n")
    metadata = {
        "experiment": config.raw.get("experiment", {}),
        "eval": {
            "split": config.split, "setting": config.setting, "formulation": config.formulation,
            "formulation_description": FORMULATIONS[config.formulation], "systems": list(config.systems),
            "warmup": config.warmup, "limit": config.limit, "queries": len(results), "skipped": skipped,
            "metrics": list(scoring.metric_names(config.setting)), "primary_metric": scoring.PRIMARY_METRIC,
            "bootstrap": {"resamples": n_resamples, "seed": 0, "cluster": "contract" if config.setting == "contract" else "query"},
        },
        "config_file": str(config.path.relative_to(base_settings.root)) if config.path.is_relative_to(base_settings.root) else str(config.path),
        "overrides": config.overrides,
        "settings": settings_record(settings),
        "dataset": {"dir": str(dataset_dir.relative_to(base_settings.root)), "version": card.get("version"), "files_sha256": card.get("files_sha256"),
                    "split_sha256": card.get("split_sha256"), "split_seed": card.get("split_seed"), "relevance_rule": card.get("relevance_rule")},
        "indexes": indexes,
        "environment": environment,
        "timing": {"started_utc": started_at, "wall_seconds": round(time.perf_counter() - started, 1),
                   "load_seconds": timings.load_seconds, "cold_first_query_ms": timings.cold_first_query_ms,
                   "warmup_queries": timings.warmup_queries, "measured_queries": timings.measured_queries,
                   "stage_latency": scoring.stage_latency(results)},
    }
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=1, default=str) + "\n")
    return run_dir


def _bm25_manifest(settings: Settings) -> dict | None:
    from contract_review.retrieval.bm25 import MANIFEST

    path = settings.paths.bm25_index_dir / MANIFEST
    return json.loads(path.read_text()) if path.exists() else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0].keys())
    for row in rows[1:]:
        fields.extend(k for k in row if k not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------- loading finished runs
def load_run(run_dir: Path) -> dict[str, Any]:
    if not (run_dir / "run.json").exists():
        raise FileNotFoundError(f"{run_dir} is not a finished run (no run.json)")
    with gzip.open(run_dir / "retrieval.jsonl.gz", "rt", encoding="utf-8") as handle:
        results = [QueryResult.from_json(json.loads(line)) for line in handle]
    with (run_dir / "metrics_per_query.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key in ("query_id", "cluster", "category", "system"):
                continue
            row[key] = None if value in ("", "None") else float(value)
    return {
        "dir": run_dir,
        "meta": json.loads((run_dir / "run.json").read_text()),
        "summary": json.loads((run_dir / "summary.json").read_text()),
        "results": results,
        "rows": rows,
    }
