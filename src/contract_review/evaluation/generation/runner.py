"""Run the generator over a dataset split with one evidence setting and record everything.

    run_dir = run_experiment(config_path, evidence="oracle", ...)

Isolation: this module reads inputs.jsonl and evidence.jsonl only. It never imports or opens the
references (a test checks the import), so reference answers, spans and relevance labels cannot
reach a prompt. The generator receives a GeneratorInput: the question and the chunk texts.

Output (experiments/generation/runs/<config id>-<evidence>/):
  outputs.jsonl  one line per example: example id, evidence setting, the chunk ids shown, and the
                 full GenerationResult (every attempt, raw reply, parse errors, verification,
                 tokens, latencies). Written as each example finishes, so an interrupted run resumes.
  run.json       configuration, settings fingerprint, prompt hashes, model, dataset hashes,
                 environment, counts, cache hits, totals. Never the API key.
"""

from __future__ import annotations

import json
import platform
import sys
import threading
import time
import tomllib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contract_review.evaluation.generation.dataset import load_card, load_evidence, load_inputs
from contract_review.generation.generator import GroundedGenerator
from contract_review.generation.llm import LLMClient, QuotaExhaustedError
from contract_review.generation.prompts import CRITIQUE, REVISE, get_prompt
from contract_review.generation.schemas import SCHEMA_VERSION, EvidenceChunk, GeneratorInput
from contract_review.generation.settings import GenerationSettings, load_generation_settings

# "full" = long-context baseline: every chunk of the contract, in document order (RAG vs long context).
EVIDENCE_SETTINGS = ("oracle", "retrieved", "full")
DATASET_DIR = Path("data/eval/cuad_generation_v1")
RUNS_DIR = Path("experiments/generation/runs")
OUTPUTS_FILE = "outputs.jsonl"
RUN_FILE = "run.json"


@dataclass
class ExperimentConfig:
    id: str
    title: str
    split: str
    evidence: list[str]
    retrieved_k: int = 5
    hypothesis: str = ""
    change: str = ""
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    limit: int | None = None  # first N examples only (smoke tests)
    path: str | None = None


def load_experiment(path: Path) -> ExperimentConfig:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    evidence = raw.get("evidence", ["oracle", "retrieved"])
    if isinstance(evidence, str):
        evidence = [evidence]
    for item in evidence:
        if item not in EVIDENCE_SETTINGS:
            raise ValueError(f"{path}: evidence {item!r} must be one of {EVIDENCE_SETTINGS}")
    if raw.get("split") == "test" and not raw.get("final", False):
        raise ValueError(f"{path}: a test-split run must set final = true (test runs are for final reporting only)")
    return ExperimentConfig(
        id=raw["id"],
        title=raw.get("title", ""),
        split=raw["split"],
        evidence=evidence,
        retrieved_k=int(raw.get("retrieved_k", 5)),
        hypothesis=raw.get("hypothesis", ""),
        change=raw.get("change", ""),
        overrides=raw.get("overrides", {}),
        limit=raw.get("limit"),
        path=str(path),
    )


def evidence_ids(setting: str, oracle: tuple[str, ...], retrieved: tuple[str, ...], retrieved_k: int, document: list[str] | None = None) -> list[str]:
    if setting == "oracle":
        return list(oracle)
    if setting == "full":
        if document is None:
            raise ValueError("the full-contract setting needs the document's chunk ids")
        return list(document)
    return list(retrieved[:retrieved_k])


def _environment() -> dict[str, Any]:
    from importlib.metadata import version

    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for package in ("google-genai", "pydantic", "sentence-transformers"):
        try:
            out[package] = version(package)
        except Exception:  # noqa: BLE001 - informational only
            out[package] = None
    return out


def _served_versions(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        for attempt in record["result"].get("attempts", []):
            key = attempt.get("model_version") or "not recorded"
            counts[key] = counts.get(key, 0) + 1
    return counts


def run_generation(
    config: ExperimentConfig,
    evidence_setting: str,
    client: LLMClient,
    chunk_lookup,  # callable: list[chunk_id] -> dict[chunk_id, row]
    root: Path,
    settings: GenerationSettings | None = None,
    dataset_dir: Path | None = None,
    runs_dir: Path | None = None,
    overwrite: bool = False,
    progress: bool = True,
    retry_errors: bool = False,
    document_chunk_ids=None,  # callable: document_id -> chunk ids in document order (needed for "full")
) -> Path:
    settings = settings or load_generation_settings(root=root, overrides=config.overrides)
    dataset_dir = dataset_dir or root / DATASET_DIR
    run_dir = (runs_dir or root / RUNS_DIR) / f"{config.id}-{evidence_setting}"
    run_dir.mkdir(parents=True, exist_ok=True)
    outputs_path = run_dir / OUTPUTS_FILE
    if overwrite and outputs_path.exists():
        outputs_path.unlink()

    items = load_inputs(dataset_dir, config.split)
    if config.limit:
        items = items[: config.limit]
    evidence = load_evidence(dataset_dir)
    done: set[str] = set()
    if outputs_path.exists():
        with outputs_path.open(encoding="utf-8") as handle:
            lines = [line for line in handle if line.strip()]
        if retry_errors:  # drop examples that ended in an API error (e.g. a 503 that outlasted the retries)
            kept = [line for line in lines if not json.loads(line)["result"].get("error")]
            if len(kept) != len(lines):
                outputs_path.write_text("".join(kept), encoding="utf-8")
                print(f"  retrying {len(lines) - len(kept)} example(s) that ended in an API error", flush=True)
            lines = kept
        done = {json.loads(line)["example_id"] for line in lines}
    todo = [i for i in items if i.example_id not in done]

    documents: dict[str, list[str]] = {}
    if evidence_setting == "full":
        if document_chunk_ids is None:
            raise ValueError("evidence 'full' needs document_chunk_ids")
        documents = {doc: document_chunk_ids(doc) for doc in sorted({i.document_id for i in todo})}
    shown = {i.example_id: evidence_ids(evidence_setting, evidence[i.example_id].oracle, evidence[i.example_id].retrieved, config.retrieved_k, documents.get(i.document_id)) for i in todo}
    rows = chunk_lookup(sorted({c for ids in shown.values() for c in ids}))
    missing = sorted({c for ids in shown.values() for c in ids} - rows.keys())
    if missing:
        raise RuntimeError(f"{len(missing)} evidence chunks are not in the database, e.g. {missing[:3]}")

    generator = GroundedGenerator(client, settings)
    lock = threading.Lock()
    started = time.perf_counter()
    stop_reason = None
    completed = 0

    def work(item):
        chunks = tuple(EvidenceChunk.from_row(rows[c]) for c in shown[item.example_id])
        return generator.generate(GeneratorInput(question=item.question, evidence=chunks, request_id=item.example_id))

    with outputs_path.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=settings.llm.max_concurrency) as pool:
        pending = {}
        queue = list(todo)
        while queue or pending:
            while queue and len(pending) < settings.llm.max_concurrency * 2 and stop_reason is None:
                item = queue.pop(0)
                pending[pool.submit(work, item)] = item
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                item = pending.pop(future)
                try:
                    result = future.result()
                except QuotaExhaustedError as error:
                    stop_reason = f"quota exhausted: {error}"
                    queue.clear()
                    continue
                record = {
                    "example_id": item.example_id,
                    "evidence_setting": evidence_setting,
                    "evidence_chunk_ids": shown[item.example_id],
                    "result": result.model_dump(mode="json"),
                }
                with lock:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    completed += 1
                if progress and completed % 10 == 0:
                    print(f"  {config.id}-{evidence_setting}: {len(done) + completed}/{len(items)}", flush=True)

    # Totals over every example recorded so far (including earlier, resumed sessions).
    with outputs_path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    prompt = get_prompt(settings.generator.prompt_version)
    run = {
        "run_id": run_dir.name,
        "config": {k: v for k, v in config.__dict__.items()},
        "evidence_setting": evidence_setting,
        "split": config.split,
        "status": "complete" if len(records) == len(items) and stop_reason is None else f"incomplete ({stop_reason or 'interrupted'})",
        "examples": len(items),
        "recorded": len(records),
        "errors": sum(1 for r in records if r["result"].get("error")),
        "settings": settings.as_dict(),
        "settings_fingerprint": settings.fingerprint(),
        "model": settings.llm.model,
        # The model name requested is not always the model that served the call: the API reports
        # the serving model in each response (model_version), counted here over every attempt.
        "served_model_versions": _served_versions(records),
        "prompts": {
            "generate": {"version": prompt.version, "sha256": prompt.sha256},
            "revise": {"version": REVISE.version, "sha256": REVISE.sha256},
            "critique": {"version": CRITIQUE.version, "sha256": CRITIQUE.sha256},
        },
        "schema_version": SCHEMA_VERSION,
        "dataset": {"dir": str(dataset_dir.relative_to(root)) if dataset_dir.is_relative_to(root) else str(dataset_dir), "card_files_sha256": load_card(dataset_dir).get("files_sha256")},
        "cache": {"hits": getattr(client, "hits", None), "misses": getattr(client, "misses", None)},
        "session_seconds": round(time.perf_counter() - started, 2),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": _environment(),
    }
    (run_dir / RUN_FILE).write_text(json.dumps(run, indent=1, ensure_ascii=False) + "\n")
    if stop_reason:
        print(f"  stopped: {stop_reason}", flush=True)
    return run_dir


def load_outputs(run_dir: Path) -> list[dict[str, Any]]:
    with (run_dir / OUTPUTS_FILE).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_run(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / RUN_FILE).read_text())
