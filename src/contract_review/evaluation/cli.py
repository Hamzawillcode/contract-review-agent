"""`cra eval ...`: build the evaluation data, run experiments, inspect and compare results.

    cra eval split                       write config/eval/cuad_split_v1.json (or check it is reproducible)
    cra eval dataset                     build data/eval/cuad_retrieval_v1/ (queries, ground truth, card)
    cra eval run CONFIG.toml ...         run experiments -> experiments/retrieval/runs/<run>/
    cra eval summary RUN                 print a run's metrics table
    cra eval table RUN_GLOB ...          one line per run, for scanning a sweep
    cra eval compare RUN_A RUN_B         paired difference with a 95% contract-bootstrap interval
    cra eval ann                         HNSW vs exact vector search (approximation error, no labels)
    cra eval show RUN QUERY_ID           one query: relevant chunks vs what each system returned
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from contract_review.config import Settings

SPLIT_MANIFEST = Path("config/eval/cuad_split_v1.json")
OFFICIAL_TEST_JSON = Path("data/raw/cuad_official_split/extracted/test.json")
DATASET_DIR = Path("data/eval/cuad_retrieval_v1")
RUNS_ROOT = Path("experiments/retrieval/runs")
CARD_COPY = Path("experiments/retrieval/dataset_card.json")

SHOWN = {
    "contract": ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@5", "ndcg@10"),
    "corpus": ("precision@1", "precision@10", "recall@30", "mrr@10", "ndcg@10"),
}


def _sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def cmd_split(args, settings: Settings) -> int:
    from contract_review.evaluation.splits import DEFAULT_SEED, DEV_SIZE, load_manifest, make_split, official_test_titles, write_manifest
    from contract_review.ingestion.cuad import load_cuad_json

    out = settings.root / SPLIT_MANIFEST
    titles = [entry["title"] for entry in load_cuad_json(settings.paths.cuad_json)]
    test_json = settings.root / OFFICIAL_TEST_JSON
    manifest = make_split(titles, official_test_titles(test_json), seed=args.seed or DEFAULT_SEED, dev_size=args.dev_size or DEV_SIZE)
    if out.exists() and not args.overwrite:
        existing = load_manifest(out)
        same = existing.splits == manifest.splits
        print(f"{out.relative_to(settings.root)} exists; regenerated split is {'IDENTICAL' if same else 'DIFFERENT'} (sha256 {existing.sha256[:12]})")
        return 0 if same else 1
    source = {"cuad_json_sha256": _sha256_file(settings.paths.cuad_json), "official_test_json": str(OFFICIAL_TEST_JSON), "official_test_json_sha256": _sha256_file(test_json)}
    write_manifest(manifest, out, source)
    print(f"wrote {out.relative_to(settings.root)}: " + ", ".join(f"{k} {len(v)}" for k, v in manifest.splits.items()) + f" (seed {manifest.seed}, sha256 {manifest.sha256[:12]})")
    return 0


def cmd_dataset(args, settings: Settings) -> int:
    from contract_review.evaluation.dataset import build_dataset, write_dataset
    from contract_review.evaluation.splits import load_manifest
    from contract_review.ingestion.cuad import load_cuad_json
    from contract_review.storage.database import ChunkStore

    manifest = load_manifest(settings.root / SPLIT_MANIFEST)
    entries = load_cuad_json(settings.paths.cuad_json)
    store = ChunkStore.open(settings.database)
    try:
        store.require_schema()
        rows = store.chunk_offsets(with_text=True)
        hashes = store.document_hashes()
        extra = {
            "corpus_fingerprint": store.corpus_fingerprint(),
            "chunker_fingerprints": sorted({h["chunker_fingerprint"] for h in hashes.values()}),
            "cuad_json_sha256": _sha256_file(settings.paths.cuad_json),
            "chunks_in_database": len(rows),
        }
    finally:
        store.close()
    dataset = build_dataset(entries, manifest, rows, extra)
    out = settings.root / (args.out or DATASET_DIR)
    write_dataset(dataset, out)
    card_copy = settings.root / CARD_COPY
    card_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / "dataset_card.json", card_copy)
    print(f"wrote {out.relative_to(settings.root)}: {dataset.card['queries']} queries; offsets checked for {dataset.card['chunks_offset_checked']} chunks")
    for split, stats in dataset.card["per_split"].items():
        print(f"  {split:<5} contracts {stats['contracts']:>3} | contract queries {stats['present_pairs (contract queries)']:>5} "
              f"(absent pairs {stats['absent_pairs (not queries)']}) | spans {stats['answer_spans']:>5}, split {stats['spans_split_across_chunks']}, "
              f"unmatched {stats['spans_matching_no_chunk']} | queries without a relevant chunk {stats['contract_queries_without_relevant_chunk']}")
    print(f"card copied to {CARD_COPY}")
    return 0


def _fmt(entry) -> str:
    return "n/a" if entry is None else f"{entry['mean']:.3f} [{entry['low']:.3f}-{entry['high']:.3f}]"


def print_summary(summary: dict, setting: str) -> None:
    names = SHOWN[setting]
    print(f"{'system':<8} {'queries':>7} " + " ".join(f"{n:>21}" for n in names) + f" {'median ms':>10} {'p95 ms':>8}")
    for system in ("random", "bm25", "dense", "hybrid", "rerank"):
        entry = summary.get(system)
        if entry is None:
            continue
        latency = entry["latency_ms"]
        print(f"{system:<8} {entry['queries']:>7} " + " ".join(f"{_fmt(entry[n]):>21}" for n in names)
              + f" {latency['median']:>10.1f} {latency['p95']:>8.1f}")


def cmd_run(args, settings: Settings) -> int:
    from contract_review.evaluation.experiment import load_experiments, run_experiment

    configs = [config for path in args.configs for config in load_experiments(Path(path).resolve())]
    for config in configs:
        if args.limit:
            import dataclasses

            config = dataclasses.replace(config, limit=args.limit)
        run_dir = run_experiment(config, settings, settings.root / DATASET_DIR, settings.root / RUNS_ROOT, overwrite=args.overwrite)
        summary = json.loads((run_dir / "summary.json").read_text())
        meta = json.loads((run_dir / "run.json").read_text())
        print(f"== {config.run_name}: {meta['eval']['queries']} queries, {meta['timing']['wall_seconds']} s -> {run_dir.relative_to(settings.root)}")
        print_summary(summary["systems"], config.setting)
    return 0


def cmd_summary(args, settings: Settings) -> int:
    run_dir = Path(args.run)
    summary = json.loads((run_dir / "summary.json").read_text())
    print_summary(summary["systems"], summary["setting"])
    return 0


def cmd_table(args, settings: Settings) -> int:
    """One line per run: the chosen system's means (no intervals), for scanning sweeps."""
    runs = sorted({Path(r) for pattern in args.runs for r in (settings.root.glob(pattern) if "*" in pattern else [pattern])})
    printed_header = False
    for run_dir in runs:
        summary_path = Path(run_dir) / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text())
        entry = summary["systems"].get(args.system)
        if entry is None:
            continue
        names = args.metrics or SHOWN[summary["setting"]]
        if not printed_header:
            print(f"{'run':<64} " + " ".join(f"{n:>9}" for n in names) + f" {'median ms':>9}")
            printed_header = True
        print(f"{Path(run_dir).name[:64]:<64} " + " ".join(f"{entry[n]['mean']:>9.4f}" for n in names) + f" {entry['latency_ms']['median']:>9.1f}")
    return 0


def cmd_ann(args, settings: Settings) -> int:
    """HNSW vs exact search on the full corpus and filtered to the dev split, for every distinct query text (no labels)."""
    from datetime import datetime, timezone

    from contract_review.evaluation.ann import ann_check
    from contract_review.evaluation.dataset import FORMULATIONS, load_queries
    from contract_review.evaluation.experiment import environment_record
    from contract_review.evaluation.splits import load_manifest
    from contract_review.retrieval.service import RetrievalService

    out = settings.root / RUNS_ROOT / "E97-ann-check__all-corpus" / "ann.json"
    if out.exists() and not args.overwrite:
        print(f"{out.relative_to(settings.root)} exists; pass --overwrite to replace it")
        return 2
    corpus_queries = load_queries(settings.root / DATASET_DIR, split="dev", setting="corpus")
    texts = sorted({q.text(f) for q in corpus_queries for f in FORMULATIONS})
    manifest = load_manifest(settings.root / SPLIT_MANIFEST)
    dev_ids = manifest.document_ids("dev")
    service = RetrievalService(settings)
    try:
        report = ann_check(service, texts, scopes={"one contract": dev_ids[:1], "dev split (102 contracts)": dev_ids, "whole corpus": None},
                           filtered={"dev split (102 contracts)": dev_ids})
        report["environment"] = environment_record(settings.root, service)
    finally:
        service.close()
    report["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["dense_settings"] = {"hnsw_m": settings.dense.hnsw_m, "hnsw_ef_construction": settings.dense.hnsw_ef_construction,
                                "iterative_scan": settings.dense.iterative_scan, "configured_ef_search": settings.dense.hnsw_ef_search}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(f"{report['queries']} query texts, {report['corpus_vectors']} vectors; exact median {report['exact']['median_ms']:.1f} ms")
    for ef, entry in report["hnsw"].items():
        recalls = ", ".join(f"{k} {v['mean']:.4f} (min {v['min']:.2f}, {v['queries_with_loss']} queries lose >=1)" for k, v in entry.items() if k.startswith("ann"))
        print(f"  ef_search {ef:>4}: median {entry['median_ms']:.1f} ms; {recalls}")
    for scope, entry in report["filtered"].items():
        for ef, e in entry["hnsw"].items():
            print(f"  filtered to {scope}, ef_search {ef:>4}: median {e['median_ms']:.1f} ms (exact {entry['exact']['median_ms']:.1f} ms); "
                  f"ann_recall@10 {e['ann_recall@10']['mean']:.4f}, ann_recall@50 {e['ann_recall@50']['mean']:.4f}")
    for scope, plan in report["plans"].items():
        print(f"  plan for {scope}: {plan['plan']}")
    print(f"-> {out.relative_to(settings.root)}")
    return 0


def _run_and_system(spec: str, default_system: str) -> tuple[Path, str]:
    path, _, system = spec.partition(":")
    return Path(path), system or default_system


def cmd_compare(args, settings: Settings) -> int:
    from contract_review.evaluation.experiment import load_run
    from contract_review.evaluation.scoring import paired_difference

    (dir_a, sys_a), (dir_b, sys_b) = _run_and_system(args.a, args.system), _run_and_system(args.b, args.system)
    run_a, run_b = load_run(dir_a), load_run(dir_b)
    rows_a = [r for r in run_a["rows"] if r["system"] == sys_a]
    rows_b = [r for r in run_b["rows"] if r["system"] == sys_b]
    setting = run_a["summary"]["setting"]
    metrics = args.metrics or SHOWN[setting]
    print(f"B - A   A = {dir_a.name}:{sys_a}   B = {dir_b.name}:{sys_b}")
    for metric in metrics:
        d = paired_difference(rows_a, rows_b, metric)
        flag = "significant" if d["significant"] else "not significant"
        print(f"  {metric:<14} A {d['a']:.4f}  B {d['b']:.4f}  diff {d['diff']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]  "
              f"{flag}; B better on {d['better']}, worse on {d['worse']}, same on {d['same']} of {d['queries']}")
    return 0


def cmd_show(args, settings: Settings) -> int:
    from contract_review.evaluation.dataset import load_ground_truth
    from contract_review.evaluation.experiment import load_run
    from contract_review.storage.database import ChunkStore

    run = load_run(Path(args.run))
    result = next((r for r in run["results"] if r.query_id == args.query_id), None)
    if result is None:
        print(f"{args.query_id} is not in this run")
        return 2
    truth = load_ground_truth(settings.root / DATASET_DIR)[args.query_id]
    relevant = set(truth.relevant_chunk_ids)
    store = ChunkStore.open(settings.database)
    try:
        wanted = set(relevant) | {cid for hits in result.lists.values() for cid, _ in hits[: args.n]}
        chunks = store.get_chunks(sorted(wanted))
    finally:
        store.close()
    print(f"{args.query_id}  ({truth.category}; {len(relevant)} relevant chunk(s) out of {truth.n_candidates}; {truth.n_spans} expert span(s))")
    for chunk_id in truth.relevant_chunk_ids:
        row = chunks[chunk_id]
        print(f"  RELEVANT {chunk_id}  [{row['heading_path'] or '(no heading)'}]  \"{' '.join(row['text'].split())[:160]}\"")
    ranks = {s: {cid: i for i, (cid, _) in enumerate(hits, start=1)} for s, hits in result.lists.items()}
    for system in [s for s in ("bm25", "dense", "hybrid", "rerank") if s in result.lists]:
        print(f"--- {system} (top {args.n})")
        for rank, (chunk_id, score) in enumerate(result.lists[system][: args.n], start=1):
            mark = "REL" if chunk_id in relevant else "   "
            others = " ".join(f"{s}#{ranks[s].get(chunk_id, '-')}" for s in ranks if s != system)
            row = chunks[chunk_id]
            text = " ".join(row["text"].split())
            print(f"  {rank:>2}. {mark} {score:9.4f}  {chunk_id.split('#')[-1]}  ({others})  [{(row['heading_path'] or '')[:60]}] \"{text[: args.chars]}\"")
    return 0


def register(sub) -> None:
    parser = sub.add_parser("eval", help="Phase 1.2: evaluation dataset, experiments and results")
    esub = parser.add_subparsers(dest="eval_command", required=True)

    p = esub.add_parser("split", help="contract-level train/dev/test split (official CUAD test + seeded dev)")
    p.add_argument("--seed", type=int)
    p.add_argument("--dev-size", type=int)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_split)

    p = esub.add_parser("dataset", help="build queries + ground truth from CUAD and the stored chunks")
    p.add_argument("--out", type=Path, help=f"output directory (default {DATASET_DIR})")
    p.set_defaults(func=cmd_dataset)

    p = esub.add_parser("run", help="run experiment config file(s)")
    p.add_argument("configs", nargs="+")
    p.add_argument("--limit", type=int, help="only the first N queries (smoke test)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing run directory")
    p.set_defaults(func=cmd_run)

    p = esub.add_parser("summary", help="print a finished run's metric table")
    p.add_argument("run")
    p.set_defaults(func=cmd_summary)

    p = esub.add_parser("table", help="one line per run (glob patterns allowed) for one system")
    p.add_argument("runs", nargs="+")
    p.add_argument("--system", default="rerank")
    p.add_argument("--metrics", nargs="+")
    p.set_defaults(func=cmd_table)

    p = esub.add_parser("ann", help="HNSW vs exact vector search: whole corpus and filtered to the dev split (no labels needed)")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_ann)

    p = esub.add_parser("compare", help="paired comparison of two runs (RUN[:system])")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--system", default="rerank", help="system when a spec has no ':system' (default rerank)")
    p.add_argument("--metrics", nargs="+")
    p.set_defaults(func=cmd_compare)

    p = esub.add_parser("show", help="one query: relevant chunks and each system's ranking")
    p.add_argument("run")
    p.add_argument("query_id")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--chars", type=int, default=110)
    p.set_defaults(func=cmd_show)
