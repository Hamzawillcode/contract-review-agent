"""`cra gen ...`: the generator (Phase 1.3) and its evaluation.

    cra gen key                        is a Gemini API key configured? (never prints it)
    cra gen models                     models this API key can call (generateContent)
    cra gen ask "QUESTION" --doc REF   retrieve, generate, verify one answer and show every step
    cra gen dataset                    build data/eval/cuad_generation_v1/ (inputs, evidence, references)
    cra gen verifier-check             validate the quote verifier on real and altered CUAD quotes (no API)
    cra gen run CONFIG.toml            run an experiment -> experiments/generation/runs/<id>-<evidence>/
    cra gen judge RUN_DIR              LLM-judge a run's answers -> RUN_DIR/judge.jsonl
    cra gen score RUN_DIR              metrics -> RUN_DIR/scores.json, per_example.jsonl
    cra gen compare RUN_A RUN_B        paired differences with contract-bootstrap intervals
    cra gen show RUN_DIR EXAMPLE_ID    one example: prompt, evidence, attempts, checks, judge, reference
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

from contract_review.config import Settings

DATASET_DIR = Path("data/eval/cuad_generation_v1")
RUNS_ROOT = Path("experiments/generation/runs")
SPLIT_MANIFEST = Path("config/eval/cuad_split_v1.json")
CARD_COPY = Path("experiments/generation/dataset_card.json")


def _chunk_lookup(settings: Settings):
    from contract_review.storage.database import ChunkStore

    store = ChunkStore.open(settings.database)
    store.require_schema()

    def lookup(chunk_ids):
        rows = {}
        ids = list(chunk_ids)
        for start in range(0, len(ids), 500):
            rows.update(store.get_chunks(ids[start : start + 500]))
        return rows

    lookup.document_chunk_ids = lambda document_id: [row["chunk_id"] for row in store.document_chunks(document_id)]
    return store, lookup


def _client(gen_settings, use_cache: bool = True):
    from contract_review.generation.llm import build_client

    return build_client(gen_settings.llm, gen_settings.root, use_cache=use_cache)


# --------------------------------------------------------------------------- key / models
def cmd_key(args, settings: Settings) -> int:
    from contract_review.generation.settings import api_key_status

    print(f"Gemini API key: {api_key_status()} (read from GEMINI_API_KEY or GOOGLE_API_KEY in .env; value never shown)")
    return 0


def cmd_models(args, settings: Settings) -> int:
    from contract_review.generation.llm import GeminiClient
    from contract_review.generation.settings import gemini_api_key

    client = GeminiClient(api_key=gemini_api_key())
    models = [m for m in client.list_models() if "generateContent" in m["actions"]]
    if args.filter:
        models = [m for m in models if args.filter in m["name"]]
    print(f"{'model':<45} {'input limit':>11} {'output limit':>12}  thinking")
    for m in sorted(models, key=lambda m: m["name"]):
        print(f"{m['name']:<45} {m['input_token_limit'] or '':>11} {m['output_token_limit'] or '':>12}  {m['thinking']}")
    return 0


# --------------------------------------------------------------------------- ask (visible pipeline)
def cmd_ask(args, settings: Settings) -> int:
    from contract_review.generation.context import prepare_context
    from contract_review.generation.generator import GroundedGenerator
    from contract_review.generation.schemas import EvidenceChunk, GeneratorInput
    from contract_review.generation.settings import load_generation_settings
    from contract_review.retrieval.service import RetrievalService

    gen_settings = load_generation_settings(overrides=_cli_overrides(args))
    service = RetrievalService(settings)
    try:
        document_id = service.store.resolve_document(args.doc)
        query = args.query or args.question
        result = service.search("rerank", query, top_k=args.k, document_ids=[document_id])
        print(f"retrieval: hybrid + cross-encoder, top {args.k} of {settings.rerank.candidates} candidates, {result.seconds * 1000:.0f} ms (query: {query!r})")
        evidence = tuple(EvidenceChunk.from_hit(h) for h in result.hits)
        prepared = prepare_context(evidence, gen_settings.context)
        for label, chunk_id in prepared.labels.items():
            hit = next(h for h in result.hits if h.chunk_id == chunk_id)
            print(f"  [{label}] {chunk_id}  rerank {hit.rerank_score:+.2f}  {hit.heading_path or ''}")
        generator = GroundedGenerator(_client(gen_settings, not args.no_cache), gen_settings)
        if args.show_prompt:
            system, user = generator.build_messages(args.question, prepared)
            print("\n--- system prompt ---\n" + system + "\n--- user prompt ---\n" + user + "\n---")
        out = generator.generate(GeneratorInput(question=args.question, evidence=evidence))
    finally:
        service.close()
    _print_result(out.model_dump(mode="json"))
    return 0


def _print_result(result: dict[str, Any]) -> None:
    for attempt in result["attempts"]:
        usage = attempt["usage"]
        print(f"\nattempt {attempt['index']} ({attempt['kind']}): {attempt['llm_seconds']:.2f} s, tokens in {usage['prompt_tokens']} / out {usage['output_tokens']} / thinking {usage['thoughts_tokens']}{' (cached)' if attempt['cached'] else ''}")
        if attempt.get("critique"):
            print("  critique: " + attempt["critique"].replace("\n", "\n            "))
        if attempt["output"] is None:
            print(f"  parse error ({attempt['parse_error_kind']}): {attempt['parse_error']}")
            continue
        for check in (attempt["verification"] or {}).get("checks", []):
            print(f"  claim {check['claim_index'] + 1} [{check['evidence_id']}] {check['status']:<20} \"{check['quote'][:90]}\"")
    final = result["final_output"]
    print(f"\nfinal (attempt {result['final_index']}):")
    if final is None:
        print(f"  no usable answer. error: {result.get('error')}")
        return
    print(f"  answerability: {final['answerability']}")
    print(f"  short answer:  {final['short_answer']}")
    print(f"  answer:        {final['answer']}")
    for n, claim in enumerate(final["claims"], 1):
        print(f"  claim {n} ({claim['kind']}): {claim['statement']}")
        for c in claim["citations"]:
            print(f"      {c['evidence_id']}: \"{c['quote']}\"")
    if final.get("uncertainty"):
        print(f"  uncertainty:   {final['uncertainty']}")
    for note in result.get("enforcement", []):
        print(f"  [verification policy] {note}")
    s = result["seconds"]
    print(f"\ntime: generation {s['generation']:.2f} s, verification {s['verification'] * 1000:.1f} ms, reflection {s['reflection']:.2f} s, total {s['total']:.2f} s; tokens total {result['usage']['total_tokens']} in {result['usage']['calls']} call(s)")


def _cli_overrides(args) -> dict[str, dict[str, Any]]:
    overrides: dict[str, dict[str, Any]] = {}
    for item in getattr(args, "set", None) or []:
        key, _, value = item.partition("=")
        section, _, name = key.partition(".")
        try:
            parsed: Any = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        overrides.setdefault(section, {})[name] = parsed
    return overrides


# --------------------------------------------------------------------------- dataset
def cmd_dataset(args, settings: Settings) -> int:
    from contract_review.evaluation.cuad_labels import parse_entries
    from contract_review.evaluation.generation.dataset import (
        CARD_FILE,
        build_generation_dataset,
        load_csv_answers,
        write_generation_dataset,
    )
    from contract_review.evaluation.splits import load_manifest
    from contract_review.ingestion.cuad import load_cuad_json
    from contract_review.retrieval.service import RetrievalService

    manifest = load_manifest(settings.root / SPLIT_MANIFEST)
    entries = load_cuad_json(settings.paths.cuad_json)
    annotations = parse_entries(entries)
    description = {a.category: a.description for a in annotations}
    csv_path = settings.paths.cuad_json.parent / "master_clauses.csv"
    csv_answers = load_csv_answers(csv_path, sorted({a.title for a in annotations}))
    service = RetrievalService(settings)
    timings = []

    def retrieve(document_id: str, category: str) -> list[dict[str, Any]]:
        started = time.perf_counter()
        result = service.search("rerank", f"{category}. {description[category]}", top_k=10, document_ids=[document_id])
        timings.append(time.perf_counter() - started)
        return [
            {"chunk_id": h.chunk_id, "rerank_rank": h.rerank_rank, "rerank_score": h.rerank_score, "rrf_rank": h.rrf_rank,
             "rrf_score": h.rrf_score, "bm25_rank": h.bm25_rank, "dense_rank": h.dense_rank}
            for h in result.hits
        ]

    try:
        rows = service.store.chunk_offsets(with_text=True)
        dataset = build_generation_dataset(entries, manifest, csv_answers, rows, retrieve)
        dataset["card"]["retriever"] = {
            "system": "D: hybrid (BM25 + dense, RRF) + cross-encoder rerank (Phase 1.2 optimized configuration)",
            "query": "<category>. <description> (Phase 1.2 formulation category_description)",
            "candidates": settings.rerank.candidates,
            "top_k_stored": 10,
            "corpus_fingerprint": service.store.corpus_fingerprint(),
            **service.describe_loaded(),
        }
        dataset["card"]["csv_source"] = str(csv_path.relative_to(settings.root))
    finally:
        service.close()
    out = settings.root / DATASET_DIR
    write_generation_dataset(dataset, out)
    (settings.root / CARD_COPY).parent.mkdir(parents=True, exist_ok=True)
    card = json.loads((out / CARD_FILE).read_text())
    card.pop("titles_used", None)
    (settings.root / CARD_COPY).write_text(json.dumps(card, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {DATASET_DIR}: {json.dumps(dataset['card']['counts'])}")
    print(f"retrieval: {len(timings)} searches, median {sorted(timings)[len(timings) // 2] * 1000:.0f} ms")
    for reason, n in dataset["card"]["exclusions"].items():
        print(f"  excluded {n:>5}  {reason}")
    return 0


# --------------------------------------------------------------------------- verifier check
_EDITS = (
    ("negation", lambda q: q.replace(" shall ", " shall not ", 1) if " shall " in q else None),
    ("modal", lambda q: q.replace(" may ", " shall ", 1) if " may " in q else None),
    ("number", lambda q: re.sub(r"\d", lambda m: str((int(m.group()) + 1) % 10), q, count=1) if re.search(r"\d", q) else None),
    ("word_deleted", lambda q: (lambda w: " ".join(w[: len(w) // 2] + w[len(w) // 2 + 1 :]) if len(w) >= 6 else None)(q.split())),
    ("word_swapped", lambda q: (lambda w: " ".join(w[:2] + [w[3], w[2]] + w[4:]) if len(w) >= 6 and w[2] != w[3] else None)(q.split())),
)


def cmd_verifier_check(args, settings: Settings) -> int:
    """Run the verifier on quotes whose correct status is known in advance."""
    from collections import Counter

    from contract_review.evaluation.generation.dataset import load_evidence, load_inputs, load_references
    from contract_review.generation.schemas import Citation, EvidenceChunk
    from contract_review.generation.verification import check_citation

    root = settings.root
    references = load_references(root / DATASET_DIR)
    evidence = load_evidence(root / DATASET_DIR)
    inputs = [i for i in load_inputs(root / DATASET_DIR, args.split)]
    store, lookup = _chunk_lookup(settings)
    rng = random.Random(0)
    results: dict[str, Counter] = {}
    cases = 0
    try:
        for item in inputs:
            ref = references[item.example_id]
            if not ref.answerable:
                continue
            rows = lookup(evidence[item.example_id].oracle)
            chunks = {f"E{n}": EvidenceChunk.from_row(rows[c]) for n, c in enumerate(evidence[item.example_id].oracle, 1)}
            for span in ref.spans:
                home = next((label for label, ch in chunks.items() if ch.char_start <= span["start"] and span["end"] <= ch.char_end), None)
                quote = span["text"].strip()
                if home is None or len(quote.split()) < 4:
                    continue
                cases += 1
                variants = [("original", quote, "verified")]
                collapsed = " ".join(quote.split())
                if collapsed != quote:
                    variants.append(("whitespace_collapsed", collapsed, "verified"))
                curly = collapsed.replace("'", "’").replace('"', "“")
                if curly != collapsed:
                    variants.append(("curly_quotes", curly, "verified"))
                variants.append(("wrapped_in_quotes", f"“{collapsed}”", "verified"))
                for name, edit in _EDITS:
                    edited = edit(" " + collapsed + " ")
                    if edited and edited.strip() != collapsed:
                        variants.append((name, edited.strip(), "rejected"))
                # A wrong chunk must genuinely lack the quote: consecutive clause parts overlap by up to
                # 50 tokens, so a span can sit in two chunks, and citing either is then correct.
                others = [label for label in chunks if label != home and quote not in chunks[label].text]
                if others:
                    variants.append(("cited_wrong_chunk", ("@" + rng.choice(others), quote), "wrong_chunk"))
                variants.append(("invalid_label", ("@E99", quote), "invalid_evidence_id"))
                for name, value, expected in variants:
                    label, text = (value[0][1:], value[1]) if isinstance(value, tuple) else (home, value)
                    check = check_citation(0, 0, Citation(evidence_id=label, quote=text), chunks)
                    if expected == "verified":
                        ok = check.verified
                    elif expected == "rejected":
                        ok = not check.verified and check.status != "wrong_chunk"
                    else:
                        ok = check.status == expected
                    results.setdefault(name, Counter())[("pass" if ok else "fail")] += 1
                    results[name][f"status:{check.status}"] += 1
    finally:
        store.close()
    print(f"verifier check on {cases} expert spans ({args.split} split, oracle chunks); expected outcome per variant")
    print(f"{'variant':<22} {'n':>5} {'as expected':>12}  statuses")
    report = {}
    for name, counter in results.items():
        n = counter["pass"] + counter["fail"]
        statuses = {k[7:]: v for k, v in counter.items() if k.startswith("status:")}
        report[name] = {"n": n, "as_expected": counter["pass"], "statuses": statuses}
        print(f"{name:<22} {n:>5} {counter['pass'] / n:>12.3f}  {statuses}")
    out = root / "experiments/generation/verifier_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split, "spans": cases, "variants": report}, indent=1) + "\n")
    print(f"wrote {out.relative_to(root)}")
    return 0


# --------------------------------------------------------------------------- run / judge / score
def cmd_run(args, settings: Settings) -> int:
    from contract_review.evaluation.generation.runner import load_experiment, run_generation
    from contract_review.generation.settings import load_generation_settings

    config = load_experiment(args.config)
    if args.limit:
        config.limit = args.limit
    evidence = args.evidence.split(",") if args.evidence else config.evidence
    gen_settings = load_generation_settings(overrides=config.overrides)
    client = _client(gen_settings, not args.no_cache)
    store, lookup = _chunk_lookup(settings)
    try:
        for setting in evidence:
            print(f"{config.id} ({config.title}) on {config.split}, evidence {setting}, model {gen_settings.llm.model}", flush=True)
            run_dir = run_generation(config, setting, client, lookup, settings.root, gen_settings, runs_dir=settings.root / RUNS_ROOT, overwrite=args.overwrite, retry_errors=args.retry_errors, document_chunk_ids=lookup.document_chunk_ids)
            run = json.loads((run_dir / "run.json").read_text())
            print(f"  -> {run_dir.relative_to(settings.root)}: {run['status']}, {run['recorded']}/{run['examples']} examples, {run['errors']} API errors, cache {run['cache']}", flush=True)
    finally:
        store.close()
    return 0


def cmd_judge(args, settings: Settings) -> int:
    from contract_review.evaluation.generation.dataset import load_references
    from contract_review.evaluation.generation.judge import judge_run, load_judge_settings
    from contract_review.generation.llm import QuotaExhaustedError, build_client
    from contract_review.generation.settings import load_generation_settings

    overrides = {"model": args.model} if args.model else {}
    judge_settings = load_judge_settings(settings.root, overrides)
    gen_settings = load_generation_settings()
    client = build_client(gen_settings.llm, settings.root, use_cache=True)
    references = load_references(settings.root / DATASET_DIR)
    store, lookup = _chunk_lookup(settings)
    try:
        for run_dir in args.runs:
            print(f"judging {run_dir} with {judge_settings.model}", flush=True)
            try:
                judge_run(Path(run_dir), client, judge_settings, references, lookup)
            except QuotaExhaustedError as error:
                print(f"  stopped: {str(error)[:160]} (judge.jsonl keeps what was judged; rerun to resume)", flush=True)
                return 2
            print(f"  -> {run_dir}/judge.jsonl, cache {{'hits': {client.hits}, 'misses': {client.misses}}}", flush=True)
    finally:
        store.close()
    return 0


def cmd_score(args, settings: Settings) -> int:
    from contract_review.evaluation.generation.dataset import load_references
    from contract_review.evaluation.generation.runner import load_outputs
    from contract_review.evaluation.generation.scoring import score_run

    references = load_references(settings.root / DATASET_DIR)
    embed = None
    if not args.no_semantic:
        from contract_review.retrieval.embedder import Embedder

        embedder = Embedder(settings.embedding)
        embed = lambda texts: embedder.embed_documents(texts)
    store, lookup = _chunk_lookup(settings)
    try:
        for run_dir in map(Path, args.runs):
            records = load_outputs(run_dir)
            rows = lookup(sorted({c for r in records for c in r["evidence_chunk_ids"]}))
            for key in ("final_output", "original") if args.original else ("final_output",):
                scores = score_run(run_dir, references, rows, embed, key)
                _print_scores(scores)
    finally:
        store.close()
    return 0


def _fmt(entry) -> str:
    return "   n/a" if entry is None else f"{entry['mean']:.3f} [{entry['low']:.3f}, {entry['high']:.3f}] n={entry['n']}"


def _print_scores(scores: dict[str, Any]) -> None:
    print(f"\n{scores['run_id']} ({scores['output_scored']}): {scores['examples']} examples, {scores['judged']} judged")
    for metric, entry in scores["summary"].items():
        print(f"  {metric:<26} {_fmt(entry)}")
    eff = scores["efficiency"]
    print(f"  tokens/example: prompt {eff['prompt_tokens']['mean']:.0f}, output {eff['output_tokens']['mean']:.0f}, thinking {eff['thoughts_tokens']['mean']:.0f}; "
          f"latency total median {eff['seconds_total']['median']:.2f} s (p95 {eff['seconds_total']['p95']:.2f})")
    print(f"  counts: {scores['counts']}")


def cmd_compare(args, settings: Settings) -> int:
    from contract_review.evaluation.generation.scoring import SUMMARY_METRICS, load_rows
    from contract_review.evaluation.scoring import paired_difference

    a = load_rows(Path(args.run_a))
    b = load_rows(Path(args.run_b))
    metrics = args.metric or list(SUMMARY_METRICS)
    print(f"B - A   A = {args.run_a}   B = {args.run_b}")
    for metric in metrics:
        ids = {r["query_id"] for r in a if r.get(metric) is not None} & {r["query_id"] for r in b if r.get(metric) is not None}
        if len(ids) < 2:
            print(f"  {metric:<26} too few paired values ({len(ids)})")
            continue
        ra = [r for r in a if r["query_id"] in ids]
        rb = [r for r in b if r["query_id"] in ids]
        d = paired_difference(ra, rb, metric)
        flag = "*" if d["significant"] else " "
        print(f"  {metric:<26} A {d['a']:.3f}  B {d['b']:.3f}  diff {d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]{flag} n={d['queries']} (better {d['better']}, worse {d['worse']})")
    return 0


def cmd_show(args, settings: Settings) -> int:
    from contract_review.evaluation.generation.dataset import load_references
    from contract_review.evaluation.generation.judge import load_judgements
    from contract_review.evaluation.generation.runner import load_outputs

    run_dir = Path(args.run)
    record = next((r for r in load_outputs(run_dir) if r["example_id"] == args.example), None)
    if record is None:
        raise LookupError(f"{args.example} is not in {run_dir}")
    result = record["result"]
    print(f"{args.example} | evidence: {record['evidence_setting']} | question: {result['question']}")
    store, lookup = _chunk_lookup(settings)
    try:
        rows = lookup(record["evidence_chunk_ids"])
    finally:
        store.close()
    for label, chunk_id in result["evidence_ids"].items():
        text = rows[chunk_id]["text"]
        print(f"\n[{label}] {chunk_id} | {rows[chunk_id]['heading_path'] or ''}\n  " + (text if args.full else text[:300] + ("..." if len(text) > 300 else "")).replace("\n", "\n  "))
    _print_result(result)
    judgement = load_judgements(run_dir).get(args.example)
    if judgement and judgement.get("grounding"):
        g = judgement["grounding"]
        print("\njudge (grounding):")
        for c in g["claims"]:
            print(f"  {c['verdict']:<20} {c['claim']}")
        print(f"  citations: {[(v['citation'], v['supports']) for v in g['citations']]}; relevance {g['answer_relevance']}; missing qualification: {g['missing_qualification']} {g.get('missing_qualification_detail') or ''}")
    if judgement and judgement.get("correctness"):
        print(f"judge (correctness): {judgement['correctness']['verdict']}: {judgement['correctness']['reason']}")
    if args.reference:
        ref = load_references(settings.root / DATASET_DIR)[args.example]
        print(f"\nreference ({ref.answer_type}, answerable={ref.answerable}): {ref.reference_short!r}")
        for s in ref.spans[:5]:
            print(f"  expert span [{s['start']}:{s['end']}]: {s['text'][:200]!r}")
    return 0


# --------------------------------------------------------------------------- parser
def register(sub) -> None:
    parser = sub.add_parser("gen", help="Phase 1.3: grounded generator and its evaluation")
    gsub = parser.add_subparsers(dest="gen_command", required=True)

    p = gsub.add_parser("key", help="is a Gemini API key configured (never prints it)")
    p.set_defaults(func=cmd_key)

    p = gsub.add_parser("models", help="list Gemini models this key can call")
    p.add_argument("--filter", default="gemini")
    p.set_defaults(func=cmd_models)

    p = gsub.add_parser("ask", help="retrieve, generate and verify one answer, showing every step")
    p.add_argument("question")
    p.add_argument("--doc", required=True, help="document id, title or unique fragment")
    p.add_argument("--query", help="retrieval query (default: the question)")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--show-prompt", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE", help="override a generation.toml value")
    p.set_defaults(func=cmd_ask)

    p = gsub.add_parser("dataset", help="build the generator evaluation dataset")
    p.set_defaults(func=cmd_dataset)

    p = gsub.add_parser("verifier-check", help="validate the quote verifier (no API calls)")
    p.add_argument("--split", default="dev")
    p.set_defaults(func=cmd_verifier_check)

    p = gsub.add_parser("run", help="run an experiment config")
    p.add_argument("config", type=Path)
    p.add_argument("--evidence", help="oracle, retrieved, full (whole contract) or a comma list (default: from the config)")
    p.add_argument("--limit", type=int)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--retry-errors", action="store_true", help="re-generate examples that ended in an API error")
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=cmd_run)

    p = gsub.add_parser("judge", help="LLM-judge run outputs")
    p.add_argument("runs", nargs="+")
    p.add_argument("--model")
    p.set_defaults(func=cmd_judge)

    p = gsub.add_parser("score", help="compute metrics for runs")
    p.add_argument("runs", nargs="+")
    p.add_argument("--original", action="store_true", help="also score the first attempt (before reflection/policy)")
    p.add_argument("--no-semantic", action="store_true")
    p.set_defaults(func=cmd_score)

    p = gsub.add_parser("compare", help="paired comparison of two scored runs")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--metric", action="append")
    p.set_defaults(func=cmd_compare)

    p = gsub.add_parser("show", help="inspect one example of a run")
    p.add_argument("run")
    p.add_argument("example")
    p.add_argument("--full", action="store_true")
    p.add_argument("--reference", action="store_true", help="also print the reference (evaluator view)")
    p.set_defaults(func=cmd_show)
