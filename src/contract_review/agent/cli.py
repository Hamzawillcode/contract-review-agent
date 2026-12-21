"""`cra agent ...`: the contract review agent (LangGraph) and its end-to-end evaluation.

    cra agent graph                        print the graph (Mermaid)
    cra agent review DOC [--mode rag|long_context] [--auto]
                                           extract 41 clause types, score risk, draft redlines, then stop
                                           for lawyer approval (state saved in PostgreSQL)
    cra agent approve THREAD --approve R-x --reject R-y --edit R-z="new text" | --approve-all | --decisions FILE
                                           resume the review with the lawyer's decisions -> final report
    cra agent eval --contracts N [--modes rag,long_context]
                                           run the agent on N CUAD test contracts (no approval step)
    cra agent score RUN                    metrics against CUAD expert labels -> RUN/scores.json
    cra agent judge RUN [--mode rag] [--model M] [--provider openai --thinking-level low --tag openai]
                                           LLM judge (faithfulness, answer relevance, correctness)

eval and review take --provider gemini|openai and --model M to run the agent on another model
(default: config/generation.toml [llm]); the run records both, and scoring prices the run's model.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from contract_review.config import Settings

AGENT_RUNS = Path("experiments/agent/runs")
SPLIT_MANIFEST = Path("config/eval/cuad_split_v1.json")


def _llm_overrides(args) -> dict[str, Any]:
    overrides = {}
    if getattr(args, "provider", None):
        overrides["provider"] = args.provider
    if getattr(args, "model", None):
        overrides["model"] = args.model
    return overrides


def _dependencies(settings: Settings, mode: str | None = None, with_retrieval: bool = True, llm_overrides: dict[str, Any] | None = None):
    from contract_review.agent.graph import AgentDependencies
    from contract_review.agent.settings import load_agent_settings, load_clause_types
    from contract_review.generation.llm import build_client
    from contract_review.retrieval.service import RetrievalService
    from contract_review.risk.playbook import load_playbook
    from contract_review.tracing import TracedClient, configure_tracing

    agent_settings = load_agent_settings(settings.root, mode=mode, llm_overrides=llm_overrides)
    tracing = configure_tracing()
    clause_types = load_clause_types(agent_settings.clause_types_path)
    playbook = load_playbook(agent_settings.playbook_path, {c.category for c in clause_types})
    llm = agent_settings.generation.llm
    client = TracedClient(build_client(llm, settings.root), name=llm.provider, provider="openai" if llm.provider == "openai" else "google_genai")
    service = RetrievalService(settings)
    deps = AgentDependencies(agent_settings, client, clause_types, playbook, retrieval_service=service)
    print(f"agent: mode {agent_settings.mode}, model {llm.provider}/{llm.model}, playbook {playbook.name} v{playbook.version} ({len(playbook.rules)} rules), "
          f"LangSmith tracing {'on, project ' + str(tracing['project']) if tracing['enabled'] else 'off'}", flush=True)
    return deps, service


def _checkpointer(settings: Settings):
    from langgraph.checkpoint.postgres import PostgresSaver

    return PostgresSaver.from_conn_string(settings.database.conninfo())


def _run_config(deps, thread_id: str, mode: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}, "max_concurrency": deps.settings.max_concurrency, "run_name": f"contract review ({mode})", "tags": ["review", mode], "metadata": {"thread_id": thread_id, "mode": mode}}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def render_markdown(report: dict[str, Any]) -> str:
    risk = report["risk"]
    lines = [f"# Contract review: {report.get('document_title') or report['document_id']}", "",
             f"- Approach: {report['mode']}",
             f"- Clause types found: {report['n_present']} of {len(report['clauses'])} (unknown: {report['n_unknown']})",
             f"- Risk score: {risk['score']} / 100 ({risk['band']}), playbook {risk['playbook']}",
             f"- Review status: {report['review_status']}",
             f"- Model calls: {report['usage']['calls']}, tokens in/out: {report['usage']['prompt_tokens']:,} / {report['usage']['output_tokens'] + report['usage']['thoughts_tokens']:,}, estimated cost ${report['estimated_cost_usd']:.4f}",
             "", "## Risks", "", "| Severity | Rule | Clause type | Issue |", "|---|---|---|---|"]
    for f in risk["findings"]:
        mitigated = f" (lowered from {f['base_severity']}: {', '.join(f['mitigated_by'])})" if f["mitigated_by"] else ""
        lines.append(f"| {f['severity']}{mitigated} | {f['rule_id']} | {f['category']} ({f['trigger']}) | {f['issue']} |")
    lines += ["", "## Redlines", ""]
    for r in report["redlines"]:
        lines += [f"### {r['redline_id']} [{r['status']}] ({r['kind']}, {r['severity']})", ""]
        if r.get("original_text"):
            lines += [f"Replace (quote check: {r.get('quote_status')}):", "", f"> {r['original_text']}", ""]
        lines += ["With:" if r["kind"] == "amend" else "Insert:", "", f"> {r.get('final_text') or r.get('proposed_text')}", "", f"Rationale: {r.get('rationale')}", ""]
    lines += ["## Clauses", "", "| Clause type | Found | Answer | Verified quote |", "|---|---|---|---|"]
    for c in report["clauses"]:
        quote = next((q["quote"] for q in c["citations"] if q["status"] in ("exact", "whitespace", "typography")), "")
        found = "unknown" if c["present"] is None else ("yes" if c["present"] else "no")
        answer = (c.get("short_answer") or (c.get("answer") or "")[:120] if c["present"] else "").replace("|", "/").replace("\n", " ")
        lines.append(f"| {c['category']} | {found} | {answer} | {quote[:160].replace('|', '/').replace(chr(10), ' ')} |")
    return "\n".join(lines) + "\n"


def _write_report(deps, thread_id: str, report: dict[str, Any]) -> Path:
    folder = deps.settings.reports_dir / thread_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    (folder / "report.md").write_text(render_markdown(report))
    return folder


def _print_pending(payload: dict[str, Any], thread_id: str) -> None:
    print(f"\nRisk score {payload['risk_score']} ({payload['risk_band']}). {len(payload['redlines'])} redline(s) wait for lawyer approval:")
    for r in payload["redlines"]:
        print(f"\n  {r['redline_id']}  [{r['severity']}, {r['kind']}]  {r['category']}")
        if r.get("original_text"):
            print(f"    replace ({r.get('quote_status')}): {r['original_text'][:300]}")
        print(f"    with:    {(r.get('proposed_text') or '')[:300]}")
        print(f"    why:     {(r.get('rationale') or '')[:200]}")
    print(f"\nResume with: cra agent approve {thread_id} --approve-all   (or --approve/--reject/--edit ID=TEXT)")


# --------------------------------------------------------------------------- commands
def cmd_graph(args, settings: Settings) -> int:
    from unittest.mock import MagicMock

    from contract_review.agent.graph import build_graph

    deps = MagicMock()
    print(build_graph(deps).get_graph().draw_mermaid())
    return 0


def cmd_review(args, settings: Settings) -> int:
    from contract_review.agent.graph import build_graph

    deps, service = _dependencies(settings, args.mode, llm_overrides=_llm_overrides(args))
    mode = deps.settings.mode
    thread_id = args.thread or f"{_slug(args.document)}-{mode}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    inputs: dict[str, Any] = {"document_id": args.document, "mode": mode, "review_mode": "auto" if args.auto else "lawyer"}
    if args.clauses:
        inputs["categories"] = [c.strip() for c in args.clauses.split(",")]
    try:
        with _checkpointer(settings) as checkpointer:
            checkpointer.setup()
            graph = build_graph(deps, checkpointer)
            state = graph.invoke(inputs, _run_config(deps, thread_id, mode))
            values = graph.get_state(_run_config(deps, thread_id, mode)).values
    finally:
        service.close()
    print(f"thread {thread_id}: {values['document_id']}, {sum(1 for e in values['extractions'] if e['present'])} of {len(values['extractions'])} clause types found")
    for error in values.get("errors", []):
        print(f"  error: {error}")
    if "__interrupt__" in state:
        _print_pending(state["__interrupt__"][0].value, thread_id)
        return 0
    folder = _write_report(deps, thread_id, state["report"])
    print(f"report -> {folder.relative_to(settings.root)}/report.md")
    return 0


def _decisions(args) -> dict[str, Any]:
    if args.decisions:
        return json.loads(Path(args.decisions).read_text())
    decisions: dict[str, Any] = {}
    for ids, kind in ((args.approve, "approve"), (args.reject, "reject")):
        for redline_id in (ids or "").split(","):
            if redline_id.strip():
                decisions[redline_id.strip()] = {"decision": kind}
    for item in args.edit or []:
        redline_id, _, text = item.partition("=")
        decisions[redline_id.strip()] = {"decision": "edit", "text": text}
    return decisions


def cmd_approve(args, settings: Settings) -> int:
    from langgraph.types import Command

    from contract_review.agent.graph import build_graph

    deps, service = _dependencies(settings)
    try:
        with _checkpointer(settings) as checkpointer:
            checkpointer.setup()
            graph = build_graph(deps, checkpointer)
            config = _run_config(deps, args.thread, "resume")
            snapshot = graph.get_state(config)
            if not snapshot.next:
                raise ValueError(f"thread {args.thread} is not waiting for approval")
            decisions = _decisions(args)
            if args.approve_all:
                pending = snapshot.tasks[0].interrupts[0].value["redlines"]
                decisions = {r["redline_id"]: {"decision": "approve"} for r in pending} | decisions
            state = graph.invoke(Command(resume=decisions), config)
    finally:
        service.close()
    folder = _write_report(deps, args.thread, state["report"])
    for r in state["report"]["redlines"]:
        print(f"  {r['redline_id']}: {r['status']}")
    print(f"report -> {folder.relative_to(settings.root)}/report.md")
    return 0


def _test_documents(settings: Settings, split: str) -> list[str]:
    from contract_review.evaluation.splits import load_manifest
    from contract_review.ingestion.cuad import CUAD_ID_PREFIX
    from contract_review.ingestion.loaders import make_document_id

    manifest = load_manifest(settings.root / SPLIT_MANIFEST)
    return [make_document_id(title, prefix=CUAD_ID_PREFIX) for title in manifest.splits[split]]


def cmd_eval(args, settings: Settings) -> int:
    from contract_review.agent.evaluate import run_agent_eval, select_contracts
    from contract_review.agent.graph import build_graph

    modes = [m.strip() for m in args.modes.split(",")]
    available = _test_documents(settings, args.split)
    if args.documents:  # explicit contracts, e.g. the longest ones
        documents = [d.strip() for d in args.documents.split(",") if d.strip()]
        missing = sorted(set(documents) - set(available))
        if missing:
            raise SystemExit(f"not in the {args.split} split: {missing}")
    else:  # the seeded order; --skip moves past contracts an earlier run used
        documents = select_contracts(available, args.skip + args.contracts, args.seed)[args.skip:]
    run_dir = settings.root / AGENT_RUNS / args.run
    deps, service = _dependencies(settings, llm_overrides=_llm_overrides(args))
    (run_dir).mkdir(parents=True, exist_ok=True)
    meta = {"run": args.run, "split": args.split, "seed": args.seed, "skip": args.skip, "explicit_documents": bool(args.documents), "contracts": documents, "modes": modes,
            "agent_settings": {k: str(v) for k, v in vars(deps.settings).items() if k not in ("generation",)},
            "generation_settings": deps.settings.generation.as_dict(), "generation_fingerprint": deps.settings.generation.fingerprint(),
            "playbook": f"{deps.playbook.name} v{deps.playbook.version}", "started_at": datetime.now().isoformat(timespec="seconds")}
    meta_path = run_dir / "run.json"
    if meta_path.exists():  # resuming or re-running part of a run: keep the original record, log this invocation
        first = json.loads(meta_path.read_text())
        if first.get("generation_fingerprint") != meta["generation_fingerprint"]:
            raise SystemExit(f"{args.run} was run with other generation settings (fingerprint {first.get('generation_fingerprint')}, "
                             f"now {meta['generation_fingerprint']}); use a new --run name instead of mixing configurations")
        invocation = {"started_at": meta["started_at"], "contracts": documents, "modes": modes}
        first["contracts"] = list(dict.fromkeys(first.get("contracts", []) + documents))
        first["invocations"] = first.get("invocations", []) + [invocation]
        meta = first
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    try:
        graph = build_graph(deps)
        # contract by contract, both modes each, so a quota stop leaves complete pairs
        status = run_agent_eval(graph, documents, modes, run_dir, deps.settings.max_concurrency)
    finally:
        service.close()
    print(f"  -> {run_dir.relative_to(settings.root)}: {status}")
    return 0 if not status["stopped"] else 2


def _gold(settings: Settings):
    from contract_review.evaluation.cuad_labels import parse_entries
    from contract_review.ingestion.cuad import load_cuad_json

    return {(a.document_id, a.category): a for a in parse_entries(load_cuad_json(settings.paths.cuad_json))}


def cmd_score(args, settings: Settings) -> int:
    from contract_review.agent.evaluate import judge_agreement, score_agent_run, score_judgements
    from contract_review.agent.settings import load_agent_settings, load_clause_types
    from contract_review.risk.playbook import load_playbook
    from contract_review.storage.database import ChunkStore

    agent_settings = load_agent_settings(settings.root)
    playbook = load_playbook(agent_settings.playbook_path, {c.category for c in load_clause_types(agent_settings.clause_types_path)})
    run_dir = settings.root / AGENT_RUNS / args.run
    modes = [m.strip() for m in args.modes.split(",")]
    run_model = json.loads((run_dir / "run.json").read_text()).get("generation_settings", {}).get("llm", {}).get("model")
    cost = lambda prompt, output: agent_settings.cost(prompt, output, run_model)  # noqa: E731
    store = ChunkStore.open(settings.database)
    try:
        offsets = {row["chunk_id"]: (row["char_start"], row["char_end"]) for row in store.chunk_offsets()}
    finally:
        store.close()
    scores = score_agent_run(run_dir, modes, _gold(settings), playbook, offsets, cost, only_common=not args.all)
    scores["model"] = run_model
    scores["pricing_per_million_usd"] = agent_settings.prices(run_model)
    for mode in modes:
        judged = score_judgements(run_dir, mode)
        if judged:
            scores["modes"][mode]["judge"] = judged
        check = score_judgements(run_dir, mode, "check")
        if check:
            scores["modes"][mode]["judge_check"] = check
            scores["modes"][mode]["judge_agreement"] = judge_agreement(run_dir, mode, None, "check")
        # other judges (e.g. --tag openai): scored separately, plus their agreement with the main judge
        for path in sorted(run_dir.glob(f"judge-{mode}-*.jsonl")):
            tag = path.stem.removeprefix(f"judge-{mode}-")
            if tag == "check":
                continue
            scores["modes"][mode].setdefault("judge_by_tag", {})[tag] = score_judgements(run_dir, mode, tag)
            agreement = judge_agreement(run_dir, mode, None, tag)
            if agreement:
                scores["modes"][mode].setdefault("judge_agreement_by_tag", {})[tag] = agreement
    (run_dir / "scores.json").write_text(json.dumps(scores, indent=1, default=str) + "\n")
    for mode, s in scores["modes"].items():
        e = s["extraction"]
        print(f"{mode}: {s['contracts']} contracts | clause F1 {e['f1']} P {e['precision']} R {e['recall']} | span hit {s['span_hit']} | quotes verified {s['quote_verified_rate_final']} | "
              f"risk F1 {s['risk_flags']['f1']} | latency median {s['latency_seconds']['median']} s | cost/contract ${s['cost_usd_per_contract']}")
    print(f"-> {(run_dir / 'scores.json').relative_to(settings.root)}")
    return 0


def cmd_judge(args, settings: Settings) -> int:
    from contract_review.agent.evaluate import judge_agent_run
    from contract_review.evaluation.generation.judge import load_judge_settings
    from contract_review.generation.llm import build_client
    from contract_review.generation.settings import load_generation_settings
    from contract_review.storage.database import ChunkStore

    overrides: dict[str, Any] = {"model": args.model} if args.model else {}
    if args.thinking_level is not None:  # OpenAI reasoning models: reasoning_effort
        overrides["thinking_level"] = args.thinking_level
    judge_settings = load_judge_settings(settings.root, overrides)
    llm = load_generation_settings(root=settings.root).llm
    if args.provider:
        from dataclasses import replace

        llm = replace(llm, provider=args.provider)
    client = build_client(llm, settings.root)
    store = ChunkStore.open(settings.database)
    try:
        lookup = lambda ids: {cid: row["text"] for cid, row in store.get_chunks(ids).items()}  # noqa: E731
        run_dir = settings.root / AGENT_RUNS / args.run
        print(f"judge {llm.provider}/{judge_settings.model} on {run_dir.name} ({args.mode})", flush=True)
        judge_agent_run(run_dir, args.mode, client, judge_settings, _gold(settings), lookup, max_workers=args.workers,
                        with_correctness=not args.no_correctness, sample=args.sample, seed=args.seed, tag=args.tag)
    finally:
        store.close()
    return 0


def register(sub) -> None:
    parser = sub.add_parser("agent", help="contract review agent (LangGraph): review, approve, evaluate")
    asub = parser.add_subparsers(dest="agent_command", required=True)

    p = asub.add_parser("graph", help="print the agent graph as Mermaid")
    p.set_defaults(func=cmd_graph)

    p = asub.add_parser("review", help="review one contract; stops for lawyer approval of the redlines")
    p.add_argument("document", help="document id, title or unique fragment")
    p.add_argument("--mode", choices=["rag", "long_context"])
    p.add_argument("--auto", action="store_true", help="no approval step (every redline stays pending)")
    p.add_argument("--thread", help="thread id (default: derived from the document and time)")
    p.add_argument("--clauses", help="comma-separated clause types (default: all 41)")
    p.add_argument("--provider", choices=["gemini", "openai"], help="LLM provider (default: config/generation.toml)")
    p.add_argument("--model", help="generator model (default: config/generation.toml)")
    p.set_defaults(func=cmd_review)

    p = asub.add_parser("approve", help="resume a review with the lawyer's decisions")
    p.add_argument("thread")
    p.add_argument("--approve", help="comma-separated redline ids")
    p.add_argument("--reject", help="comma-separated redline ids")
    p.add_argument("--edit", action="append", metavar="ID=TEXT")
    p.add_argument("--approve-all", action="store_true")
    p.add_argument("--decisions", help="JSON file {redline_id: {decision, text}}")
    p.set_defaults(func=cmd_approve)

    p = asub.add_parser("eval", help="run the agent on CUAD contracts (no approval step)")
    p.add_argument("--contracts", type=int, default=8)
    p.add_argument("--modes", default="rag,long_context")
    p.add_argument("--split", default="test")
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--run", default="E2E-v1")
    p.add_argument("--skip", type=int, default=0, help="skip the first N contracts of the seeded order (fresh contracts after an earlier run)")
    p.add_argument("--documents", help="comma-separated document ids to evaluate instead of a seeded sample")
    p.add_argument("--provider", choices=["gemini", "openai"], help="LLM provider (default: config/generation.toml)")
    p.add_argument("--model", help="generator model (default: config/generation.toml)")
    p.set_defaults(func=cmd_eval)

    p = asub.add_parser("score", help="score an agent evaluation run against CUAD labels")
    p.add_argument("run")
    p.add_argument("--modes", default="rag,long_context")
    p.add_argument("--all", action="store_true", help="score every completed contract per mode (default: only contracts all modes completed)")
    p.set_defaults(func=cmd_score)

    p = asub.add_parser("judge", help="LLM judge on the clauses the agent reported present")
    p.add_argument("run")
    p.add_argument("--mode", default="rag")
    p.add_argument("--model")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-correctness", action="store_true", help="grounding call only (faithfulness, relevance, citations)")
    p.add_argument("--sample", type=int, help="judge a seeded sample of N clauses (consistency check)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--tag", help="name for this judge's output file, e.g. check -> judge-rag-check.jsonl")
    p.add_argument("--provider", choices=["gemini", "openai"], help="judge provider (default: config/generation.toml [llm])")
    p.add_argument("--thinking-level", help="reasoning effort for reasoning models, e.g. low or medium")
    p.set_defaults(func=cmd_judge)
