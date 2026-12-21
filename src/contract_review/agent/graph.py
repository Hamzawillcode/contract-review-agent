"""The contract review agent as a LangGraph state graph.

    START -> load_contract --(mode)--> retrieve_evidence --Send x41--> extract_clause --+
                               \\                                                         |
                                +--> extract_long_context -------------------------------+--> check_presence
    check_presence -> assess_risk --(any redline?)--> draft_redlines -> human_review (interrupt) -> finalize -> END
                                  \\--(no)----------------------------------------------------------> finalize

* check_presence (config [presence_check]) re-checks every clause type reported present from its
  definition, answer and verified quotes, in one call; `extractions` merges records by clause type,
  so the node can update records the extraction branches wrote.

* retrieve_evidence runs the Phase 1.2 retriever once per clause type (sequentially: one database
  connection, models loaded once), then Send() fans out one extract_clause task per clause type;
  LangGraph runs them in parallel (max_concurrency) and the reducer on `extractions` collects them.
* human_review calls interrupt(): the run stops, the state is saved by the checkpointer, and a
  lawyer's decisions resume it (Command(resume=...)). In review_mode "auto" (evaluation) there is no
  interrupt and every redline stays "pending".
"""

from __future__ import annotations

import operator
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from contract_review.agent.extraction import extract_long_context, extract_rag
from contract_review.agent.presence import check_presence
from contract_review.agent.settings import AgentSettings, ClauseType
from contract_review.generation.generator import GroundedGenerator
from contract_review.generation.llm import LLMClient
from contract_review.generation.schemas import EvidenceChunk, LLMUsage
from contract_review.redlines.drafter import draft_redline
from contract_review.risk.playbook import Playbook, score_contract

DECISIONS = ("approve", "reject", "edit")


def merge_by_category(left: list[dict[str, Any]] | None, right: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Reducer for `extractions`: parallel branches add records; a later record for the same
    clause type replaces the earlier one (used by check_presence)."""
    merged = {r["category"]: r for r in (left or [])}
    for record in right or []:
        merged[record["category"]] = record
    return list(merged.values())


class ReviewState(TypedDict, total=False):
    document_id: str
    document_title: str | None
    n_chunks: int
    mode: str  # rag | long_context
    review_mode: str  # lawyer | auto
    categories: list[str]
    evidence: dict[str, list[dict[str, Any]]]  # clause type -> chunks shown (RAG)
    retrieval: dict[str, list[dict[str, Any]]]  # clause type -> ranked chunk ids and scores
    extractions: Annotated[list[dict[str, Any]], merge_by_category]
    long_context: dict[str, Any]
    presence_check: dict[str, Any]
    risk: dict[str, Any]
    redlines: list[dict[str, Any]]
    decisions: dict[str, Any]
    review_status: str
    report: dict[str, Any]
    timings: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]


class ClauseTask(TypedDict):
    category: str
    chunks: list[dict[str, Any]]


def _chunk_dict(chunk: EvidenceChunk) -> dict[str, Any]:
    return chunk.model_dump(mode="json")


def _usage_sum(items) -> LLMUsage:
    total = LLMUsage()
    for usage in items:
        total = total.add(LLMUsage(**usage))
    return total


class AgentDependencies:
    """What the nodes need: the retriever, the chunk store, the LLM client, settings, playbook."""

    def __init__(self, settings: AgentSettings, client: LLMClient, clause_types: list[ClauseType], playbook: Playbook, retrieval_service=None, store=None) -> None:
        self.settings = settings
        self.client = client
        self.clause_types = {c.category: c for c in clause_types}
        self.playbook = playbook
        self.retrieval = retrieval_service
        self.store = store if store is not None else (retrieval_service.store if retrieval_service is not None else None)
        self.generator = GroundedGenerator(client, settings.generation)


def build_graph(deps: AgentDependencies, checkpointer=None):
    settings = deps.settings

    def load_contract(state: ReviewState) -> dict[str, Any]:
        started = time.perf_counter()
        document_id = deps.store.resolve_document(state["document_id"])
        rows = deps.store.document_chunks(document_id)
        if not rows:
            raise ValueError(f"document {document_id} has no chunks; ingest it first (cra ingest ...)")
        categories = state.get("categories") or list(deps.clause_types)
        unknown = [c for c in categories if c not in deps.clause_types]
        if unknown:
            raise ValueError(f"unknown clause types: {unknown}")
        return {
            "document_id": document_id,
            "document_title": rows[0].get("document_title"),
            "n_chunks": len(rows),
            "categories": categories,
            "mode": state.get("mode") or settings.mode,
            "review_mode": state.get("review_mode") or "lawyer",
            "timings": [{"node": "load_contract", "seconds": round(time.perf_counter() - started, 3)}],
        }

    def route_mode(state: ReviewState) -> str:
        return "extract_long_context" if state["mode"] == "long_context" else "retrieve_evidence"

    def retrieve_evidence(state: ReviewState) -> dict[str, Any]:
        started = time.perf_counter()
        evidence: dict[str, list[dict[str, Any]]] = {}
        trace: dict[str, list[dict[str, Any]]] = {}
        for category in state["categories"]:
            clause = deps.clause_types[category]
            result = deps.retrieval.search(settings.retrieval_method, clause.retrieval_query, top_k=settings.top_k, document_ids=[state["document_id"]], candidates=settings.candidates)
            evidence[category] = [_chunk_dict(EvidenceChunk.from_hit(hit)) for hit in result.hits]
            trace[category] = [
                {"chunk_id": h.chunk_id, "rerank_score": h.rerank_score, "rrf_rank": h.rrf_rank, "bm25_rank": h.bm25_rank, "dense_rank": h.dense_rank}
                for h in result.hits
            ]
        return {"evidence": evidence, "retrieval": trace, "timings": [{"node": "retrieve_evidence", "seconds": round(time.perf_counter() - started, 3)}]}

    def fan_out(state: ReviewState) -> list[Send]:
        return [Send("extract_clause", {"category": c, "chunks": state["evidence"][c]}) for c in state["categories"]]

    def extract_clause(task: ClauseTask) -> dict[str, Any]:
        clause = deps.clause_types[task["category"]]
        chunks = [EvidenceChunk(**c) for c in task["chunks"]]
        try:
            record = extract_rag(deps.generator, clause, chunks)
        except Exception as error:  # noqa: BLE001 - one clause type failing must not stop the review
            if type(error).__name__ == "QuotaExhaustedError":
                raise
            from contract_review.agent.extraction import summarize

            record = summarize(clause, "rag", None, [c.chunk_id for c in chunks], error=f"{type(error).__name__}: {error}")
        return {"extractions": [record], "errors": [f"{clause.category}: {record['error']}"] if record["error"] else []}

    def extract_long_context_node(state: ReviewState) -> dict[str, Any]:
        started = time.perf_counter()
        rows = deps.store.document_chunks(state["document_id"])
        chunks = [EvidenceChunk.from_row(row) for row in rows]
        clauses = [deps.clause_types[c] for c in state["categories"]]
        records, info = extract_long_context(deps.client, settings, clauses, chunks)
        errors = [f"long context: {info['error']}"] if info.get("error") else []
        return {"extractions": records, "long_context": info, "errors": errors, "timings": [{"node": "extract_long_context", "seconds": round(time.perf_counter() - started, 3)}]}

    def check_presence_node(state: ReviewState) -> dict[str, Any]:
        if not settings.presence_check:
            return {"presence_check": {"enabled": False}}
        started = time.perf_counter()
        records, info = check_presence(deps.client, settings.generation.llm, deps.clause_types, state["extractions"])
        info["enabled"] = True
        errors = [f"presence check: {info['error']}"] if info.get("error") else []
        return {"extractions": records, "presence_check": info, "errors": errors, "timings": [{"node": "check_presence", "seconds": round(time.perf_counter() - started, 3)}]}

    def assess_risk(state: ReviewState) -> dict[str, Any]:
        started = time.perf_counter()
        presence = {r["category"]: r["present"] for r in state["extractions"]}
        report = score_contract(deps.playbook, presence)
        return {"risk": report.to_dict(), "timings": [{"node": "assess_risk", "seconds": round(time.perf_counter() - started, 4)}]}

    def route_redlines(state: ReviewState) -> str:
        return "draft_redlines" if any(f["redline"] != "none" for f in state["risk"]["findings"]) else "finalize"

    def draft_redlines(state: ReviewState) -> dict[str, Any]:
        started = time.perf_counter()
        by_category = {r["category"]: r for r in state["extractions"]}
        evidence = state.get("evidence") or {}

        def clause_chunks(category: str) -> list[EvidenceChunk]:
            record = by_category.get(category) or {}
            cited = {c["chunk_id"] for c in record.get("citations", []) if c["status"] in ("exact", "whitespace", "typography") and c.get("chunk_id")}
            if category in evidence:
                pool = [EvidenceChunk(**c) for c in evidence[category]]
            else:  # long context: fetch the cited chunks
                pool = [EvidenceChunk.from_row(row) for row in deps.store.get_chunks(sorted(cited)).values()]
            chosen = [c for c in pool if c.chunk_id in cited]
            return chosen or pool

        findings = [f for f in state["risk"]["findings"] if f["redline"] != "none"]
        # Database reads happen here, sequentially: the store's single connection is not shared across threads.
        evidence_for = {f["rule_id"]: (clause_chunks(f["category"]) if f["redline"] == "amend" else []) for f in findings}

        def work(finding):
            chunks = evidence_for[finding["rule_id"]]
            try:
                return draft_redline(deps.client, settings.generation.llm, finding, chunks, settings.generation.context)
            except Exception as error:  # noqa: BLE001
                if type(error).__name__ == "QuotaExhaustedError":
                    raise
                return {"redline_id": f"R-{finding['rule_id']}", "rule_id": finding["rule_id"], "category": finding["category"], "severity": finding["severity"], "kind": finding["redline"], "error": f"{type(error).__name__}: {error}", "status": "pending", "decision": None, "usage": LLMUsage().model_dump(), "seconds": 0.0}

        with ThreadPoolExecutor(max_workers=settings.max_concurrency) as pool:
            redlines = list(pool.map(work, findings))
        errors = [f"redline {r['redline_id']}: {r['error']}" for r in redlines if r.get("error")]
        return {"redlines": redlines, "errors": errors, "timings": [{"node": "draft_redlines", "seconds": round(time.perf_counter() - started, 3)}]}

    def human_review(state: ReviewState) -> dict[str, Any]:
        redlines = [dict(r) for r in state.get("redlines", [])]
        if state.get("review_mode") == "auto":
            return {"redlines": redlines, "decisions": {}, "review_status": "not reviewed (automatic run): every redline is pending"}
        decisions = interrupt(
            {
                "document_id": state["document_id"],
                "risk_score": state["risk"]["score"],
                "risk_band": state["risk"]["band"],
                "redlines": [
                    {k: r.get(k) for k in ("redline_id", "category", "severity", "kind", "original_text", "proposed_text", "rationale", "quote_status")}
                    for r in redlines
                ],
                "instructions": "Resume with {redline_id: {'decision': 'approve'|'reject'|'edit', 'text': <edited text for edit>, 'note': optional}}",
            }
        )
        ids = {r["redline_id"] for r in redlines}
        unknown = set(decisions) - ids
        if unknown:
            raise ValueError(f"decisions for unknown redlines: {sorted(unknown)}")
        for redline in redlines:
            decision = decisions.get(redline["redline_id"])
            if decision is None:
                continue
            kind = decision.get("decision")
            if kind not in DECISIONS:
                raise ValueError(f"{redline['redline_id']}: decision must be one of {DECISIONS}")
            if kind == "edit" and not (decision.get("text") or "").strip():
                raise ValueError(f"{redline['redline_id']}: an edit needs the edited text")
            redline["decision"] = decision
            redline["status"] = {"approve": "approved", "reject": "rejected", "edit": "approved with edits"}[kind]
            if kind == "edit":
                redline["final_text"] = decision["text"]
            elif kind == "approve":
                redline["final_text"] = redline.get("proposed_text")
        pending = sum(1 for r in redlines if r["status"] == "pending")
        return {"redlines": redlines, "decisions": decisions, "review_status": f"reviewed by a lawyer ({len(decisions)} decisions, {pending} pending)"}

    def finalize(state: ReviewState) -> dict[str, Any]:
        extractions = sorted(state["extractions"], key=lambda r: list(deps.clause_types).index(r["category"]))
        usages = [r["usage"] for r in extractions] + [r.get("usage") or {} for r in state.get("redlines", [])]
        if state.get("long_context", {}).get("usage"):
            usages.append(state["long_context"]["usage"])
        if state.get("presence_check", {}).get("usage"):
            usages.append(state["presence_check"]["usage"])
        usage = _usage_sum(u for u in usages if u)
        report = {
            "document_id": state["document_id"],
            "document_title": state.get("document_title"),
            "mode": state["mode"],
            "clauses": [
                {k: r.get(k) for k in ("category", "present", "raw_present", "present_before_check", "presence_check", "short_answer", "answer", "citations", "revised", "error")}
                for r in extractions
            ],
            "n_present": sum(1 for r in extractions if r["present"]),
            "n_unknown": sum(1 for r in extractions if r["present"] is None),
            "presence_check": state.get("presence_check") or {},
            "risk": state["risk"],
            "redlines": state.get("redlines", []),
            "review_status": state.get("review_status", "no redlines"),
            "usage": usage.model_dump(),
            "estimated_cost_usd": round(settings.cost(usage.prompt_tokens, usage.output_tokens + usage.thoughts_tokens), 6),
            "timings": state.get("timings", []),
            "errors": state.get("errors", []),
        }
        return {"report": report}

    graph = StateGraph(ReviewState)
    graph.add_node("load_contract", load_contract)
    graph.add_node("retrieve_evidence", retrieve_evidence)
    graph.add_node("extract_clause", extract_clause)
    graph.add_node("extract_long_context", extract_long_context_node)
    graph.add_node("check_presence", check_presence_node)
    graph.add_node("assess_risk", assess_risk)
    graph.add_node("draft_redlines", draft_redlines)
    graph.add_node("human_review", human_review)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "load_contract")
    graph.add_conditional_edges("load_contract", route_mode, ["retrieve_evidence", "extract_long_context"])
    graph.add_conditional_edges("retrieve_evidence", fan_out, ["extract_clause"])
    graph.add_edge("extract_clause", "check_presence")
    graph.add_edge("extract_long_context", "check_presence")
    graph.add_edge("check_presence", "assess_risk")
    graph.add_conditional_edges("assess_risk", route_redlines, ["draft_redlines", "finalize"])
    graph.add_edge("draft_redlines", "human_review")
    graph.add_edge("human_review", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer, name="contract-review-agent")
