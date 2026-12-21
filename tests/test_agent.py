"""Risk playbook, redline drafting and the LangGraph agent, with a fake model client (no API)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from contract_review.agent.extraction import ContractExtraction
from contract_review.agent.graph import AgentDependencies, build_graph, merge_by_category
from contract_review.agent.presence import PresenceReview, check_presence
from contract_review.agent.settings import ClauseType, load_agent_settings, load_clause_types
from contract_review.generation.llm import FakeClient
from contract_review.generation.schemas import EvidenceChunk, GroundedAnswer
from contract_review.models import RetrievalHit
from contract_review.redlines.drafter import RedlineDraft, draft_redline
from contract_review.retrieval.service import SearchResult
from contract_review.risk.playbook import load_playbook, score_contract

ROOT = Path(__file__).resolve().parents[1]
DOC = "cuad-test-contract"
TEXTS = [
    "MASTER SERVICES AGREEMENT between Acme Corp and Beta LLC.",
    "12. LIABILITY. Supplier's liability for breach of Section 9 (Confidentiality) shall be unlimited.",
    "15. GOVERNING LAW. This Agreement is governed by the laws of the State of New York.",
    "20. NOTICES. Notices must be in writing.",
]


def _rows():
    rows, start = [], 0
    for i, text in enumerate(TEXTS):
        rows.append({"chunk_id": f"{DOC}#c{i:04d}", "document_id": DOC, "chunk_index": i, "text": text, "index_text": text, "char_start": start, "char_end": start + len(text),
                     "heading_path": None, "page_start": None, "page_end": None, "chunk_type": "clause", "document_title": "Test MSA", "token_count": 10})
        start += len(text) + 1
    return rows


class FakeStore:
    def __init__(self):
        self.rows = _rows()

    def resolve_document(self, reference):
        assert reference == DOC
        return DOC

    def document_chunks(self, document_id, limit=None):
        return list(self.rows)

    def get_chunks(self, ids):
        return {r["chunk_id"]: r for r in self.rows if r["chunk_id"] in set(ids)}


class FakeRetrieval:
    """Returns the chunk whose text shares the most words with the query, then the rest."""

    def __init__(self, store):
        self.store = store
        self.queries = []

    def search(self, method, query, top_k=None, document_ids=None, candidates=None):
        self.queries.append(query)
        words = set(query.lower().replace(".", " ").split())
        ranked = sorted(self.store.rows, key=lambda r: -len(words & set(r["text"].lower().replace(".", " ").split())))
        hits = [RetrievalHit(**{k: r[k] for k in ("chunk_id", "document_id", "chunk_index", "text", "index_text", "heading_path", "char_start", "char_end", "page_start", "page_end", "chunk_type")}, rerank_score=1.0 / (i + 1)) for i, r in enumerate(ranked[:top_k])]
        return SearchResult(method=method, query=query, hits=hits, seconds=0.0)


CLAUSES = [
    ClauseType("Uncapped Liability", "uncapped liability", "Is any party's liability uncapped?", "clause", "Uncapped Liability. liability unlimited"),
    ClauseType("Cap On Liability", "cap on liability", "Is liability capped?", "clause", "Cap On Liability. cap limit"),
    ClauseType("Governing Law", "governing law", "Which law governs?", "short", "Governing Law. governed laws state"),
]


def _label_of(user: str, text: str) -> str:
    import re

    for label, body in re.findall(r"^\[(E\d+)\][^\n]*\n([^\n]*)", user, flags=re.M):
        if text in body:
            return label
    raise AssertionError(f"{text!r} not shown to the model")


def answer(question: str, user: str) -> str:
    if "uncapped" in question.lower():
        quote = "Supplier's liability for breach of Section 9 (Confidentiality) shall be unlimited."
        return json.dumps({"answerability": "answered", "short_answer": "Yes", "answer": "Liability for confidentiality breaches is unlimited.",
                           "claims": [{"statement": "Confidentiality liability is unlimited.", "kind": "explicit", "citations": [{"evidence_id": _label_of(user, quote), "quote": quote}]}], "uncertainty": None})
    if "governs" in question.lower():
        quote = "governed by the laws of the State of New York"
        return json.dumps({"answerability": "answered", "short_answer": "New York", "answer": "New York law.",
                           "claims": [{"statement": "New York law governs.", "kind": "explicit", "citations": [{"evidence_id": _label_of(user, quote), "quote": quote}]}], "uncertainty": None})
    # "Is liability capped?": the model hallucinates a cap with a fabricated quote
    return json.dumps({"answerability": "answered", "short_answer": "Yes", "answer": "Liability is capped at fees paid.",
                       "claims": [{"statement": "Liability is capped.", "kind": "explicit", "citations": [{"evidence_id": "E1", "quote": "liability is capped at the fees paid in the prior 12 months"}]}], "uncertainty": None})


def presence_reply(user: str, absent: tuple[str, ...] = ()) -> str:
    import re

    findings = re.findall(r"^(\d+)\. Clause type: (.+)$", user, flags=re.M)
    return json.dumps({"verdicts": [{"finding": int(n), "category": c, "contains_clause": c not in absent, "reason": "r"} for n, c in findings]})


def fake_model(request):
    if request.response_schema is PresenceReview:
        return presence_reply(request.user)
    if request.response_schema is ContractExtraction and "failed the quotation check" in request.user:
        # long-context revision: the model cannot find a cap and withdraws it
        assert "Clause type: Cap On Liability" in request.user and "Uncapped Liability" not in request.user.split("failed the quotation check")[1]
        return json.dumps({"clauses": [{"category": "Cap On Liability", "present": False, "short_answer": None, "answer": "No cap.", "citations": []}]})
    if request.response_schema is RedlineDraft:
        if "Draft the amendment" in request.user:
            original = "shall be unlimited"
            return json.dumps({"evidence_id": _label_of(request.user, original), "original_text": original, "proposed_text": "shall not exceed the fees paid in the [12] months before the claim", "rationale": "Caps the exposure per the playbook."})
        return json.dumps({"evidence_id": None, "original_text": None, "proposed_text": "Each party's total liability is capped at the fees paid in the [12] months before the claim.", "rationale": "Adds the missing cap."})
    if request.response_schema is ContractExtraction:
        return json.dumps({"clauses": [
            {"category": "Uncapped Liability", "present": True, "short_answer": "Yes", "answer": "Unlimited for confidentiality.", "citations": [{"evidence_id": "E2", "quote": "shall be unlimited"}]},
            {"category": "Cap On Liability", "present": True, "short_answer": "Yes", "answer": "Capped.", "citations": [{"evidence_id": "E2", "quote": "liability is capped at twelve months of fees"}]},
            {"category": "Governing Law", "present": True, "short_answer": "New York", "answer": "New York.", "citations": [{"evidence_id": "E3", "quote": "laws of the State of New York"}]},
        ]})
    question = request.user.split("Question:")[-1].split("\n")[0] if "Question:" in request.user else request.user
    for clause in CLAUSES:
        if clause.question in request.user:
            question = clause.question
    if "previous answer" in request.user.lower() or "problems" in request.user.lower():
        # revision after the verifier flagged the fabricated quote: the model now abstains
        if "capped" in question.lower() and "uncapped" not in question.lower():
            return json.dumps({"answerability": "insufficient_evidence", "short_answer": None, "answer": "The excerpts do not show a cap.", "claims": [], "uncertainty": None})
    return answer(question, request.user)


def _deps(client, mode="rag"):
    settings = load_agent_settings(ROOT, mode=mode)
    settings.max_concurrency = 2
    playbook = load_playbook(ROOT / "config/playbook.toml", {c.category for c in load_clause_types(ROOT / "config/clause_types.json")})
    store = FakeStore()
    return AgentDependencies(settings, client, CLAUSES, playbook, retrieval_service=FakeRetrieval(store), store=store)


# --------------------------------------------------------------------------- playbook
def test_playbook_scoring_present_absent_and_mitigation():
    playbook = load_playbook(ROOT / "config/playbook.toml")
    report = score_contract(playbook, {"Uncapped Liability": True, "Cap On Liability": False, "Non-Compete": True, "Competitive Restriction Exception": True, "Governing Law": True})
    fired = {f.rule_id: f for f in report.findings}
    assert {"uncapped-liability", "no-liability-cap", "non-compete"} <= fired.keys()
    assert "no-governing-law" not in fired
    assert fired["non-compete"].severity == "medium" and fired["non-compete"].base_severity == "high"
    assert fired["non-compete"].mitigated_by == ["Competitive Restriction Exception"]
    expected = 100 * (3 + 3 + 2) / playbook.max_weight
    assert report.score == round(expected, 1)
    assert "Exclusivity" in report.unknown_categories  # not extracted -> never fires


def test_playbook_rejects_bad_rules(tmp_path):
    bad = tmp_path / "p.toml"
    bad.write_text('[severity_weights]\nlow=1\nmedium=2\nhigh=3\n[[rules]]\nid="x"\ncategory="Insurance"\ntrigger="present"\nseverity="high"\nredline="insert"\nissue="i"\nposition="p"\n')
    with pytest.raises(ValueError, match="insert"):
        load_playbook(bad)
    bad.write_text('[severity_weights]\nlow=1\nmedium=2\nhigh=3\n[[rules]]\nid="x"\ncategory="Nope"\ntrigger="present"\nseverity="high"\nissue="i"\nposition="p"\n')
    with pytest.raises(ValueError, match="unknown clause type"):
        load_playbook(bad, {"Insurance"})


def test_all_playbook_categories_are_cuad_clause_types():
    types = {c.category for c in load_clause_types(ROOT / "config/clause_types.json")}
    assert len(types) == 41
    load_playbook(ROOT / "config/playbook.toml", types)


# --------------------------------------------------------------------------- redlines
def _chunks():
    return [EvidenceChunk.from_row(r) for r in _rows()]


def test_amend_redline_revises_until_the_original_text_is_verified():
    finding = {"rule_id": "uncapped-liability", "category": "Uncapped Liability", "severity": "high", "issue": "i", "position": "p", "redline": "amend"}
    replies = [
        json.dumps({"evidence_id": "E2", "original_text": "liability shall be limitless", "proposed_text": "capped", "rationale": "r"}),
        json.dumps({"evidence_id": "E2", "original_text": "shall be unlimited", "proposed_text": "shall be capped", "rationale": "r"}),
    ]
    client = FakeClient(replies)
    from contract_review.generation.settings import load_generation_settings

    llm = load_generation_settings(root=ROOT).llm
    record = draft_redline(client, llm, finding, _chunks())
    assert record["attempts"] == 2 and record["quote_status"] == "exact"
    assert record["original_text"] == "shall be unlimited" and record["doc_start"] is not None
    assert "not found" in client.requests[1].user and record["status"] == "pending"


def test_insert_redline_needs_no_quote():
    finding = {"rule_id": "no-liability-cap", "category": "Cap On Liability", "severity": "high", "issue": "i", "position": "p", "redline": "insert"}
    client = FakeClient([json.dumps({"evidence_id": None, "original_text": None, "proposed_text": "New cap clause.", "rationale": "r"})])
    from contract_review.generation.settings import load_generation_settings

    record = draft_redline(client, load_generation_settings(root=ROOT).llm, finding)
    assert record["kind"] == "insert" and record["proposed_text"] == "New cap clause." and record["quote_status"] is None


# --------------------------------------------------------------------------- graph
def test_rag_agent_interrupts_for_lawyer_and_resumes_with_decisions():
    client = FakeClient([fake_model] * 50)
    graph = build_graph(_deps(client), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t1"}}
    first = graph.invoke({"document_id": DOC, "review_mode": "lawyer"}, config)
    assert "__interrupt__" in first
    pending = first["__interrupt__"][0].value
    ids = {r["redline_id"] for r in pending["redlines"]}
    assert ids == {"R-uncapped-liability", "R-no-liability-cap"}
    state = graph.get_state(config).values
    by_cat = {r["category"]: r for r in state["extractions"]}
    # the fabricated cap quote: raw answer said present, verifier + reflection removed it
    assert by_cat["Cap On Liability"]["raw_present"] is True and by_cat["Cap On Liability"]["present"] is False
    assert by_cat["Cap On Liability"]["revised"] is True
    assert by_cat["Uncapped Liability"]["present"] is True and by_cat["Governing Law"]["present"] is True

    final = graph.invoke(Command(resume={"R-uncapped-liability": {"decision": "edit", "text": "shall not exceed [USD 1m]"}, "R-no-liability-cap": {"decision": "reject"}}), config)
    report = final["report"]
    status = {r["redline_id"]: r["status"] for r in report["redlines"]}
    assert status == {"R-uncapped-liability": "approved with edits", "R-no-liability-cap": "rejected"}
    amend = next(r for r in report["redlines"] if r["kind"] == "amend")
    assert amend["quote_status"] == "exact" and amend["final_text"] == "shall not exceed [USD 1m]"
    assert report["risk"]["band"] in ("low", "medium", "high") and report["n_present"] == 2
    assert report["usage"]["calls"] > 0 and report["estimated_cost_usd"] > 0


def test_auto_review_mode_does_not_interrupt():
    client = FakeClient([fake_model] * 50)
    graph = build_graph(_deps(client))
    out = graph.invoke({"document_id": DOC, "review_mode": "auto"})
    assert "__interrupt__" not in out
    assert all(r["status"] == "pending" for r in out["report"]["redlines"])


def test_bad_lawyer_decision_is_rejected():
    client = FakeClient([fake_model] * 50)
    graph = build_graph(_deps(client), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t2"}}
    graph.invoke({"document_id": DOC, "review_mode": "lawyer"}, config)
    with pytest.raises(ValueError, match="edit needs"):
        graph.invoke(Command(resume={"R-uncapped-liability": {"decision": "edit"}}), config)


def test_long_context_mode_one_call_and_verifies_quotes():
    client = FakeClient([fake_model] * 10)
    graph = build_graph(_deps(client, mode="long_context"))
    out = graph.invoke({"document_id": DOC, "review_mode": "auto"})
    by_cat = {c["category"]: c for c in out["report"]["clauses"]}
    assert by_cat["Uncapped Liability"]["present"] is True
    assert by_cat["Cap On Liability"]["raw_present"] is True and by_cat["Cap On Liability"]["present"] is False  # fabricated quote removed
    assert by_cat["Governing Law"]["present"] is True
    assert by_cat["Cap On Liability"]["revised"] is True and by_cat["Governing Law"]["revised"] is False
    extraction_calls = [r for r in client.requests if r.response_schema is ContractExtraction]
    assert len(extraction_calls) == 2 and "[E4]" in extraction_calls[0].user  # whole contract, then one revision
    assert "[E4]" in extraction_calls[1].user and "Problems:" in extraction_calls[1].user
    assert out["long_context"]["revision"]["clauses"] == ["Cap On Liability"]


def test_grounded_answer_schema_unchanged():
    assert set(GroundedAnswer.model_fields) == {"answerability", "short_answer", "answer", "claims", "uncertainty"}


def test_judge_reads_chunk_text_before_the_thread_pool(tmp_path, monkeypatch):
    """The chunk store's connection is not thread-safe: the agent judge must read chunk text on the calling thread."""
    import threading
    from types import SimpleNamespace

    import contract_review.evaluation.generation.judge as judge_module
    from contract_review.agent.evaluate import judge_agent_run

    output = {"answerability": "answered", "short_answer": None, "claims": [{"text": "Liability is unlimited.", "citations": [{"evidence_id": "E1", "quote": "shall be unlimited"}]}]}
    extraction = {"category": "Uncapped Liability", "question": "Is liability uncapped?", "present": True, "final_output": output, "labels": {"E1": f"{DOC}#c0001"}}
    (tmp_path / "rag").mkdir()
    (tmp_path / "rag" / f"{DOC}.json").write_text(json.dumps({"document_id": DOC, "extractions": [extraction]}))

    main = threading.current_thread()
    reads = []

    def chunk_text(ids):
        reads.append(threading.current_thread() is main)
        return {cid: TEXTS[1] for cid in ids}

    seen = {}

    def fake_judge(client, settings, question, answer, labels, texts, reference):
        seen.update(texts)
        return {"grounding": {"claims": []}, "correctness": None, "errors": []}

    monkeypatch.setattr(judge_module, "judge_example", fake_judge)
    gold = {(DOC, "Uncapped Liability"): SimpleNamespace(spans=[])}
    settings = SimpleNamespace(fingerprint=lambda: "fake-judge")
    out = judge_agent_run(tmp_path, "rag", None, settings, gold, chunk_text, max_workers=2, progress=lambda _: None)

    assert reads == [True]
    assert seen == {f"{DOC}#c0001": TEXTS[1]}
    assert len(out.read_text().splitlines()) == 1


# --------------------------------------------------------------------------- presence check
def _present_record(category, answer, quote):
    return {"category": category, "present": True, "answer": answer, "citations": [{"quote": quote, "status": "exact"}]}


def test_presence_check_withdraws_a_clause_whose_quote_excludes_it():
    records = [
        _present_record("Uncapped Liability", "No, liability is not uncapped.", "Supplier's liability shall not be unlimited"),
        _present_record("Governing Law", "New York law.", "governed by the laws of the State of New York"),
        {"category": "Cap On Liability", "present": False, "answer": "Not found.", "citations": []},
    ]
    client = FakeClient([lambda request: presence_reply(request.user, absent=("Uncapped Liability",))])
    from contract_review.generation.settings import load_generation_settings

    out, info = check_presence(client, load_generation_settings(root=ROOT).llm, {c.category: c for c in CLAUSES}, records)
    by_cat = {r["category"]: r for r in out}
    assert by_cat["Uncapped Liability"]["present"] is False and by_cat["Uncapped Liability"]["present_before_check"] is True
    assert by_cat["Uncapped Liability"]["presence_check"]["verdict"] == "absent"
    assert by_cat["Governing Law"]["present"] is True and by_cat["Governing Law"]["presence_check"]["verdict"] == "present"
    assert by_cat["Cap On Liability"]["presence_check"] is None  # absent clauses are not sent
    assert info["checked"] == 2 and info["withdrawn"] == ["Uncapped Liability"]
    user = client.requests[0].user
    assert "Definition: uncapped liability" in user and "Cap On Liability" not in user
    assert records[0]["present"] is True  # inputs are not mutated


def test_presence_check_failure_keeps_the_extraction():
    records = [_present_record("Governing Law", "New York law.", "laws of the State of New York")]
    client = FakeClient(["not json"])
    from contract_review.generation.settings import load_generation_settings

    out, info = check_presence(client, load_generation_settings(root=ROOT).llm, {c.category: c for c in CLAUSES}, records)
    assert out[0]["present"] is True and info["error"].startswith("invalid JSON")


def test_agent_presence_check_changes_risk_and_redlines():
    def model(request):
        if request.response_schema is PresenceReview:
            return presence_reply(request.user, absent=("Uncapped Liability",))
        return fake_model(request)

    client = FakeClient([model] * 50)
    graph = build_graph(_deps(client))
    out = graph.invoke({"document_id": DOC, "review_mode": "auto"})
    by_cat = {c["category"]: c for c in out["report"]["clauses"]}
    assert by_cat["Uncapped Liability"]["present"] is False and by_cat["Uncapped Liability"]["present_before_check"] is True
    assert {r["redline_id"] for r in out["report"]["redlines"]} == {"R-no-liability-cap"}  # uncapped-liability no longer fires
    assert out["report"]["presence_check"]["withdrawn"] == ["Uncapped Liability"]
    assert len(out["extractions"]) == len(CLAUSES)  # records were replaced, not duplicated


def test_merge_by_category_replaces_records():
    left = [{"category": "A", "present": True}, {"category": "B", "present": True}]
    merged = merge_by_category(left, [{"category": "A", "present": False}])
    assert {r["category"]: r["present"] for r in merged} == {"A": False, "B": True}


def test_tracing_outputs_tolerates_a_failed_call():
    from contract_review.tracing import _outputs

    assert _outputs(None) == {}
