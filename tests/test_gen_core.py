"""Phase 1.3 core components: schemas, context, prompts, parsing, verification, settings, LLM client."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from contract_review.generation.context import ContextSettings, prepare_context
from contract_review.generation.llm import CachedClient, FakeClient, GeminiClient, LLMError, LLMRequest, QuotaExhaustedError, RateLimiter
from contract_review.generation.parsing import parse_answer
from contract_review.generation.prompts import PROMPTS, build_user, get_prompt, system_text
from contract_review.generation.schemas import EvidenceChunk, GeneratorInput, GroundedAnswer
from contract_review.generation.settings import MAX_REVISIONS_LIMIT, load_generation_settings
from contract_review.generation.verification import enforce, locate_quote, verify
from contract_review.models import RetrievalHit

GOV = "13.2  This Agreement shall be governed by\nthe laws of the State of New York, without regard to conflict of laws. Licensee’s rights end upon termination."
TERM = "Either party may terminate this Agreement on thirty (30) days' prior written notice."


def chunk(cid: str, text: str, start: int = 0, heading: str | None = None, page: int | None = None, doc: str = "d") -> EvidenceChunk:
    return EvidenceChunk(chunk_id=cid, document_id=doc, text=text, char_start=start, char_end=start + len(text), heading_path=heading, page_start=page, page_end=page, document_title="ACME_Co_10-K_License Agreement")


def answer(*claims, answerability="answered", short="New York") -> dict:
    return {"answerability": answerability, "short_answer": short, "answer": "x", "claims": list(claims), "uncertainty": None}


def claim(evidence_id: str, quote: str, statement: str = "s") -> dict:
    return {"statement": statement, "kind": "explicit", "citations": [{"evidence_id": evidence_id, "quote": quote}]}


# ------------------------------------------------------------------ schemas
def test_answered_requires_claims_and_citations():
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(answer())
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(answer({"statement": "s", "kind": "explicit", "citations": []}))
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate(answer(claim("E1", "   ")))
    ok = GroundedAnswer.model_validate(answer(answerability="insufficient_evidence", short=None))
    assert ok.claims == []


def test_evidence_from_hit_drops_scores_and_input_has_no_reference_fields():
    hit = RetrievalHit(chunk_id="d#c1", document_id="d", chunk_index=1, text="T", index_text="H\nT", heading_path="1 X", char_start=5, char_end=6, page_start=1, page_end=1, chunk_type="clause", rerank_score=3.2, bm25_score=9.0)
    ev = EvidenceChunk.from_hit(hit)
    assert ev.text == "T" and "score" not in json.dumps(ev.model_dump())
    assert set(GeneratorInput.model_fields) == {"question", "evidence", "request_id"}


# ------------------------------------------------------------------ context
def test_context_labels_dedupe_order_and_headers():
    a, b = chunk("d#c2", TERM, 500, "5 TERM > 5.2 Termination", 3), chunk("d#c1", GOV, 100, "13 MISC", 9)
    prepared = prepare_context([a, b, a], ContextSettings())
    assert prepared.labels == {"E1": "d#c2", "E2": "d#c1"} and prepared.duplicates_removed == ["d#c2"]
    assert "[E1] | Section: 5 TERM > 5.2 Termination | Page: 3" in prepared.block
    assert "License Agreement" not in prepared.block  # document title off by default (leaks Document Name)
    doc_order = prepare_context([a, b], ContextSettings(order="document", include_headings=False, include_pages=False))
    assert list(doc_order.labels.values()) == ["d#c1", "d#c2"] and "Section:" not in doc_order.block


def test_context_budget_drops_whole_chunks_from_the_end():
    chunks = [chunk(f"d#c{i}", "word " * 200, i * 2000) for i in range(4)]  # ~250 tokens each
    prepared = prepare_context(chunks, ContextSettings(max_context_tokens=600))
    assert list(prepared.labels.values()) == ["d#c0", "d#c1"] and prepared.dropped == ["d#c2", "d#c3"]
    for label, ev in prepared.chunks.items():
        assert ev.text in prepared.block or ev.text.strip() in prepared.block  # never cut mid-chunk
    alone = prepare_context(chunks[:1], ContextSettings(max_context_tokens=10))
    assert alone.labels == {"E1": "d#c0"} and not alone.dropped  # first chunk always kept whole


def test_context_overlap_removal_keeps_ids_and_original_text():
    first = chunk("d#c1", "Alpha beta gamma delta.", 0)
    second = chunk("d#c2", "gamma delta. Epsilon zeta.", 11)
    prepared = prepare_context([first, second], ContextSettings(remove_overlap=True))
    assert prepared.shown_text["E2"] == " Epsilon zeta." and prepared.overlap_chars_removed == 12
    assert prepared.chunks["E2"].text == second.text  # verification still uses the full original text


# ------------------------------------------------------------------ prompts
def test_prompts_are_versioned_and_built_correctly():
    assert set(PROMPTS) == {"v1-baseline", "v2-grounded"}
    with pytest.raises(ValueError):
        get_prompt("v9")
    v2 = get_prompt("v2-grounded")
    assert v2.sha256 == get_prompt("v2-grounded").sha256 != get_prompt("v1-baseline").sha256
    assert "ONLY the numbered contract excerpts" in v2.system and "insufficient_evidence" in v2.system
    assert "Return only a JSON object" in system_text(v2, "prompt") and "Return only" not in system_text(v2, "schema")
    user = build_user(v2, "  Which law governs? ", "[E1]\ntext", 1)
    assert user.startswith("Question: Which law governs?") and "Contract excerpts (1):\n[E1]\ntext" in user


# ------------------------------------------------------------------ parsing
@pytest.mark.parametrize(
    "text,kind",
    [
        (None, "empty_response"),
        ("I cannot answer.", "no_json"),
        ('{"answerability": "answered", "short_answer": "x", "answer": "y", "claims": [', "invalid_json"),
        ('{"answerability": "maybe", "short_answer": null, "answer": "y", "claims": [], "uncertainty": null}', "schema_error"),
        ('{"answerability": "answered", "short_answer": "x", "answer": "y", "claims": [], "uncertainty": null}', "schema_error"),
    ],
)
def test_parse_errors_are_classified(text, kind):
    result = parse_answer(text)
    assert result.output is None and result.error_kind == kind


def test_parse_accepts_fenced_and_wrapped_json():
    body = json.dumps(answer(claim("E1", "New York")))
    assert parse_answer(f"Here you go:\n```json\n{body}\n```").output is not None
    assert parse_answer(f"Answer: {body} Thanks").output.short_answer == "New York"


# ------------------------------------------------------------------ verification
CHUNKS = {"E1": chunk("d#c1", GOV, 100), "E2": chunk("d#c2", TERM, 500)}


@pytest.mark.parametrize(
    "label,quote,status",
    [
        ("E1", "governed by\nthe laws of the State of New York", "exact"),
        ("E1", "governed by the laws of the State of New York", "whitespace"),
        ("E1", "“Licensee's rights end upon termination.”", "typography"),
        ("E1", "thirty (30) days' prior written notice", "wrong_chunk"),
        ("E1", "This Agreement shall be governed by ... without regard to conflict of laws", "elided"),
        ("E1", "governed by the laws of the State of Delaware", "altered"),
        ("E1", "The licensor may audit the books once a year", "fabricated"),
        ("E7", "anything", "invalid_evidence_id"),
    ],
)
def test_quote_tiers(label, quote, status):
    report = verify(GroundedAnswer.model_validate(answer(claim(label, quote))), CHUNKS)
    assert report.checks[0].status == status
    assert report.passed == (status in ("exact", "whitespace", "typography"))


def test_verified_quote_maps_to_document_offsets():
    check = verify(GroundedAnswer.model_validate(answer(claim("E1", "State of New York"))), CHUNKS).checks[0]
    assert GOV[check.doc_start - 100 : check.doc_end - 100] == "State of New York"


def test_quotes_are_checked_against_original_text_not_index_text():
    ev = {"E1": chunk("d#c1", "Payment is due in 30 days.", 0)}
    # index_text would add the heading; a quote of the heading is not contract text in this chunk
    report = verify(GroundedAnswer.model_validate(answer(claim("E1", "ARTICLE 4 PAYMENT"))), ev)
    assert report.checks[0].status == "fabricated"


def test_locate_quote_returns_exact_source_span_for_normalised_match():
    tier, start, end = locate_quote("the laws  of the State", GOV)
    assert tier == "whitespace" and GOV[start:end] == "the laws of the State"


def test_enforce_canonicalises_repoints_removes_and_abstains():
    out = GroundedAnswer.model_validate(answer(
        claim("E1", "governed by the laws of the State of New York", "law"),
        claim("E1", "thirty (30) days' prior written notice", "notice"),
        claim("E1", "governed by Delaware law", "bad"),
    ))
    fixed, notes = enforce(out, verify(out, CHUNKS), CHUNKS)
    assert [c.statement for c in fixed.claims] == ["law", "notice"]
    assert fixed.claims[0].citations[0].quote == "governed by\nthe laws of the State of New York"
    assert fixed.claims[1].citations[0].evidence_id == "E2"
    assert verify(fixed, CHUNKS).passed and len(notes) == 4
    only_bad = GroundedAnswer.model_validate(answer(claim("E1", "governed by Delaware law")))
    abstained, _ = enforce(only_bad, verify(only_bad, CHUNKS), CHUNKS)
    assert abstained.answerability == "insufficient_evidence" and abstained.claims == []


# ------------------------------------------------------------------ settings
def test_settings_overrides_validation_and_fingerprint():
    base = load_generation_settings()
    assert base.generator.output_mode == "schema" and base.reflection.mode == "off"
    other = base.with_overrides({"llm": {"temperature": 0.0}})
    assert other.fingerprint() != base.fingerprint()
    assert base.with_overrides({"llm": {"max_concurrency": 9}}).fingerprint() == base.fingerprint()
    with pytest.raises(ValueError):
        base.with_overrides({"llm": {"tempreature": 0.1}})
    with pytest.raises(ValueError):
        base.with_overrides({"reflection": {"max_revisions": MAX_REVISIONS_LIMIT + 1}})
    with pytest.raises(ValueError):
        base.with_overrides({"generator": {"output_mode": "xml"}})
    assert "key" not in json.dumps(base.as_dict()).lower().replace("thinking", "")


# ------------------------------------------------------------------ LLM client
def test_cache_replays_with_original_latency_and_separates_requests(tmp_path):
    fake = FakeClient(["one", "two"])
    cached = CachedClient(fake, tmp_path)
    request = LLMRequest(model="m", system="s", user="u")
    first = cached.generate(request)
    again = cached.generate(request)
    assert again.cached and not first.cached and again.text == "one" and again.seconds == first.seconds
    assert cached.generate(LLMRequest(model="m", system="s", user="u", temperature=0.0)).text == "two"
    assert len(fake.requests) == 2 and cached.hits == 1


def test_rate_limiter_spaces_requests(monkeypatch):
    limiter = RateLimiter(per_minute=600)  # 0.1 s interval
    assert limiter.interval == pytest.approx(0.1)
    assert RateLimiter(0).interval == 0


class _Usage:
    prompt_token_count, candidates_token_count, thoughts_token_count, total_token_count = 10, 5, 2, 17


class _Response:
    usage_metadata = _Usage()
    candidates = []
    text = '{"ok": 1}'
    model_version = "fake-001"


def _gemini_with(monkeypatch, outcomes):
    from google.genai import errors

    client = GeminiClient(api_key="test-key-not-real", max_retries=3, sleep=lambda s: None)
    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, int):
            raise errors.APIError(outcome, {"error": {"code": outcome, "message": "quota PerDay exceeded" if outcome == 4290 else "busy", "status": "X"}})
        return outcome

    monkeypatch.setattr(client._client.models, "generate_content", fake_generate)
    return client, calls


def test_gemini_retries_rate_limits_then_succeeds(monkeypatch):
    client, calls = _gemini_with(monkeypatch, [429, 503, _Response()])
    response = client.generate(LLMRequest(model="m", system="s", user="u"))
    assert response.retries == 2 and response.text == '{"ok": 1}' and response.usage.thoughts_tokens == 2 and len(calls) == 3


def test_gemini_does_not_retry_client_errors_or_exhaust_retries(monkeypatch):
    client, calls = _gemini_with(monkeypatch, [400])
    with pytest.raises(LLMError):
        client.generate(LLMRequest(model="m", system="s", user="u"))
    assert len(calls) == 1
    client, calls = _gemini_with(monkeypatch, [503, 503, 503, _Response()])
    with pytest.raises(LLMError):
        client.generate(LLMRequest(model="m", system="s", user="u"))
    assert len(calls) == 3  # max_retries attempts, then stop


def test_gemini_daily_quota_is_not_retried(monkeypatch):
    from google.genai import errors

    client = GeminiClient(api_key="test-key-not-real", max_retries=5, sleep=lambda s: None)
    calls = []

    def fake_generate(**kwargs):
        calls.append(1)
        raise errors.APIError(429, {"error": {"code": 429, "message": "Quota exceeded for metric generate_content_free_tier_requests, limit: PerDay", "status": "RESOURCE_EXHAUSTED"}})

    monkeypatch.setattr(client._client.models, "generate_content", fake_generate)
    with pytest.raises(QuotaExhaustedError):
        client.generate(LLMRequest(model="m", system="s", user="u"))
    assert len(calls) == 1
