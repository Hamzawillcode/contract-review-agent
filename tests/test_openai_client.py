"""OpenAI provider: request mapping, usage mapping, retries and the no-credit stop (no network)."""

from __future__ import annotations

from types import SimpleNamespace

import httpx2
import openai
import pytest

from contract_review.agent.presence import PresenceReview
from contract_review.agent.settings import load_agent_settings
from contract_review.generation.llm import LLMError, LLMRequest, OpenAIClient, QuotaExhaustedError, build_client
from contract_review.generation.settings import LLMSettings, openai_api_key


def _completion(text='{"ok": 1}', finish="stop", prompt=100, completion=30, reasoning=10):
    usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning))
    choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)
    return SimpleNamespace(choices=[choice], usage=usage, model="gpt-test-2026")


def _status_error(status: int, body: dict, headers: dict | None = None):
    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx2.Response(status, request=request, headers=headers or {}, json=body)
    cls = openai.RateLimitError if status == 429 else openai.APIStatusError
    return cls(body.get("message", "error"), response=response, body=body)


def _client(outcomes, max_retries=3):
    calls, sleeps = [], []

    def create(**params):
        calls.append(params)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return OpenAIClient(api_key="test-key-not-real", max_retries=max_retries, sleep=sleeps.append, sdk_client=sdk), calls, sleeps


def test_request_mapping_for_non_reasoning_and_reasoning_models():
    plain = OpenAIClient.params(LLMRequest(model="gpt-4.1-mini", system="sys", user="usr", temperature=0.2, max_output_tokens=500,
                                           response_schema=PresenceReview, thinking_budget=0, seed=1234))
    assert plain["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    assert plain["max_completion_tokens"] == 500 and plain["temperature"] == 0.2 and plain["seed"] == 1234
    assert "reasoning_effort" not in plain  # thinking_budget is a Gemini setting and is ignored
    schema = plain["response_format"]["json_schema"]
    assert schema["strict"] is True and schema["name"] == "PresenceReview" and schema["schema"]["additionalProperties"] is False

    reasoning = OpenAIClient.params(LLMRequest(model="gpt-5.4-mini", system="s", user="u", thinking_level="LOW", seed=7))
    assert reasoning["reasoning_effort"] == "low" and "temperature" not in reasoning and "seed" not in reasoning
    assert "response_format" not in reasoning


def test_usage_splits_reasoning_tokens_and_finish_reason_uses_gemini_names():
    client, calls, _ = _client([_completion(finish="length", prompt=100, completion=30, reasoning=10)])
    response = client.generate(LLMRequest(model="m", system="s", user="u"))
    assert response.text == '{"ok": 1}' and response.model_version == "gpt-test-2026"
    assert (response.usage.prompt_tokens, response.usage.output_tokens, response.usage.thoughts_tokens) == (100, 20, 10)
    assert response.finish_reason == "MAX_TOKENS" and response.retries == 0 and len(calls) == 1


def test_rate_limits_and_server_errors_are_retried_using_retry_after():
    rate_limit = _status_error(429, {"message": "Rate limit reached for TPM", "type": "tokens", "code": "rate_limit_exceeded"}, {"retry-after": "7"})
    busy = _status_error(503, {"message": "overloaded", "type": "server_error", "code": None})
    client, calls, sleeps = _client([rate_limit, busy, _completion()])
    response = client.generate(LLMRequest(model="m", system="s", user="u"))
    assert response.retries == 2 and len(calls) == 3
    assert 7 <= sleeps[0] < 8  # the server's retry-after, plus up to 1 s of jitter


def test_no_credit_stops_at_once_and_client_errors_are_not_retried():
    # the body OpenAI returned on 2026-12-18 for an account with no credit
    no_credit = _status_error(429, {"message": "You have no credits remaining.", "type": "insufficient_quota", "param": None, "code": "credit_balance_exhausted"})
    client, calls, _ = _client([no_credit, _completion()])
    with pytest.raises(QuotaExhaustedError):
        client.generate(LLMRequest(model="m", system="s", user="u"))
    assert len(calls) == 1

    bad = _status_error(400, {"message": "Invalid schema", "type": "invalid_request_error", "code": None})
    client, calls, _ = _client([bad])
    with pytest.raises(LLMError):
        client.generate(LLMRequest(model="m", system="s", user="u"))
    assert len(calls) == 1


def test_connection_errors_retry_until_the_limit():
    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    errors = [openai.APIConnectionError(request=request) for _ in range(3)]
    client, calls, _ = _client(errors, max_retries=3)
    with pytest.raises(LLMError):
        client.generate(LLMRequest(model="m", system="s", user="u"))
    assert len(calls) == 3


def test_provider_setting_selects_the_openai_client(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPEN_AI_API_KEY", "test-key-not-real")  # the alternative spelling is accepted
    assert openai_api_key() == "test-key-not-real"
    client = build_client(LLMSettings(provider="openai", model="gpt-4.1-mini"), tmp_path, use_cache=False)
    assert isinstance(client, OpenAIClient)
    with pytest.raises(ValueError):
        LLMSettings(provider="anthropic-typo")


def test_agent_prices_the_run_model_and_applies_llm_overrides():
    gemini = load_agent_settings()
    openai_run = load_agent_settings(llm_overrides={"provider": "openai", "model": "gpt-4.1-mini"})
    assert openai_run.generation.llm.provider == "openai" and openai_run.generation.llm.model == "gpt-4.1-mini"
    assert openai_run.generation.fingerprint() != gemini.generation.fingerprint()
    assert openai_run.generation.generator == gemini.generation.generator  # the agent's [generation] overrides still apply
    # 1M input + 1M output tokens at each model's list price
    assert gemini.cost(1_000_000, 1_000_000) == pytest.approx(0.30 + 2.50)
    assert openai_run.cost(1_000_000, 1_000_000) == pytest.approx(0.40 + 1.60)
    assert gemini.cost(1_000_000, 0, model="gpt-5.4-mini") == pytest.approx(0.75)
    assert gemini.cost(1_000_000, 0, model="unknown-model") == pytest.approx(0.30)  # falls back to [pricing]


def test_usage_records_retries_wait_and_call_time_and_sums_them():
    from contract_review.generation.llm import LLMResponse

    rate_limit = _status_error(429, {"message": "Rate limit", "type": "requests", "code": "rate_limit_exceeded"}, {"retry-after": "2"})
    client, _, _ = _client([rate_limit, _completion()])
    usage = client.generate(LLMRequest(model="m", system="s", user="u")).usage
    assert usage.retries == 1 and 2 <= usage.retry_wait_seconds < 3 and usage.api_seconds >= 0
    total = usage.add(usage)
    assert total.retries == 2 and total.retry_wait_seconds == pytest.approx(2 * usage.retry_wait_seconds, abs=0.01) and total.calls == 2
    # a reply cached before usage carried timing: the timing comes from the stored reply record
    old = {"text": "{}", "usage": {"prompt_tokens": 5, "output_tokens": 1, "calls": 1}, "seconds": 14.5, "retries": 5, "retry_wait_seconds": 100.2}
    replayed = LLMResponse.from_json(old).usage
    assert (replayed.retries, replayed.retry_wait_seconds, replayed.api_seconds) == (5, 100.2, 14.5)
