"""LLM invocation: one request type, one response type, four clients.

    LLMRequest   everything that determines a model reply (model, prompts, sampling, schema)
    LLMResponse  the reply text, token usage, wall time, finish reason, retry count
    GeminiClient the default client (google-genai SDK, Gemini Developer API)
    OpenAIClient the alternative provider (openai SDK, Chat Completions), llm.provider = "openai"
    CachedClient wraps any client; replays a stored reply for an identical request
    FakeClient   scripted replies for tests (no network)

Error handling (GeminiClient):
  * 429 (rate limit), 408 and 5xx are retried with exponential backoff plus jitter, using the
    server's suggested delay when the error carries one. Network errors are retried too.
  * A 429 that says a per-DAY quota is exhausted is not retried (waiting minutes cannot help):
    QuotaExhaustedError is raised so a run stops cleanly instead of burning retries.
  * Other 4xx errors (bad request, permission, unknown model) raise LLMError at once.
  * The SDK's own retry is switched off (attempts=1) so every retry is visible here and the
    latency we record is the successful call only (retry waits are recorded separately).
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from contract_review.generation.schemas import LLMUsage

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 529}


class LLMError(RuntimeError):
    """A model call failed in a way retrying will not fix."""


class QuotaExhaustedError(LLMError):
    """The API reported an exhausted (daily) quota."""


@dataclass(frozen=True)
class LLMRequest:
    model: str
    system: str
    user: str
    temperature: float = 0.2
    max_output_tokens: int = 2048
    response_schema: type[BaseModel] | None = None  # constrained JSON decoding when set
    thinking_budget: int | None = None
    thinking_level: str = ""
    seed: int | None = None

    def cache_key(self) -> str:
        payload = {
            "model": self.model,
            "system": self.system,
            "user": self.user,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "schema": self.response_schema.model_json_schema() if self.response_schema else None,
            "thinking_budget": self.thinking_budget,
            "thinking_level": self.thinking_level,
            "seed": self.seed,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass
class LLMResponse:
    text: str | None
    usage: LLMUsage
    seconds: float  # wall time of the successful call only
    finish_reason: str | None = None
    model_version: str | None = None
    cached: bool = False
    retries: int = 0
    retry_wait_seconds: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "usage": self.usage.model_dump(),
            "seconds": self.seconds,
            "finish_reason": self.finish_reason,
            "model_version": self.model_version,
            "retries": self.retries,
            "retry_wait_seconds": self.retry_wait_seconds,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any], cached: bool = True) -> "LLMResponse":
        usage = dict(data.get("usage", {}))
        if "api_seconds" not in usage:  # stored before usage carried call timing: take it from the reply record
            usage.update(retries=data.get("retries", 0), retry_wait_seconds=data.get("retry_wait_seconds", 0.0), api_seconds=data.get("seconds", 0.0))
        return cls(
            text=data.get("text"),
            usage=LLMUsage(**usage),
            seconds=data.get("seconds", 0.0),
            finish_reason=data.get("finish_reason"),
            model_version=data.get("model_version"),
            cached=cached,
            retries=data.get("retries", 0),
            retry_wait_seconds=data.get("retry_wait_seconds", 0.0),
        )


class LLMClient(Protocol):
    def generate(self, request: LLMRequest) -> LLMResponse: ...


# --------------------------------------------------------------------------- rate limiting
class RateLimiter:
    """At most `per_minute` request starts per minute across threads (0 = unlimited)."""

    def __init__(self, per_minute: int) -> None:
        self.interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            time.sleep(start - now)


def _retry_delay_from_error(error: Any) -> float | None:
    """The server's suggested delay ("retryDelay": "23s") if the error JSON carries one."""
    details = getattr(error, "details", None) or {}
    try:
        for item in details.get("error", {}).get("details", []):
            delay = item.get("retryDelay")
            if isinstance(delay, str) and delay.endswith("s"):
                return float(delay[:-1])
    except (AttributeError, ValueError, TypeError):
        return None
    return None


def _is_daily_quota(error: Any) -> bool:
    text = json.dumps(getattr(error, "details", None) or {}, default=str) + str(error)
    return "PerDay" in text or "per day" in text.lower()


# --------------------------------------------------------------------------- Gemini
class GeminiClient:
    def __init__(
        self,
        api_key: str,
        timeout_seconds: float = 120,
        max_retries: int = 6,
        requests_per_minute: int = 0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(timeout_seconds * 1000),  # milliseconds
                retry_options=types.HttpRetryOptions(attempts=1),  # retries are handled below
            ),
        )
        self.max_retries = max_retries
        self.limiter = RateLimiter(requests_per_minute)
        self._sleep = sleep

    def _config(self, request: LLMRequest):
        types = self._types
        thinking = None
        if request.thinking_level:
            thinking = types.ThinkingConfig(thinking_level=request.thinking_level.upper())
        elif request.thinking_budget is not None:
            thinking = types.ThinkingConfig(thinking_budget=request.thinking_budget)
        return types.GenerateContentConfig(
            system_instruction=request.system,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            seed=request.seed,
            response_mime_type="application/json" if request.response_schema else None,
            response_schema=request.response_schema,
            thinking_config=thinking,
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        from google.genai import errors

        config = self._config(request)
        retries = 0
        waited = 0.0
        while True:
            self.limiter.wait()
            started = time.perf_counter()
            try:
                response = self._client.models.generate_content(model=request.model, contents=request.user, config=config)
                seconds = time.perf_counter() - started
                break
            except errors.APIError as error:
                code = getattr(error, "code", None)
                if code == 429 and _is_daily_quota(error):
                    raise QuotaExhaustedError(f"quota exhausted (HTTP 429): {str(error)[:300]}") from error
                if code not in RETRYABLE_STATUS or retries + 1 >= self.max_retries:
                    raise LLMError(f"Gemini API error {code}: {str(error)[:300]}") from error
                delay = _retry_delay_from_error(error) or min(60.0, 2.0 * 2**retries)
            except Exception as error:  # network-level failures (timeouts, connection resets)
                if retries + 1 >= self.max_retries or not _is_network_error(error):
                    raise LLMError(f"request failed: {type(error).__name__}: {str(error)[:200]}") from error
                delay = min(60.0, 2.0 * 2**retries)
            delay += random.uniform(0, 1.0)
            retries += 1
            waited += delay
            self._sleep(delay)

        usage = response.usage_metadata
        prompt_tokens = (usage.prompt_token_count or 0) if usage else 0
        output_tokens = (usage.candidates_token_count or 0) if usage else 0
        thoughts = (usage.thoughts_token_count or 0) if usage else 0
        total = (usage.total_token_count or 0) if usage else 0
        finish = None
        if response.candidates:
            reason = response.candidates[0].finish_reason
            finish = getattr(reason, "value", None) or (str(reason) if reason else None)
        try:
            text = response.text
        except (ValueError, AttributeError):
            text = None
        return LLMResponse(
            text=text,
            usage=LLMUsage(prompt_tokens=prompt_tokens, output_tokens=output_tokens, thoughts_tokens=thoughts, total_tokens=total, calls=1,
                           retries=retries, retry_wait_seconds=round(waited, 3), api_seconds=round(seconds, 3)),
            seconds=seconds,
            finish_reason=finish,
            model_version=getattr(response, "model_version", None),
            retries=retries,
            retry_wait_seconds=round(waited, 3),
        )

    def list_models(self) -> list[dict[str, Any]]:
        out = []
        for model in self._client.models.list():
            out.append(
                {
                    "name": model.name,
                    "display_name": getattr(model, "display_name", None),
                    "input_token_limit": getattr(model, "input_token_limit", None),
                    "output_token_limit": getattr(model, "output_token_limit", None),
                    "actions": list(getattr(model, "supported_actions", None) or []),
                    "thinking": getattr(model, "thinking", None),
                }
            )
        return out


# --------------------------------------------------------------------------- OpenAI
# OpenAI finish reasons, renamed to the Gemini names the rest of the code records.
_OPENAI_FINISH = {"stop": "STOP", "length": "MAX_TOKENS", "content_filter": "SAFETY", "tool_calls": "TOOL_CALLS"}


class OpenAIClient:
    """OpenAI Chat Completions API (openai SDK), with the same contract as GeminiClient.

    Request mapping:
      * system / user           -> a system message and a user message
      * max_output_tokens       -> max_completion_tokens (includes reasoning tokens)
      * response_schema         -> response_format json_schema, strict (constrained decoding);
                                   the Pydantic schema is made strict by the SDK's own converter
      * thinking_level          -> reasoning_effort (reasoning models only, e.g. "low", "medium");
                                   reasoning models take no temperature or seed, so they are not sent
      * temperature / seed      -> sent when thinking_level is empty (non-reasoning models)
      * thinking_budget         -> ignored (a Gemini setting; OpenAI has no token budget for reasoning)

    Errors: 429 rate limits, 408, 409 and 5xx are retried with backoff (the server's retry-after
    header when present); a 429 with code "insufficient_quota" (no credit) raises
    QuotaExhaustedError; other 4xx raise LLMError. The SDK's own retries are off (max_retries=0).
    """

    def __init__(
        self,
        api_key: str,
        timeout_seconds: float = 120,
        max_retries: int = 6,
        requests_per_minute: int = 0,
        sleep: Callable[[float], None] = time.sleep,
        sdk_client: Any = None,
    ) -> None:
        if sdk_client is None:
            import openai

            sdk_client = openai.OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)
        self._client = sdk_client
        self.max_retries = max_retries
        self.limiter = RateLimiter(requests_per_minute)
        self._sleep = sleep

    @staticmethod
    def params(request: LLMRequest) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": request.model,
            "messages": [{"role": "system", "content": request.system}, {"role": "user", "content": request.user}],
            "max_completion_tokens": request.max_output_tokens,
        }
        if request.thinking_level:
            params["reasoning_effort"] = request.thinking_level.lower()
        else:
            params["temperature"] = request.temperature
            if request.seed is not None:
                params["seed"] = request.seed
        if request.response_schema is not None:
            from openai.lib._pydantic import to_strict_json_schema

            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": request.response_schema.__name__, "schema": to_strict_json_schema(request.response_schema), "strict": True},
            }
        return params

    def generate(self, request: LLMRequest) -> LLMResponse:
        import openai

        params = self.params(request)
        retries = 0
        waited = 0.0
        while True:
            self.limiter.wait()
            started = time.perf_counter()
            try:
                response = self._client.chat.completions.create(**params)
                seconds = time.perf_counter() - started
                break
            except openai.APIStatusError as error:
                code = error.status_code
                if code == 429 and _openai_no_credit(error):
                    raise QuotaExhaustedError(f"OpenAI quota exhausted (HTTP 429, no credit): {str(error)[:300]}") from error
                if code not in RETRYABLE_STATUS | {409} or retries + 1 >= self.max_retries:
                    raise LLMError(f"OpenAI API error {code}: {str(error)[:300]}") from error
                delay = _retry_after(error) or min(60.0, 2.0 * 2**retries)
            except openai.APIConnectionError as error:  # includes APITimeoutError
                if retries + 1 >= self.max_retries:
                    raise LLMError(f"request failed: {type(error).__name__}: {str(error)[:200]}") from error
                delay = min(60.0, 2.0 * 2**retries)
            delay += random.uniform(0, 1.0)
            retries += 1
            waited += delay
            self._sleep(delay)

        choice = response.choices[0] if response.choices else None
        text = choice.message.content if choice is not None else None
        usage = response.usage
        prompt_tokens = (usage.prompt_tokens or 0) if usage else 0
        completion = (usage.completion_tokens or 0) if usage else 0
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        reasoning = (getattr(details, "reasoning_tokens", None) or 0) if details else 0
        finish = choice.finish_reason if choice is not None else None
        return LLMResponse(
            text=text,
            # completion_tokens includes reasoning tokens; split them so output + thoughts = billed output
            usage=LLMUsage(prompt_tokens=prompt_tokens, output_tokens=completion - reasoning, thoughts_tokens=reasoning,
                           total_tokens=(usage.total_tokens or 0) if usage else 0, calls=1,
                           retries=retries, retry_wait_seconds=round(waited, 3), api_seconds=round(seconds, 3)),
            seconds=seconds,
            finish_reason=_OPENAI_FINISH.get(finish, finish),
            model_version=getattr(response, "model", None),
            retries=retries,
            retry_wait_seconds=round(waited, 3),
        )

    def list_models(self) -> list[dict[str, Any]]:
        return [{"name": model.id, "owned_by": getattr(model, "owned_by", None)} for model in self._client.models.list()]


_OPENAI_NO_CREDIT = {"insufficient_quota", "credit_balance_exhausted"}


def _openai_no_credit(error: Any) -> bool:
    """True for a 429 that means the account has no credit (retrying cannot help), not a rate limit.
    Seen 2026-12-18: body {"type": "insufficient_quota", "code": "credit_balance_exhausted"}."""
    body = getattr(error, "body", None)
    inner = body.get("error", body) if isinstance(body, dict) else {}
    values = {getattr(error, "code", None), getattr(error, "type", None)}
    if isinstance(inner, dict):
        values |= {inner.get("code"), inner.get("type")}
    return bool(values & _OPENAI_NO_CREDIT)


def _retry_after(error: Any) -> float | None:
    """Seconds from the retry-after-ms or retry-after header, if the response carries one."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        if headers.get("retry-after-ms"):
            return float(headers["retry-after-ms"]) / 1000
        if headers.get("retry-after"):
            return float(headers["retry-after"])
    except (TypeError, ValueError):
        return None
    return None


def _is_network_error(error: Exception) -> bool:
    name = type(error).__name__.lower()
    module = type(error).__module__.lower()
    return "timeout" in name or "connect" in name or "remoteprotocol" in name or "httpx" in module or "ssl" in name


# --------------------------------------------------------------------------- cache
class CachedClient:
    """Replays a stored reply for an identical request; stores new replies.

    The key hashes every field that can change the reply (LLMRequest.cache_key). A replayed reply
    keeps the latency and token counts of the ORIGINAL call and is marked cached=True, so cost and
    latency figures always describe real API calls. Failed calls are never cached.
    """

    def __init__(self, inner: LLMClient, directory: Path, read: bool = True, write: bool = True) -> None:
        self.inner = inner
        self.directory = Path(directory)
        self.read = read
        self.write = write
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def generate(self, request: LLMRequest) -> LLMResponse:
        key = request.cache_key()
        path = self._path(key)
        if self.read and path.exists():
            with self._lock:
                self.hits += 1
            return LLMResponse.from_json(json.loads(path.read_text()), cached=True)
        response = self.inner.generate(request)
        with self._lock:
            self.misses += 1
        if self.write and response.text is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"model": request.model, **response.to_json()}))
            tmp.replace(path)
        return response

    def __getattr__(self, name: str):  # list_models etc.
        return getattr(self.inner, name)


# --------------------------------------------------------------------------- fake (tests)
@dataclass
class FakeClient:
    """Returns scripted replies in order (a string, an LLMResponse, an exception, or a callable
    taking the request). Records every request it receives."""

    replies: Sequence[Any]
    requests: list[LLMRequest] = field(default_factory=list)

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if len(self.requests) > len(self.replies):
            raise AssertionError(f"FakeClient got {len(self.requests)} requests but has {len(self.replies)} replies")
        reply = self.replies[len(self.requests) - 1]
        if callable(reply) and not isinstance(reply, LLMResponse):
            reply = reply(request)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, LLMResponse):
            return reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        tokens = max(1, len(text) // 4)
        prompt = max(1, (len(request.system) + len(request.user)) // 4)
        return LLMResponse(
            text=text,
            usage=LLMUsage(prompt_tokens=prompt, output_tokens=tokens, total_tokens=prompt + tokens, calls=1),
            seconds=0.01,
            finish_reason="STOP",
        )


def build_client(llm_settings, root: Path, use_cache: bool = True) -> LLMClient:
    """The real client for the configured provider, wrapped in the response cache."""
    from contract_review.generation.settings import gemini_api_key, openai_api_key

    common = {"timeout_seconds": llm_settings.timeout_seconds, "max_retries": llm_settings.max_retries, "requests_per_minute": llm_settings.requests_per_minute}
    if llm_settings.provider == "openai":
        client: LLMClient = OpenAIClient(api_key=openai_api_key(), **common)
    else:
        client = GeminiClient(api_key=gemini_api_key(), **common)
    if use_cache:
        client = CachedClient(client, root / llm_settings.cache_dir)
    return client
