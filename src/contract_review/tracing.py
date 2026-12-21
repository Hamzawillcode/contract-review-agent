"""LangSmith tracing.

Tracing is on when the environment (from .env) has LANGSMITH_TRACING=true and LANGSMITH_API_KEY.
LangGraph then sends one trace per agent run, with a child run per node. Our model calls go
through google-genai or openai directly, not LangChain, so TracedClient wraps them as LangSmith "llm" runs nested
under the node that made them, with token usage attached.

For confidential contracts set LANGSMITH_HIDE_INPUTS=true and LANGSMITH_HIDE_OUTPUTS=true: the
trace keeps the structure, timings and token counts but not the prompt or reply text.
"""

from __future__ import annotations

import os
from typing import Any

from contract_review.generation.llm import LLMClient, LLMRequest, LLMResponse

DEFAULT_PROJECT = "contract-review-agent"


def tracing_enabled() -> bool:
    flag = (os.environ.get("LANGSMITH_TRACING") or os.environ.get("LANGCHAIN_TRACING_V2") or "").lower() == "true"
    return flag and bool(os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY"))


def configure_tracing() -> dict[str, Any]:
    """Call once at start-up (after .env is loaded). Returns a status line for the CLI (no secrets)."""
    if tracing_enabled():
        os.environ.setdefault("LANGSMITH_PROJECT", DEFAULT_PROJECT)
    return {
        "enabled": tracing_enabled(),
        "project": os.environ.get("LANGSMITH_PROJECT") if tracing_enabled() else None,
        "hide_inputs": os.environ.get("LANGSMITH_HIDE_INPUTS", "").lower() == "true",
    }


def _inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    request: LLMRequest = inputs["request"]
    return {
        "messages": [{"role": "system", "content": request.system}, {"role": "user", "content": request.user}],
        "model": request.model,
        "temperature": request.temperature,
        "structured_output": request.response_schema.__name__ if request.response_schema else None,
    }


def _outputs(response: LLMResponse | None) -> dict[str, Any]:
    if response is None:  # the call raised (e.g. quota exhausted); LangSmith records the error itself
        return {}
    usage = response.usage
    return {
        "choices": [{"message": {"role": "assistant", "content": response.text}}],
        "usage_metadata": {
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.output_tokens + usage.thoughts_tokens,
            "total_tokens": usage.prompt_tokens + usage.output_tokens + usage.thoughts_tokens,
        },
        "served_model": response.model_version,
        "cached": response.cached,
        "seconds": response.seconds,
    }


class TracedClient:
    """Wraps an LLMClient so each call is a LangSmith llm run (no-op when tracing is off)."""

    def __init__(self, inner: LLMClient, name: str = "gemini", provider: str = "google_genai") -> None:
        self.inner = inner
        self.name = name
        self.provider = provider  # LangSmith's ls_provider: "google_genai" or "openai"
        from langsmith import traceable

        self._traced = traceable(run_type="llm", name=name, process_inputs=_inputs, process_outputs=_outputs)(self._call)

    def _call(self, request: LLMRequest) -> LLMResponse:
        return self.inner.generate(request)

    def generate(self, request: LLMRequest) -> LLMResponse:
        if not tracing_enabled():
            return self.inner.generate(request)
        metadata = {"ls_provider": self.provider, "ls_model_name": request.model, "ls_model_type": "chat"}
        return self._traced(request, langsmith_extra={"metadata": metadata})

    def __getattr__(self, name: str):  # hits, misses, list_models ...
        return getattr(self.inner, name)
