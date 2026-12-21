"""Typed generator settings from config/generation.toml, plus the API key from the environment.

    settings = load_generation_settings()                 # config/generation.toml
    settings = load_generation_settings(overrides={"llm": {"temperature": 0.0}})
    settings.fingerprint()                                 # sha256 of every behaviour setting

The API key is never part of the settings object (so it can never be printed, logged or hashed
into a run record); `gemini_api_key()` reads it only when a real client is built.
"""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from contract_review.config import find_project_root
from contract_review.generation.context import ContextSettings

OUTPUT_MODES = ("schema", "prompt")
VERIFICATION_POLICIES = ("report", "enforce")
REFLECTION_MODES = ("off", "verifier", "critique")
MAX_REVISIONS_LIMIT = 3  # hard ceiling regardless of configuration
PROVIDERS = ("gemini", "openai")


@dataclass(frozen=True)
class LLMSettings:
    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    temperature: float = 0.2
    max_output_tokens: int = 2048
    thinking_budget: int | None = 0
    thinking_level: str = ""
    seed: int | None = 1234
    timeout_seconds: float = 120
    max_retries: int = 6
    max_concurrency: int = 4
    requests_per_minute: int = 0
    cache_dir: str = "data/cache/llm"

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"llm.provider {self.provider!r} is not supported (choose from {PROVIDERS})")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("llm.temperature must be in [0, 2]")
        if self.max_output_tokens < 64:
            raise ValueError("llm.max_output_tokens must be at least 64")
        if self.max_retries < 1 or self.max_concurrency < 1:
            raise ValueError("llm.max_retries and llm.max_concurrency must be >= 1")


@dataclass(frozen=True)
class GeneratorSettings:
    prompt_version: str = "v2-grounded"
    output_mode: str = "schema"
    verification_policy: str = "report"

    def __post_init__(self) -> None:
        if self.output_mode not in OUTPUT_MODES:
            raise ValueError(f"generator.output_mode must be one of {OUTPUT_MODES}")
        if self.verification_policy not in VERIFICATION_POLICIES:
            raise ValueError(f"generator.verification_policy must be one of {VERIFICATION_POLICIES}")


@dataclass(frozen=True)
class ReflectionSettings:
    mode: str = "off"
    max_revisions: int = 1

    def __post_init__(self) -> None:
        if self.mode not in REFLECTION_MODES:
            raise ValueError(f"reflection.mode must be one of {REFLECTION_MODES}")
        if not 0 <= self.max_revisions <= MAX_REVISIONS_LIMIT:
            raise ValueError(f"reflection.max_revisions must be between 0 and {MAX_REVISIONS_LIMIT}")


@dataclass(frozen=True)
class GenerationSettings:
    root: Path
    llm: LLMSettings
    context: ContextSettings
    generator: GeneratorSettings
    reflection: ReflectionSettings

    def as_dict(self) -> dict[str, Any]:
        return {
            "llm": asdict(self.llm),
            "context": asdict(self.context),
            "generator": asdict(self.generator),
            "reflection": asdict(self.reflection),
        }

    def fingerprint(self) -> str:
        """Hash of every setting that can change an output (excludes paths and concurrency)."""
        data = self.as_dict()
        for key in ("timeout_seconds", "max_retries", "max_concurrency", "requests_per_minute", "cache_dir"):
            data["llm"].pop(key, None)
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]

    def with_overrides(self, overrides: dict[str, dict[str, Any]]) -> "GenerationSettings":
        sections = {"llm": self.llm, "context": self.context, "generator": self.generator, "reflection": self.reflection}
        updated = {}
        for name, values in (overrides or {}).items():
            if name not in sections:
                raise ValueError(f"unknown settings section {name!r}; choose from {sorted(sections)}")
            known = {f.name for f in fields(sections[name])}
            unknown = set(values) - known
            if unknown:
                raise ValueError(f"unknown {name} setting(s): {sorted(unknown)}")
            updated[name] = replace(sections[name], **values)
        return replace(self, **updated)


def _section(raw: dict, cls, name: str):
    values = raw.get(name, {})
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"config [{name}] has unknown key(s): {sorted(unknown)}")
    return cls(**values)


def load_generation_settings(
    config_path: Path | None = None,
    root: Path | None = None,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> GenerationSettings:
    root = root or find_project_root()
    load_dotenv(root / ".env", override=False)
    config_path = config_path or root / "config" / "generation.toml"
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    settings = GenerationSettings(
        root=root,
        llm=_section(raw, LLMSettings, "llm"),
        context=_section(raw, ContextSettings, "context"),
        generator=_section(raw, GeneratorSettings, "generator"),
        reflection=_section(raw, ReflectionSettings, "reflection"),
    )
    return settings.with_overrides(overrides) if overrides else settings


def gemini_api_key() -> str:
    """GEMINI_API_KEY, else GOOGLE_API_KEY. Raises with instructions; never returns an empty key."""
    load_dotenv(find_project_root() / ".env", override=False)
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key or not key.strip():
        raise RuntimeError("No Gemini API key: set GEMINI_API_KEY in .env (see .env.example).")
    return key.strip()


def openai_api_key() -> str:
    """OPENAI_API_KEY, else OPEN_AI_API_KEY. Raises with instructions; never returns an empty key."""
    load_dotenv(find_project_root() / ".env", override=False)
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPEN_AI_API_KEY")
    if not key or not key.strip():
        raise RuntimeError("No OpenAI API key: set OPENAI_API_KEY in .env (see .env.example).")
    return key.strip()


def api_key_status() -> str:
    """'set' or 'not set' (for diagnostics; never the key itself)."""
    try:
        gemini_api_key()
        return "set"
    except RuntimeError:
        return "not set"
