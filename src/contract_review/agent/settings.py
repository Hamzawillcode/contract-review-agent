"""Agent configuration (config/agent.toml) and the 41 clause types (config/clause_types.json)."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from contract_review.config import find_project_root
from contract_review.generation.settings import GenerationSettings, load_generation_settings

MODES = ("rag", "long_context")


@dataclass(frozen=True)
class ClauseType:
    category: str
    description: str
    question: str
    answer_type: str
    retrieval_query: str


@dataclass
class AgentSettings:
    root: Path
    mode: str
    retrieval_method: str
    top_k: int
    candidates: int
    max_concurrency: int
    clause_types_path: Path
    playbook_path: Path
    reports_dir: Path
    generation: GenerationSettings
    long_context: dict[str, Any] = field(default_factory=dict)
    pricing: dict[str, float] = field(default_factory=dict)
    model_pricing: dict[str, dict[str, float]] = field(default_factory=dict)
    presence_check: bool = False

    def prices(self, model: str | None = None) -> dict[str, float]:
        """Per-million prices for `model` ([pricing.models."<model>"]), else the default [pricing]."""
        return self.model_pricing.get(model or self.generation.llm.model, self.pricing)

    def cost(self, prompt_tokens: int, output_tokens: int, model: str | None = None) -> float:
        """USD at the per-million list prices of `model` (default: the generator's model).
        Output includes thinking tokens. No prompt-cache discount is applied (an upper bound)."""
        prices = self.prices(model)
        return prompt_tokens / 1e6 * prices.get("input", 0.0) + output_tokens / 1e6 * prices.get("output", 0.0)


def load_clause_types(path: Path) -> list[ClauseType]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    types = [ClauseType(**entry) for entry in raw["clause_types"]]
    if len({t.category for t in types}) != len(types):
        raise ValueError(f"{path}: duplicate clause types")
    return types


def load_agent_settings(root: Path | None = None, config_path: Path | None = None, mode: str | None = None,
                        llm_overrides: dict[str, Any] | None = None) -> AgentSettings:
    """llm_overrides replace [llm] values for this run, e.g. {"provider": "openai", "model": "gpt-4.1-mini"}."""
    root = root or find_project_root()
    config_path = config_path or root / "config" / "agent.toml"
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    agent = raw.get("agent", {})
    mode = mode or agent.get("mode", "rag")
    if mode not in MODES:
        raise ValueError(f"agent mode must be one of {MODES}, not {mode!r}")
    overrides = {name: dict(values) for name, values in raw.get("generation", {}).items()}
    if llm_overrides:
        overrides["llm"] = {**overrides.get("llm", {}), **llm_overrides}
    generation = load_generation_settings(root=root, overrides=overrides)
    pricing = raw.get("pricing", {})
    return AgentSettings(
        root=root,
        mode=mode,
        retrieval_method=agent.get("retrieval_method", "rerank"),
        top_k=int(agent.get("top_k", 5)),
        candidates=int(agent.get("candidates", 20)),
        max_concurrency=int(agent.get("max_concurrency", 8)),
        clause_types_path=root / agent.get("clause_types", "config/clause_types.json"),
        playbook_path=root / agent.get("playbook", "config/playbook.toml"),
        reports_dir=root / agent.get("reports_dir", "outputs/agent"),
        generation=generation,
        long_context=raw.get("long_context", {}),
        pricing={k: float(v) for k, v in pricing.items() if k != "models"},
        model_pricing={model: {k: float(v) for k, v in prices.items()} for model, prices in pricing.get("models", {}).items()},
        presence_check=bool(raw.get("presence_check", {}).get("enabled", False)),
    )
