"""Load the risk playbook and score a contract against it.

    playbook = load_playbook(root / "config/playbook.toml")
    report = score_contract(playbook, presence)   # presence: {clause type: True/False/None}

Scoring is deterministic code: a rule fires when its clause type is present ("present" rules) or
missing ("absent" rules) in the clause extraction. Because the inputs are the 41 CUAD clause types,
the same function applied to CUAD's expert labels gives the reference risk flags for evaluation.
A presence of None (extraction failed for that clause type) never fires a rule and is reported.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

SEVERITIES = ("low", "medium", "high")
TRIGGERS = ("present", "absent")
REDLINE_KINDS = ("amend", "insert", "none")


@dataclass(frozen=True)
class RiskRule:
    id: str
    category: str
    trigger: str
    severity: str
    issue: str
    position: str
    redline: str = "none"
    mitigated_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class Playbook:
    name: str
    version: str
    weights: dict[str, int]
    bands: dict[str, float]  # band -> minimum score
    rules: tuple[RiskRule, ...]

    @property
    def max_weight(self) -> int:
        return sum(self.weights[r.severity] for r in self.rules)


@dataclass
class RiskFinding:
    rule_id: str
    category: str
    trigger: str
    severity: str  # after mitigation
    base_severity: str
    weight: int
    issue: str
    position: str
    redline: str
    mitigated_by: list[str] = field(default_factory=list)


@dataclass
class RiskReport:
    playbook: str
    score: float  # 0-100
    band: str
    findings: list[RiskFinding]
    unknown_categories: list[str]  # clause types whose extraction failed (rules not evaluated)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def fired(self) -> set[str]:
        return {f.rule_id for f in self.findings}


def load_playbook(path: Path, known_categories: set[str] | None = None) -> Playbook:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    weights = {k: int(v) for k, v in raw.get("severity_weights", {}).items()}
    missing = set(SEVERITIES) - weights.keys()
    if missing:
        raise ValueError(f"{path}: severity_weights is missing {sorted(missing)}")
    bands = {k: float(v) for k, v in raw.get("bands", {}).items()}
    rules = []
    seen = set()
    for entry in raw.get("rules", []):
        rule = RiskRule(
            id=entry["id"],
            category=entry["category"],
            trigger=entry["trigger"],
            severity=entry["severity"],
            issue=entry["issue"],
            position=entry["position"],
            redline=entry.get("redline", "none"),
            mitigated_by=tuple(entry.get("mitigated_by", ())),
        )
        if rule.id in seen:
            raise ValueError(f"{path}: duplicate rule id {rule.id!r}")
        seen.add(rule.id)
        if rule.trigger not in TRIGGERS:
            raise ValueError(f"{path}: rule {rule.id}: trigger must be one of {TRIGGERS}")
        if rule.severity not in SEVERITIES:
            raise ValueError(f"{path}: rule {rule.id}: severity must be one of {SEVERITIES}")
        if rule.redline not in REDLINE_KINDS:
            raise ValueError(f"{path}: rule {rule.id}: redline must be one of {REDLINE_KINDS}")
        if rule.redline == "insert" and rule.trigger != "absent":
            raise ValueError(f"{path}: rule {rule.id}: an 'insert' redline needs trigger 'absent'")
        if rule.redline == "amend" and rule.trigger != "present":
            raise ValueError(f"{path}: rule {rule.id}: an 'amend' redline needs trigger 'present'")
        if known_categories is not None:
            for category in (rule.category, *rule.mitigated_by):
                if category not in known_categories:
                    raise ValueError(f"{path}: rule {rule.id}: unknown clause type {category!r}")
        rules.append(rule)
    if not rules:
        raise ValueError(f"{path}: the playbook has no rules")
    meta = raw.get("playbook", {})
    return Playbook(name=meta.get("name", path.stem), version=str(meta.get("version", "")), weights=weights, bands=bands, rules=tuple(rules))


def _lower(severity: str) -> str:
    index = SEVERITIES.index(severity)
    return SEVERITIES[max(0, index - 1)]


def band_for(playbook: Playbook, score: float) -> str:
    band = "low"
    for name in ("medium", "high"):
        if name in playbook.bands and score >= playbook.bands[name]:
            band = name
    return band


def score_contract(playbook: Playbook, presence: Mapping[str, bool | None]) -> RiskReport:
    """presence: clause type -> True (found), False (not in the contract), None (unknown)."""
    findings: list[RiskFinding] = []
    unknown: set[str] = set()
    for rule in playbook.rules:
        state = presence.get(rule.category)
        if state is None:
            unknown.add(rule.category)
            continue
        fired = state if rule.trigger == "present" else not state
        if not fired:
            continue
        mitigations = [c for c in rule.mitigated_by if presence.get(c)]
        severity = _lower(rule.severity) if mitigations else rule.severity
        findings.append(
            RiskFinding(
                rule_id=rule.id,
                category=rule.category,
                trigger=rule.trigger,
                severity=severity,
                base_severity=rule.severity,
                weight=playbook.weights[severity],
                issue=rule.issue,
                position=rule.position,
                redline=rule.redline,
                mitigated_by=mitigations,
            )
        )
    total = sum(f.weight for f in findings)
    score = round(100.0 * total / playbook.max_weight, 1) if playbook.max_weight else 0.0
    order = {s: i for i, s in enumerate(reversed(SEVERITIES))}
    findings.sort(key=lambda f: (order[f.severity], f.rule_id))
    return RiskReport(playbook=f"{playbook.name} v{playbook.version}", score=score, band=band_for(playbook, score), findings=findings, unknown_categories=sorted(unknown))
