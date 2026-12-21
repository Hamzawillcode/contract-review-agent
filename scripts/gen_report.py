"""Phase 1.3 report: tables (Markdown) and figures (SVG) from the saved generation runs.

    uv run --group docs python scripts/gen_report.py

Reads experiments/generation/runs/<run>/{run.json, scores.json, per_example.jsonl, judge.jsonl},
experiments/generation/verifier_check.json and the dataset card. Writes experiments/generation/report/.
Every number in the PDF's result tables comes from here; nothing is typed by hand.
Decision rules: experiments/generation/DECISION_RULES.md (applied in `decide`).
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from contract_review.evaluation.scoring import paired_difference  # noqa: E402

RUNS = ROOT / "experiments" / "generation" / "runs"
OUT = ROOT / "experiments" / "generation" / "report"
DATASET = ROOT / "data" / "eval" / "cuad_generation_v1"
SETTINGS = ("oracle", "retrieved")

# (config id, parent id or None, short label, what changed)
STEPS = [
    ("G00", None, "Baseline", "v1 prompt, JSON described in prompt"),
    ("G01", "G00", "Improved prompt", "v2 grounded prompt"),
    ("G02", "G01", "Structured output", "schema-constrained JSON"),
    ("G03a", "G02", "No headings", "section headings hidden"),
    ("G03b", "G02", "Document order", "retrieved chunks in contract order"),
    ("G03c", "G02", "10 chunks", "top 10 retrieved instead of 5"),
    ("G04", "G00", "Verified (enforce)", "failed citations removed after verification"),
    ("G05", "G04", "Reflection (verifier)", "revise when the verifier finds a problem (max 2)"),
    ("G06", "G02", "Reflection (critique)", "model reviews its answer once, then revises"),
]
# G01/G02 could not be completed on the free-tier quota (2026-12-18), so G04/G05 build on G00.
TABLE_ROWS = ["G00", "G04", "G05"]
FINAL = {"baseline": "T00", "optimized": "T01"}

# DECISION_RULES.md amendment 1 (2026-12-17, before any G01 score): dev decisions use metrics that
# need no API call; the judge's correctness is reported for judged runs but does not decide.
PRIMARY = "span_hit"
GUARDS = {"f1": +1, "quote_verified_rate": +1, "abstain_when_expected": +1, "abstain_when_answerable": -1, "schema_valid_first": +1}
JUDGED = "judge_correctness"
# Judge-based metrics are printed only for runs whose judging is complete ("pending" otherwise), so a
# partly judged run never shows an average over a handful of examples.
JUDGE_METRICS = {"judge_correctness", "faithfulness", "unsupported_claim", "answer_relevance", "citation_precision", "citation_coverage"}
COMPARE = [PRIMARY, JUDGED, "em", "f1", "semantic_similarity", "faithfulness", "answer_relevance", "citation_precision", "citation_coverage",
           "quote_exact_rate", "quote_verified_rate", "abstain_when_expected", "abstain_when_answerable", "schema_valid_first"]
LABEL = {
    "span_hit": "Span hit", "judge_correctness": "Correctness (judge)", "em": "EM (short)", "f1": "F1 (short)", "semantic_similarity": "Semantic sim.",
    "faithfulness": "Faithfulness", "unsupported_claim": "Answers with unsupported claim", "answer_relevance": "Answer relevance",
    "citation_precision": "Citation precision", "citation_coverage": "Citation coverage", "quote_exact_rate": "Quote exact",
    "quote_verified_rate": "Quote verified", "invalid_id_rate": "Invalid label rate", "quote_on_span": "Quote on expert span",
    "span_coverage": "Expert-span coverage", "abstain_when_expected": "Correct abstention", "abstain_when_answerable": "Incorrect abstention",
    "answer_when_unanswerable": "Unsupported answer rate", "schema_valid_first": "Schema valid (1st try)", "final_output_valid": "Usable final answer",
}


# --------------------------------------------------------------------------- loading
def run_path(config: str, setting: str) -> Path:
    return RUNS / f"{config}-{setting}"


def available(config: str, setting: str) -> bool:
    return (run_path(config, setting) / "scores.json").exists()


def scores(config: str, setting: str) -> dict:
    return json.loads((run_path(config, setting) / "scores.json").read_text())


def rows(config: str, setting: str, suffix: str = "") -> list[dict]:
    with (run_path(config, setting) / f"per_example{suffix}.jsonl").open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def outputs(config: str, setting: str) -> dict[str, dict]:
    with (run_path(config, setting) / "outputs.jsonl").open() as handle:
        return {r["example_id"]: r for r in (json.loads(line) for line in handle if line.strip())}


def judgements(config: str, setting: str) -> dict[str, dict]:
    path = run_path(config, setting) / "judge.jsonl"
    if not path.exists():
        return {}
    with path.open() as handle:
        return {r["example_id"]: r for r in (json.loads(line) for line in handle if line.strip())}


# --------------------------------------------------------------------------- formatting
def fmt(entry, digits: int = 3, ci: bool = True) -> str:
    if entry is None:
        return "n/a"
    if not ci:
        return f"{entry['mean']:.{digits}f}"
    return f"{entry['mean']:.{digits}f} [{entry['low']:.{digits}f}, {entry['high']:.{digits}f}]"


def md_table(header: list[str], body: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    marks = {"l": "---", "r": "---:", "c": ":---:"}
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(marks[a] for a in align) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines) + "\n"


def write(name: str, text: str) -> None:
    (OUT / name).write_text(text)


# --------------------------------------------------------------------------- tables
def verifier_table() -> str:
    data = json.loads((ROOT / "experiments/generation/verifier_check.json").read_text())
    expected = {"original": "verified", "whitespace_collapsed": "verified", "curly_quotes": "verified", "wrapped_in_quotes": "verified",
                "negation": "rejected", "modal": "rejected", "number": "rejected", "word_deleted": "rejected", "word_swapped": "rejected",
                "cited_wrong_chunk": "wrong_chunk", "invalid_label": "invalid_evidence_id"}
    what = {"original": "expert span, unchanged", "whitespace_collapsed": "whitespace runs collapsed", "curly_quotes": "straight quotes made curly",
            "wrapped_in_quotes": "wrapped in “ ”", "negation": "\"shall\" -> \"shall not\"", "modal": "\"may\" -> \"shall\"",
            "number": "one digit changed", "word_deleted": "middle word deleted", "word_swapped": "two words swapped",
            "cited_wrong_chunk": "exact span, cited to another excerpt", "invalid_label": "exact span, label E99"}
    body = []
    for name in expected:
        v = data["variants"].get(name)
        if not v:
            continue
        statuses = ", ".join(f"{k} {n}" for k, n in sorted(v["statuses"].items(), key=lambda kv: -kv[1]))
        body.append([what[name], expected[name], str(v["n"]), f"{v['as_expected']}/{v['n']}", statuses])
    caption = f"*Verifier check on {data['spans']} expert spans ({data['split']} split). Produced by `cra gen verifier-check`.*\n\n"
    return caption + md_table(["Variant", "Correct outcome", "n", "As expected", "Statuses returned"], body, "llrrl")


def dataset_table() -> str:
    card = json.loads((DATASET / "dataset_card.json").read_text())
    refs = [json.loads(line) for line in (DATASET / "references.jsonl").open()]
    ev = {r["example_id"]: r for r in (json.loads(line) for line in (DATASET / "evidence.jsonl").open())}
    body = []
    for split in ("dev", "test"):
        c = card["counts"][split]
        ans = [r for r in refs if r["split"] == split and r["answerable"]]
        hits = {k: sum(bool(set(ev[r["example_id"]]["retrieved"][:k]) & set(r["relevant_chunk_ids"])) for r in ans) for k in (5, 10)}
        oracle = np.mean([len(ev[r["example_id"]]["oracle"]) for r in ans])
        body.append([split, str(card["contracts"][split]), str(c["examples"]), str(c["short"]), str(c["clause"]), str(c["unanswerable"]),
                     f"{oracle:.2f}", f"{hits[5] / len(ans):.3f}", f"{hits[10] / len(ans):.3f}"])
    return md_table(["Split", "Contracts", "Examples", "Answerable: short", "Answerable: clause", "Unanswerable", "Oracle chunks / example",
                     "Relevant in retrieved top 5", "Relevant in retrieved top 10"], body)


def exclusions_table() -> str:
    card = json.loads((DATASET / "dataset_card.json").read_text())
    body = [[reason.split(": ", 1)[0], reason.split(": ", 1)[1], str(n)] for reason, n in card["exclusions"].items()]
    return md_table(["Pool", "Reason a (contract, category) pair was not eligible", "Pairs"], body, "llr")


def config_table(configs: list[str], setting: str, metrics: list[str], ci: bool = True) -> str:
    body = []
    for config in configs:
        if not available(config, setting):
            continue
        s = scores(config, setting)
        label = next((lab for cid, _, lab, _ in STEPS if cid == config), config)
        eff = s["efficiency"]
        body.append([f"{config} {label}"] + [("pending" if m in JUDGE_METRICS and not s.get("judge_complete") else fmt(s["summary"].get(m), ci=ci)) for m in metrics]
                    + [f"{eff['seconds_total']['median']:.2f}", f"{eff['total_tokens']['mean']:.0f}"])
    return md_table(["Configuration"] + [LABEL[m] for m in metrics] + ["Latency median (s)", "Tokens / example"], body)


def compare_runs(a: tuple[str, str], b: tuple[str, str], metrics: list[str]) -> dict[str, dict]:
    ra, rb = rows(*a), rows(*b)
    out = {}
    for metric in metrics:
        ids = {r["query_id"] for r in ra if r.get(metric) is not None} & {r["query_id"] for r in rb if r.get(metric) is not None}
        if len(ids) < 5:
            continue
        out[metric] = paired_difference([r for r in ra if r["query_id"] in ids], [r for r in rb if r["query_id"] in ids], metric)
    return out


def cost(config: str, setting: str) -> tuple[float, float]:
    eff = scores(config, setting)["efficiency"]
    return eff["seconds_total"]["median"], eff["total_tokens"]["mean"]


def decide(config: str, parent: str) -> dict:
    """Apply DECISION_RULES.md to one step on every evidence setting both runs have."""
    settings = [s for s in SETTINGS if available(config, s) and available(parent, s)]
    detail = {}
    worse = better = False
    primary_drop = False
    cost_increase = 0.0
    for setting in settings:
        diffs = compare_runs((parent, setting), (config, setting), [PRIMARY, *GUARDS])
        detail[setting] = diffs
        for metric, d in diffs.items():
            sign = +1 if metric == PRIMARY else GUARDS[metric]
            if not d["significant"]:
                continue
            if d["diff"] * sign > 0:
                better = True
            elif metric == PRIMARY:
                primary_drop = True
            else:
                worse = True
        (pl, pt), (cl, ct) = cost(parent, setting), cost(config, setting)
        cost_increase = max(cost_increase, cl / pl - 1 if pl else 0, ct / pt - 1 if pt else 0)
    incomplete = [s for s in settings if len(rows(config, s)) < len(rows(parent, s))]
    if not settings:
        verdict = "not run"
    elif incomplete:  # a partial run cannot be adopted, whatever its paired differences say
        verdict = f"incomplete ({len(rows(config, incomplete[0]))}/{len(rows(parent, incomplete[0]))} examples), not adopted"
    elif primary_drop or worse:
        verdict = "rejected (quality)"
    elif better:
        verdict = "retained (quality)"
    elif cost_increase > 0.5:
        verdict = "rejected (cost, no significant gain)"
    else:
        verdict = "no significant difference"
    return {"settings": settings, "verdict": verdict, "cost_increase": cost_increase, "detail": detail}


def steps_table(decisions: dict[str, dict]) -> str:
    body = []
    for config, parent, label, change in STEPS:
        if parent is None or config not in decisions:
            continue
        d = decisions[config]
        for setting in d["settings"]:
            diffs = d["detail"][setting]
            cells = []
            for metric in [PRIMARY, "f1", "quote_verified_rate", "abstain_when_expected", "abstain_when_answerable", "schema_valid_first"]:
                x = diffs.get(metric)
                cells.append("n/a" if x is None else f"{x['diff']:+.3f}{'*' if x['significant'] else ''}")
            body.append([f"{config} vs {parent}", change, setting] + cells + [d["verdict"]])
    header = ["Step", "Change", "Evidence", "Δ Span hit", "Δ F1 (short)", "Δ Quote verified", "Δ Correct abst.", "Δ Incorrect abst.", "Δ Schema valid", "Decision"]
    note = "*Paired differences (B − A) on the same dev examples; * = 95% contract-bootstrap interval excludes 0. For incorrect abstention, lower is better.*\n\n"
    return note + md_table(header, body, "lllrrrrrrl")


def outcomes_table(configs: list[str]) -> str:
    body = []
    for config in configs:
        for setting in SETTINGS:
            if not available(config, setting):
                continue
            c = scores(config, setting)["counts"]
            body.append([config, setting] + [str(c.get(f"outcome:{k}", 0)) for k in ("correct_answer_attempt", "incorrect_abstention", "correct_abstention", "unsupported_answer")]
                        + [str(c.get("first_parse_error:" + k, 0)) for k in ("no_json", "invalid_json", "schema_error", "empty_response")] + [str(c.get("api_errors", 0))])
    return md_table(["Config", "Evidence", "Answered (expected)", "Abstained (wrong)", "Abstained (right)", "Answered (should abstain)",
                     "no_json", "invalid_json", "schema_error", "empty", "API errors"], body)


def quote_table(configs: list[str]) -> str:
    statuses = ["exact", "whitespace", "typography", "wrong_chunk", "elided", "altered", "fabricated", "invalid_evidence_id"]
    body = []
    for config in configs:
        for setting in SETTINGS:
            if not available(config, setting):
                continue
            c = scores(config, setting)["counts"]
            total = c.get("citations", 0)
            body.append([config, setting, str(total)] + [str(c.get(f"quote:{s}", 0)) for s in statuses])
    return md_table(["Config", "Evidence", "Citations"] + statuses, body)


def efficiency_table(configs: list[str]) -> str:
    body = []
    for config in configs:
        for setting in SETTINGS:
            if not available(config, setting):
                continue
            e = scores(config, setting)["efficiency"]
            body.append([config, setting, f"{e['prompt_tokens']['mean']:.0f}", f"{e['output_tokens']['mean']:.0f}", f"{e['thoughts_tokens']['mean']:.0f}",
                         f"{e['calls']['mean']:.2f}", f"{e['seconds_generation']['median']:.2f}", f"{e['seconds_verification']['mean'] * 1000:.2f}",
                         f"{e['seconds_reflection']['mean']:.2f}", f"{e['seconds_total']['median']:.2f}", f"{e['seconds_total']['p95']:.2f}"])
    return md_table(["Config", "Evidence", "Input tok.", "Output tok.", "Thinking tok.", "Calls", "Generation s (median)", "Verification ms (mean)",
                     "Reflection s (mean)", "Total s (median)", "Total s (p95)"], body)


def breakdown_table(config: str, setting: str, key: str, metrics: list[str]) -> str:
    complete = scores(config, setting).get("judge_complete")
    s = scores(config, setting)[key]
    body = [[name, str(v["n"])] + [("pending" if m in JUDGE_METRICS and not complete else "n/a" if v.get(m) is None else f"{v[m]:.3f}") for m in metrics] for name, v in s.items()]
    return md_table(["Group", "n"] + [LABEL[m] for m in metrics], body)


# --------------------------------------------------------------------------- figures
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5bd6", "#d6336c"]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_outcomes(configs: list[str], out: Path) -> None:
    kinds = [("correct_answer_attempt", "Answered (evidence present)", "#257de0"), ("correct_abstention", "Abstained (evidence absent)", "#00b894"),
             ("incorrect_abstention", "Abstained although evidence present", "#f2a600"), ("unsupported_answer", "Answered although evidence absent", "#d6336c")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, setting in zip(axes, SETTINGS):
        present = [c for c in configs if available(c, setting)]
        bottom = np.zeros(len(present))
        for key, label, color in kinds:
            values = np.array([scores(c, setting)["counts"].get(f"outcome:{key}", 0) for c in present], dtype=float)
            ax.bar(present, values, bottom=bottom, color=color, label=label, edgecolor="white", linewidth=1)
            bottom += values
        ax.set_title(f"{setting} evidence", fontsize=10)
        _style(ax)
    axes[0].set_ylabel("dev examples")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
    fig.savefig(out)
    plt.close(fig)


def fig_metrics(configs: list[str], out: Path) -> None:
    metrics = [PRIMARY, JUDGED, "faithfulness", "quote_verified_rate", "abstain_when_expected", "abstain_when_answerable"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, setting in zip(axes, SETTINGS):
        present = [c for c in configs if available(c, setting)]
        x = np.arange(len(present))
        for i, metric in enumerate(metrics):
            vals = [None if metric in JUDGE_METRICS and not scores(c, setting).get("judge_complete") else scores(c, setting)["summary"].get(metric) for c in present]
            ys = [v["mean"] if v else np.nan for v in vals]
            ax.plot(x, ys, marker="o", color=COLORS[i], label=LABEL[metric], linewidth=1.6, markersize=5)
        ax.set_xticks(x, present)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{setting} evidence", fontsize=10)
        _style(ax)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
    fig.savefig(out)
    plt.close(fig)


def fig_quality_cost(configs: list[str], setting: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for i, config in enumerate(c for c in configs if available(c, setting)):
        s = scores(config, setting)
        y = s["summary"].get(PRIMARY)
        if not y:
            continue
        x = s["efficiency"]["seconds_total"]["median"]
        ax.errorbar(x, y["mean"], yerr=[[y["mean"] - y["low"]], [y["high"] - y["mean"]]], fmt="o", color="#257de0", ecolor="#b0c8ee", capsize=3)
        ax.annotate(config, (x, y["mean"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("median latency per question (s)")
    ax.set_ylabel("span hit, 95% CI")
    ax.set_title(f"Quality vs latency, dev, {setting} evidence", fontsize=10)
    _style(ax)
    fig.savefig(out)
    plt.close(fig)


def fig_per_category(config: str, setting: str, out: Path) -> None:
    s = scores(config, setting)["by_category"]
    items = sorted(((k, v.get(PRIMARY)) for k, v in s.items() if v.get(PRIMARY) is not None), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6.5, 0.2 * len(items) + 0.8))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#257de0", height=0.65)
    ax.set_xlim(0, 1)
    ax.set_xlabel("span hit, mean over the category's examples")
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "svg.fonttype": "none",
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "font.size": 9})
    report: dict = {}
    write("verifier_check.md", verifier_table())
    write("dataset.md", dataset_table())
    write("exclusions.md", exclusions_table())

    dev_configs = [cid for cid, *_ in STEPS if any(available(cid, s) for s in SETTINGS)]
    main_metrics = [PRIMARY, JUDGED, "em", "f1", "faithfulness", "answer_relevance", "citation_precision", "citation_coverage", "quote_exact_rate", "quote_verified_rate",
                    "abstain_when_expected", "abstain_when_answerable"]
    for setting in SETTINGS:
        write(f"dev_main_{setting}.md", config_table([c for c in TABLE_ROWS if c in dev_configs], setting, main_metrics, ci=False))
        write(f"dev_all_{setting}.md", config_table(dev_configs, setting, main_metrics, ci=False))
        write(f"dev_ci_{setting}.md", config_table(dev_configs, setting, [PRIMARY, JUDGED, "faithfulness", "quote_verified_rate", "abstain_when_expected", "abstain_when_answerable"]))
        extra = ["semantic_similarity", "unsupported_claim", "quote_on_span", "span_coverage", "invalid_id_rate", "answer_when_unanswerable", "schema_valid_first", "final_output_valid"]
        write(f"dev_extra_{setting}.md", config_table(dev_configs, setting, extra, ci=False))

    decisions = {cid: decide(cid, parent) for cid, parent, *_ in STEPS if parent and any(available(cid, s) for s in SETTINGS)}
    report["decisions"] = {k: {"verdict": v["verdict"], "settings": v["settings"], "cost_increase": v["cost_increase"],
                               "diffs": {s: {m: {kk: d[kk] for kk in ("diff", "low", "high", "significant", "queries")} for m, d in v["detail"][s].items()} for s in v["settings"]}}
                           for k, v in decisions.items()}
    write("dev_steps.md", steps_table(decisions))
    write("dev_outcomes.md", outcomes_table(dev_configs))
    write("dev_quotes.md", quote_table(dev_configs))
    write("dev_efficiency.md", efficiency_table(dev_configs))
    if dev_configs:
        fig_outcomes(dev_configs, OUT / "dev_outcomes.svg")
        fig_metrics(dev_configs, OUT / "dev_metrics.svg")
        fig_quality_cost(dev_configs, "retrieved", OUT / "dev_quality_latency.svg")
    for config in ("G00", "G02"):
        for setting in SETTINGS:
            if available(config, setting):
                write(f"{config}_{setting}_by_type.md", breakdown_table(config, setting, "by_answer_type", [PRIMARY, JUDGED, "em", "f1", "faithfulness", "quote_verified_rate", "abstain_when_expected", "abstain_when_answerable"]))
                write(f"{config}_{setting}_by_relevant.md", breakdown_table(config, setting, "by_relevant_shown", [PRIMARY, JUDGED, "faithfulness", "abstain_when_answerable"])) if setting == "retrieved" else None

    # Final test runs.
    finals = [c for c in FINAL.values() if any(available(c, s) for s in SETTINGS)]
    if finals:
        test_metrics = [PRIMARY, JUDGED, "em", "f1", "semantic_similarity", "faithfulness", "answer_relevance", "citation_precision", "citation_coverage", "quote_exact_rate",
                        "quote_verified_rate", "abstain_when_expected", "abstain_when_answerable"]
        for setting in SETTINGS:
            write(f"test_main_{setting}.md", config_table(finals, setting, test_metrics))
        body = []
        for setting in SETTINGS:
            if all(available(c, setting) for c in FINAL.values()):
                for metric, d in compare_runs((FINAL["baseline"], setting), (FINAL["optimized"], setting), COMPARE).items():
                    body.append([setting, LABEL[metric], f"{d['a']:.3f}", f"{d['b']:.3f}", f"{d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]{'*' if d['significant'] else ''}", str(d["queries"])])
        write("test_baseline_vs_optimized.md", md_table(["Evidence", "Metric", "Baseline (T00)", "Optimized (T01)", "Difference [95% CI]", "n"], body, "llrrrr"))
        write("test_outcomes.md", outcomes_table(finals))
        write("test_quotes.md", quote_table(finals))
        write("test_efficiency.md", efficiency_table(finals))
        if available(FINAL["optimized"], "oracle") and available(FINAL["optimized"], "retrieved"):
            # Oracle vs retrieved for the optimized system (same questions).
            body = []
            for metric, d in compare_runs((FINAL["optimized"], "oracle"), (FINAL["optimized"], "retrieved"), COMPARE).items():
                body.append([LABEL[metric], f"{d['a']:.3f}", f"{d['b']:.3f}", f"{d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]{'*' if d['significant'] else ''}", str(d["queries"])])
            write("test_oracle_vs_retrieved.md", md_table(["Metric", "Oracle", "Retrieved", "Retrieved − oracle [95% CI]", "n"], body, "lrrrr"))
            write("test_by_relevant.md", breakdown_table(FINAL["optimized"], "retrieved", "by_relevant_shown", [PRIMARY, JUDGED, "faithfulness", "abstain_when_answerable", "quote_verified_rate"]))
            write("test_by_type_oracle.md", breakdown_table(FINAL["optimized"], "oracle", "by_answer_type", [PRIMARY, JUDGED, "em", "f1", "faithfulness", "quote_verified_rate", "abstain_when_expected", "abstain_when_answerable"]))
            write("test_by_type_retrieved.md", breakdown_table(FINAL["optimized"], "retrieved", "by_answer_type", [PRIMARY, JUDGED, "em", "f1", "faithfulness", "quote_verified_rate", "abstain_when_expected", "abstain_when_answerable"]))
            write("test_by_category.md", _category_table(FINAL["optimized"]))
            fig_per_category(FINAL["optimized"], "oracle", OUT / "test_per_category_oracle.svg")
            fig_per_category(FINAL["optimized"], "retrieved", OUT / "test_per_category_retrieved.svg")
        fig_outcomes(finals, OUT / "test_outcomes.svg")

    report["scores"] = {f"{c}-{s}": scores(c, s)["summary"] for c in dev_configs + finals for s in SETTINGS if available(c, s)}
    report["efficiency"] = {f"{c}-{s}": scores(c, s)["efficiency"] for c in dev_configs + finals for s in SETTINGS if available(c, s)}
    report["counts"] = {f"{c}-{s}": scores(c, s)["counts"] for c in dev_configs + finals for s in SETTINGS if available(c, s)}
    (OUT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    for config, d in decisions.items():
        print(f"{config}: {d['verdict']} ({', '.join(d['settings'])})")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


def _category_table(config: str) -> str:
    body = []
    oracle = scores(config, "oracle")["by_category"]
    retrieved = scores(config, "retrieved")["by_category"]
    if not (scores(config, "oracle").get("judge_complete") and scores(config, "retrieved").get("judge_complete")):
        oracle = {k: {m: (None if m in JUDGE_METRICS else x) for m, x in v.items()} for k, v in oracle.items()}
        retrieved = {k: {m: (None if m in JUDGE_METRICS else x) for m, x in v.items()} for k, v in retrieved.items()}
    for category in sorted(oracle):
        o, r = oracle[category], retrieved.get(category, {})
        body.append([category, str(o["n"])] + [("n/a" if o.get(m) is None else f"{o[m]:.2f}") for m in (PRIMARY, JUDGED, "faithfulness")]
                    + [("n/a" if r.get(m) is None else f"{r[m]:.2f}") for m in (PRIMARY, JUDGED, "faithfulness", "abstain_when_answerable")])
    return md_table(["Category", "n", "Oracle: span hit", "Oracle: correctness (judge)", "Oracle: faithfulness", "Retrieved: span hit", "Retrieved: correctness (judge)",
                     "Retrieved: faithfulness", "Retrieved: incorrect abst."], body)


if __name__ == "__main__":
    sys.exit(main())
