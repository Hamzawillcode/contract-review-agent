"""Tables and figures for the end-to-end agent evaluation (RAG vs long context), from scores.json.

    uv run --group docs python scripts/agent_report.py experiments/agent/runs/E2E-v1
    uv run --group docs python scripts/agent_report.py experiments/agent/runs/E2E-v2 --baseline E2E-v1

Writes Markdown tables and SVG figures to <run>/report/. Every number comes from scores.json
(computed by `cra agent score`), never typed by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "figure.dpi": 100, "savefig.bbox": "tight"})
SERIES = {"rag": ("RAG (retrieve + generate per clause type)", "#257de0"), "long_context": ("Long context (whole contract, one call)", "#f47230")}
NAMES = {"rag": "RAG", "long_context": "Long context"}


def f(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    marks = {"l": "---", "r": "---:", "c": ":---:"}
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(marks[a] for a in align) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def summary_table(scores: dict) -> str:
    modes = [m for m in ("rag", "long_context") if m in scores["modes"]]
    s = {m: scores["modes"][m] for m in modes}

    def row(label, getter, digits=3):
        return [label] + [f(getter(s[m]), digits) for m in modes]

    def ratio(m, key):
        e = m[key]
        return f"{e['tp']} / {e['fp']} / {e['fn']} / {e['tn']}"

    rows = [
        ["Contracts (CUAD test split)"] + [str(s[m]["contracts"]) for m in modes],
        ["Clause-type decisions (contracts x 41)"] + [str(s[m]["clause_decisions"]) for m in modes],
        ["**Clause extraction (final)**"] + [""] * len(modes),
        row("Precision", lambda m: m["extraction"]["precision"]),
        row("Recall", lambda m: m["extraction"]["recall"]),
        row("F1", lambda m: m["extraction"]["f1"]),
        row("Accuracy", lambda m: m["extraction"]["accuracy"]),
        row("Macro F1 over clause types present in at least one contract", lambda m: m["macro_f1_over_categories"]),
        ["TP / FP / FN / TN"] + [ratio(s[m], "extraction") for m in modes],
        row("Hallucinated-clause rate (FP / absent clause types)", lambda m: m["extraction"]["false_positive_rate"]),
        row("Span hit (found clauses with a verified quote on the expert span)", lambda m: m["span_hit"]),
        ["**First model reply (before verification, reflection, enforcement)**"] + [""] * len(modes),
        row("Precision", lambda m: m["extraction_before_verification"]["precision"]),
        row("Recall", lambda m: m["extraction_before_verification"]["recall"]),
        row("F1", lambda m: m["extraction_before_verification"]["f1"]),
        row("Hallucinated-clause rate", lambda m: m["extraction_before_verification"]["false_positive_rate"]),
        row("Quotes verified (first reply)", lambda m: m["quote_verified_rate_first_reply"]),
        row("Quotes verified (final)", lambda m: m["quote_verified_rate_final"]),
        ["Clause types revised by self-reflection / of which withdrawn"] + [f"{s[m]['self_reflection']['clauses_revised']} / {s[m]['self_reflection']['revised_and_withdrawn']}" for m in modes],
    ]
    if any(s[m].get("presence_check") for m in modes):
        rows += [
            ["**Presence check (one call per contract, after extraction)**"] + [""] * len(modes),
            row("F1 before the check", lambda m: (m.get("extraction_before_presence_check") or {}).get("f1")),
            row("Hallucinated-clause rate before the check", lambda m: (m.get("extraction_before_presence_check") or {}).get("false_positive_rate")),
            ["Clause types checked"] + [str((s[m].get("presence_check") or {}).get("checked", "n/a")) for m in modes],
            ["Withdrawn: correctly (CUAD absent) / wrongly (CUAD present)"] + [f"{(s[m].get('presence_check') or {}).get('withdrawn_fp', 'n/a')} / {(s[m].get('presence_check') or {}).get('withdrawn_tp', 'n/a')}" for m in modes],
            row("Check call: median seconds", lambda m: (m.get("presence_check") or {}).get("seconds_median"), 1),
            ["Check calls: input / output tokens (all contracts)"] + [f"{(s[m].get('presence_check') or {}).get('prompt_tokens', 'n/a')} / {(s[m].get('presence_check') or {}).get('output_tokens', 'n/a')}" for m in modes],
        ]
    rows += [
        ["**Context relevance (RAG Triad, from expert labels)**"] + [""] * len(modes),
        row("Context precision (share of chunks shown that overlap an expert span)", lambda m: m["context_precision"]),
        row("Context hit (at least one relevant chunk shown)", lambda m: m["context_hit"]),
        ["**Risk scoring (playbook on extraction vs playbook on expert labels)**"] + [""] * len(modes),
        row("Risk-flag precision", lambda m: m["risk_flags"]["precision"]),
        row("Risk-flag recall", lambda m: m["risk_flags"]["recall"]),
        row("Risk-flag F1", lambda m: m["risk_flags"]["f1"]),
        row("Risk score mean absolute error (0-100 scale)", lambda m: m["risk_score_mae"], 1),
        row("Risk band agreement", lambda m: m["risk_band_agreement"]),
        ["**Redlines**"] + [""] * len(modes),
        ["Drafted (amend / insert)"] + [f"{s[m]['redlines']['kinds'].get('amend', 0)} / {s[m]['redlines']['kinds'].get('insert', 0)}" for m in modes],
        row("Amendments whose passage is verified contract text", lambda m: m["redlines"]["amend_verified_rate"]),
        ["**Reliability**"] + [""] * len(modes),
        ["Clause types that failed (no usable answer)"] + [str(s[m]["reliability"]["clause_types_failed"]) for m in modes],
        ["Contracts with any error"] + [str(s[m]["reliability"]["contracts_with_errors"]) for m in modes],
        ["**Latency and cost per contract**"] + [""] * len(modes),
        row("Latency median (s, end to end)", lambda m: m["latency_seconds"]["median"], 1),
        row("Latency p95 (s)", lambda m: m["latency_seconds"]["p95"], 1),
        row("LLM calls", lambda m: m["llm_calls_per_contract"], 1),
        row("Input tokens", lambda m: m["input_tokens_per_contract"], 0),
        row("Output tokens (incl. thinking)", lambda m: m["output_tokens_per_contract"], 0),
        row("Estimated cost (USD)", lambda m: m["cost_usd_per_contract"], 4),
    ]
    judged = [m for m in modes if s[m].get("judge")]
    if judged:
        rows.append(["**LLM judge (model opinion, not ground truth)**"] + [""] * len(modes))
        rows.append(row("Faithfulness (claims supported by the excerpts)", lambda m: (m.get("judge") or {}).get("faithfulness")))
        rows.append(row("Answers with an unsupported claim", lambda m: (m.get("judge") or {}).get("answers_with_unsupported_claim")))
        rows.append(row("Answer relevance (1-5 mapped to 0-1)", lambda m: (m.get("judge") or {}).get("answer_relevance")))
        rows.append(row("Correctness vs CUAD expert text", lambda m: (m.get("judge") or {}).get("correctness")))
        rows.append(["Clauses judged"] + [str((s[m].get("judge") or {}).get("judged", "n/a")) for m in modes])
    for tag in sorted({t for m in modes for t in (s[m].get("judge_by_tag") or {})}):  # e.g. the OpenAI judge
        get = lambda m, key, tag=tag: ((m.get("judge_by_tag") or {}).get(tag) or {}).get(key)  # noqa: E731
        served = sorted({x for m in modes for x in (get(s[m], "served_models") or [])})
        rows.append([f"**LLM judge '{tag}' ({', '.join(served) or 'n/a'}; model opinion, not ground truth)**"] + [""] * len(modes))
        rows.append(row("Faithfulness (claims supported by the excerpts)", lambda m: get(m, "faithfulness")))
        rows.append(row("Answers with an unsupported claim", lambda m: get(m, "answers_with_unsupported_claim")))
        rows.append(row("Answer relevance (1-5 mapped to 0-1)", lambda m: get(m, "answer_relevance")))
        rows.append(row("Correctness vs CUAD expert text", lambda m: get(m, "correctness")))
        rows.append(["Clauses judged (judge errors)"] + [f"{get(s[m], 'judged') or 'n/a'} ({get(s[m], 'errors') or 0})" for m in modes])
    return table(["Metric"] + [NAMES[m] for m in modes], rows, "l" + "r" * len(modes))


def category_table(scores: dict) -> str:
    modes = [m for m in ("rag", "long_context") if m in scores["modes"]]
    categories = sorted({c for m in modes for c in scores["modes"][m]["per_category"]})
    rows = []
    for c in categories:
        cells = [c, str(scores["modes"][modes[0]]["per_category"][c]["support"])]
        for m in modes:
            e = scores["modes"][m]["per_category"].get(c, {})
            cells += [f(e.get("precision"), 2), f(e.get("recall"), 2), f(e.get("f1"), 2)]
        rows.append(cells)
    header = ["Clause type", "Present (gold)"] + [f"{NAMES[m]} {k}" for m in modes for k in ("P", "R", "F1")]
    return table(header, rows)


def rule_table(scores: dict) -> str:
    modes = [m for m in ("rag", "long_context") if m in scores["modes"]]
    rules = sorted({r for m in modes for r in scores["modes"][m]["risk_per_rule"]})
    rows = []
    for rule in rules:
        cells = [rule]
        for m in modes:
            c = scores["modes"][m]["risk_per_rule"].get(rule, {})
            cells.append(f"{c.get('tp', 0)} / {c.get('fp', 0)} / {c.get('fn', 0)} / {c.get('tn', 0)}")
        rows.append(cells)
    return table(["Playbook rule"] + [f"{NAMES[m]} TP / FP / FN / TN" for m in modes], rows)


def agreement_table(scores: dict) -> str | None:
    rows = []
    for m, s in scores["modes"].items():
        for name, a in [("second judge", s.get("judge_agreement"))] + sorted((s.get("judge_agreement_by_tag") or {}).items()):
            if not a:
                continue
            rows += agreement_rows(m, name, a)
    return table(["Judge consistency check", "Value"], rows, "lr") if rows else None


def agreement_rows(m: str, name: str, a: dict) -> list[list[str]]:
    return [
        [f"{NAMES[m]}: clauses judged by the main judge and the {name}", str(a["n"])],
        [f"The {name} (served model)", ", ".join(a["judge_b_served_models"]) or "n/a"],
        [f"Faithfulness, main judge / {name}", f"{f(a['faithfulness_a'])} / {f(a['faithfulness_b'])}"],
        ["Faithfulness mean absolute difference", f(a["faithfulness_mean_abs_diff"])],
        ["Agreement on 'has an unsupported claim'", f(a["unsupported_claim_agreement"])],
        ["Answer relevance mean absolute difference (0-1)", f(a["answer_relevance_mean_abs_diff"])],
        ["Correctness verdict agreement", f"{f(a['correctness_agreement'])} (n={a['correctness_n']})"],
    ]


def figure(scores: dict, out: Path) -> None:
    modes = [m for m in ("rag", "long_context") if m in scores["modes"]]
    metrics = [("Precision", lambda s: s["extraction"]["precision"]), ("Recall", lambda s: s["extraction"]["recall"]), ("F1", lambda s: s["extraction"]["f1"]),
               ("Span hit", lambda s: s["span_hit"]), ("Risk-flag F1", lambda s: s["risk_flags"]["f1"])]
    fig, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [3, 1.2, 1.2], "wspace": 0.45})
    width = 0.38
    for i, m in enumerate(modes):
        label, color = SERIES[m]
        xs = [j + (i - (len(modes) - 1) / 2) * width for j in range(len(metrics))]
        values = [getter(scores["modes"][m]) or 0 for _, getter in metrics]
        bars = ax.bar(xs, values, width=width - 0.04, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(metrics)), [n for n, _ in metrics])
    ax.set_ylim(0, 1.1)
    ax.set_title("Quality (CUAD expert labels)", fontsize=9)
    for axis, key, title, fmt in ((ax2, lambda s: s["latency_seconds"]["median"], "Median latency\nper contract (s)", "{:.1f}"),
                                  (ax3, lambda s: s["cost_usd_per_contract"], "Estimated cost\nper contract (USD)", "{:.4f}")):
        values = [key(scores["modes"][m]) or 0 for m in modes]
        bars = axis.bar([NAMES[m] for m in modes], values, color=[SERIES[m][1] for m in modes], width=0.6)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value, fmt.format(value), ha="center", va="bottom", fontsize=7)
        axis.set_title(title, fontsize=9)
        axis.set_ylim(0, max(values) * 1.15 if max(values) else 1)
        axis.tick_params(axis="x", labelsize=8)
    for axis in (ax, ax2, ax3):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        axis.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def comparison_table(baseline: dict, scores: dict) -> str:
    """Same contracts, two agent versions: what changed for each mode."""
    metrics = [
        ("Precision", lambda m: m["extraction"]["precision"], 3), ("Recall", lambda m: m["extraction"]["recall"], 3), ("F1", lambda m: m["extraction"]["f1"], 3),
        ("False positives", lambda m: m["extraction"]["fp"], 0), ("False negatives", lambda m: m["extraction"]["fn"], 0),
        ("Hallucinated-clause rate", lambda m: m["extraction"]["false_positive_rate"], 3), ("Span hit", lambda m: m["span_hit"], 3),
        ("Risk-flag F1", lambda m: m["risk_flags"]["f1"], 3), ("Risk score MAE", lambda m: m["risk_score_mae"], 1),
        ("LLM calls per contract", lambda m: m["llm_calls_per_contract"], 1), ("Estimated cost per contract (USD)", lambda m: m["cost_usd_per_contract"], 4),
    ]
    modes = [m for m in ("rag", "long_context") if m in scores["modes"] and m in baseline["modes"]]
    rows = []
    for label, getter, digits in metrics:
        cells = [label]
        for m in modes:
            a, b = getter(baseline["modes"][m]), getter(scores["modes"][m])
            cells += [f(a, digits) if isinstance(a, float) else str(a), f(b, digits) if isinstance(b, float) else str(b)]
        rows.append(cells)
    header = ["Metric"] + [f"{NAMES[m]} {run}" for m in modes for run in (baseline["run"], scores["run"])]
    return table(header, rows)


def main() -> int:
    run_dir = Path(sys.argv[1])
    baseline_name = sys.argv[sys.argv.index("--baseline") + 1] if "--baseline" in sys.argv else None
    scores = json.loads((run_dir / "scores.json").read_text())
    out = run_dir / "report"
    out.mkdir(exist_ok=True)
    header = ""
    if scores.get("model"):  # recorded by `cra agent score` from run.json
        prices = scores.get("pricing_per_million_usd") or {}
        header = (f"Generator model: {scores['model']}; cost at ${prices.get('input', 0):.2f} input / "
                  f"${prices.get('output', 0):.2f} output per million tokens (list prices, no cache discount).\n\n")
    (out / "summary.md").write_text(header + summary_table(scores))
    (out / "per_category.md").write_text(category_table(scores))
    (out / "risk_rules.md").write_text(rule_table(scores))
    agreement = agreement_table(scores)
    if agreement:
        (out / "judge_agreement.md").write_text(agreement)
    figure(scores, out / "rag_vs_long_context.svg")
    if baseline_name:
        baseline = json.loads((run_dir.parent / baseline_name / "scores.json").read_text())
        if set(baseline["documents"]) != set(scores["documents"]):
            raise SystemExit("the baseline run covers different contracts; a comparison table needs the same contracts")
        (out / f"vs_{baseline_name}.md").write_text(comparison_table(baseline, scores))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
