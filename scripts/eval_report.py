"""Build the Phase 1.2 result tables and figures from finished runs.

    uv run --group docs python scripts/eval_report.py

Reads experiments/retrieval/runs/*, data/eval/cuad_retrieval_v1/ground_truth.jsonl and (for the
chunking analysis) chunk metadata from the database. Writes experiments/retrieval/report/:

    tables/*.md     Markdown tables, pasted into the PDF sources by `{{include ...}}` lines
    figures/*.svg   charts (vector graphics, so they stay sharp in the PDF)
    report.json     every number in the tables, machine-readable

Every number in the Phase 1.2 documents comes from here; nothing is typed in by hand.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments" / "retrieval" / "runs"
OUT = ROOT / "experiments" / "retrieval" / "report"
DATASET = ROOT / "data" / "eval" / "cuad_retrieval_v1"

SYSTEMS = ("bm25", "dense", "hybrid", "rerank")
LABEL = {"random": "Random ranking (expected)", "bm25": "A: BM25", "dense": "B: Dense (BGE)", "hybrid": "C: Hybrid (RRF)", "rerank": "D: Hybrid + cross-encoder"}
SHORT = {"bm25": "A BM25", "dense": "B Dense", "hybrid": "C Hybrid", "rerank": "D +Rerank", "random": "Random"}
# Reference categorical palette (dataviz skill), validated: blue, orange, aqua, yellow in fixed order.
COLOR = {"bm25": "#257de0", "dense": "#f47230", "hybrid": "#00b894", "rerank": "#f2a600", "random": "#9c9c9c"}
MARKER = {"bm25": "o", "dense": "s", "hybrid": "^", "rerank": "D", "random": "x"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# The optimization sequence on dev, in the order it was run. Each step compares B against A for
# one system. `decision` is what was decided; check_decisions() verifies it against the rule.
STEPS = [
    ("E01", "Query: template words removed (`category_description`)", "E00-baseline", "E01-formulation-description", "rerank", "kept"),
    ("E01", "(same change, hybrid C)", "E00-baseline", "E01-formulation-description", "hybrid", "kept"),
    ("E02", "Query: category name only", "E01-formulation-description", "E02-formulation-name", "rerank", "rejected"),
    ("E10", "BM25 k1 = 0.5, b = 1.0 (best of 20-point grid)", "E10-bm25-grid_k1-1.2_b-0.75", "E10-bm25-grid_k1-0.5_b-1.0", "bm25", "rejected"),
    ("E11", "BM25 keeps negations (no, not)", "E01-formulation-description", "E11-bm25-stopwords_stopwords-en_keep_negations", "bm25", "rejected"),
    ("E11", "BM25 removes no stopwords", "E01-formulation-description", "E11-bm25-stopwords_stopwords-none", "bm25", "component only"),
    ("E13", "(same change, full pipeline D)", "E01-formulation-description", "E13-bm25-no-stopwords-pipeline", "rerank", "rejected"),
    ("E12", "BM25 without stemming", "E01-formulation-description", "E12-bm25-no-stemming", "bm25", "rejected"),
    ("E20", "Dense without BGE query instruction", "E01-formulation-description", "E20-dense-no-instruction", "dense", "rejected"),
    ("E30", "RRF k = 10 (best of 1, 10, 30, 100)", "E01-formulation-description", "E30-rrf-k_rrf_k-10", "hybrid", "rejected"),
    ("E31", "RRF dense weight 0.5 (best of 0.5, 0.75, 1.5)", "E01-formulation-description", "E31-rrf-weights_dense_weight-0.5", "hybrid", "rejected"),
    ("E32", "Candidate depth BM25 10 / dense 100 (best of 9)", "E01-formulation-description", "E32-candidate-depth_bm25_top_k-10_dense_top_k-100", "hybrid", "rejected"),
    ("E40", "Cross-encoder pool 50 instead of 30", "E01-formulation-description", "E40-rerank-candidates_candidates-50", "rerank", "rejected"),
    ("E40", "Cross-encoder pool 20 instead of 30 (latency)", "E01-formulation-description", "E40-rerank-candidates_candidates-20", "rerank", "kept (latency)"),
    ("E40", "Cross-encoder pool 10 instead of 30 (latency)", "E01-formulation-description", "E40-rerank-candidates_candidates-10", "rerank", "rejected (latency)"),
]
FINAL = {"baseline": "E90-baseline__test-contract", "optimized": "E91-optimized__test-contract"}
CORPUS = {"baseline": "E95-corpus-baseline__test-corpus", "optimized": "E96-corpus-optimized__test-corpus"}


def run_dir(name: str, split: str = "dev", setting: str = "contract") -> Path:
    path = RUNS / (name if "__" in name else f"{name}__{split}-{setting}")
    if not (path / "summary.json").exists():
        raise SystemExit(f"missing run: {path.relative_to(ROOT)}")
    return path


def summary(path: Path) -> dict:
    return json.loads((path / "summary.json").read_text())["systems"]


def fmt_ci(entry: dict | None, digits: int = 3) -> str:
    if entry is None:
        return "n/a"
    return f"{entry['mean']:.{digits}f} <small>[{entry['low']:.{digits}f}, {entry['high']:.{digits}f}]</small>"


def md_table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- tables
def system_table(path: Path, metrics: list[str], with_ci: bool = True, include_random: bool = True) -> str:
    s = summary(path)
    header = ["Configuration"] + [m.replace("@", "@") for m in metrics] + ["Median ms", "p95 ms"]
    rows = []
    for system in (["random"] if include_random else []) + list(SYSTEMS):
        if system not in s:
            continue
        e = s[system]
        cells = [fmt_ci(e[m]) if with_ci else (f"{e[m]['mean']:.3f}" if e[m] else "n/a") for m in metrics]
        latency = ["–", "–"] if system == "random" else [f"{e['latency_ms']['median']:.1f}", f"{e['latency_ms']['p95']:.1f}"]
        rows.append([LABEL[system]] + cells + latency)
    return md_table(header, rows)


def steps_table(report: dict) -> str:
    from contract_review.evaluation.experiment import load_run
    from contract_review.evaluation.scoring import paired_difference

    cache: dict[str, dict] = {}

    def rows_of(name: str, system: str):
        if name not in cache:
            cache[name] = load_run(run_dir(name))
        return [r for r in cache[name]["rows"] if r["system"] == system]

    rows, records = [], []
    for exp, change, a, b, system, decision in STEPS:
        diffs = {m: paired_difference(rows_of(a, system), rows_of(b, system), m) for m in ("recall@5", "mrr@10", "ndcg@5")}
        records.append({"experiment": exp, "change": change, "a": a, "b": b, "system": system, "decision": decision, "diffs": diffs})
        cell = lambda d: f"{d['diff']:+.3f} <small>[{d['low']:+.3f}, {d['high']:+.3f}]</small>" + (" *" if d["significant"] else "")
        rows.append([exp, change, SHORT[system], f"{diffs['recall@5']['a']:.3f} → {diffs['recall@5']['b']:.3f}",
                     cell(diffs["recall@5"]), cell(diffs["mrr@10"]), cell(diffs["ndcg@5"]), decision])
    report["steps"] = records
    check_decisions(records)
    return md_table(["Exp.", "Change (one factor)", "System", "Recall@5", "Δ Recall@5", "Δ MRR@10", "Δ nDCG@5", "Decision"], rows, "lllrrrrl")


def check_decisions(records: list[dict]) -> None:
    """Verify every decision against the rules fixed before the results were seen.

    Quality rule: keep iff Recall@5 improves significantly and no guard (MRR@10, nDCG@5) drops
    significantly. Latency rule, for a change whose purpose is only to cut cost ("(latency)"):
    keep iff none of Recall@5, MRR@10, nDCG@5 drops significantly.
    """
    drops = lambda d, metrics: any(d[m]["significant"] and d[m]["diff"] < 0 for m in metrics)
    for r in records:
        d = r["diffs"]
        if r["decision"].endswith("(latency)"):
            passes = not drops(d, ("recall@5", "mrr@10", "ndcg@5"))
            if r["decision"].startswith("kept") != passes:
                raise SystemExit(f"{r['experiment']} {r['change']}: decision {r['decision']!r} contradicts the latency rule")
            continue
        passes = d["recall@5"]["significant"] and d["recall@5"]["diff"] > 0 and not drops(d, ("mrr@10", "ndcg@5"))
        if r["decision"] == "kept" and not passes:
            raise SystemExit(f"{r['experiment']} {r['system']}: marked kept but fails the rule")
        if r["decision"] == "rejected" and passes:
            raise SystemExit(f"{r['experiment']} {r['system']}: marked rejected but passes the rule")


def per_category_table(path: Path, metric: str = "recall@5") -> tuple[str, dict]:
    import csv

    with (path / "per_category.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    by_cat: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_cat[r["category"]][r["system"]] = r
    order = sorted(by_cat, key=lambda c: -float(by_cat[c]["rerank"][metric]))
    table_rows = []
    for cat in order:
        d = by_cat[cat]
        best = max(SYSTEMS, key=lambda s: float(d[s][metric]))
        cells = []
        for s in ["random", *SYSTEMS]:
            value = f"{float(d[s][metric]):.2f}"
            cells.append(f"**{value}**" if s == best else value)
        table_rows.append([cat, d["bm25"]["queries"]] + cells)
    table = md_table(["Category", "Queries", "Random", "A", "B", "C", "D"], [[r[0], str(r[1]), *r[2:]] for r in table_rows])
    data = {cat: {s: float(by_cat[cat][s][metric]) for s in ["random", *SYSTEMS]} | {"queries": int(by_cat[cat]["bm25"]["queries"])} for cat in order}
    return table, data


def latency_table(paths: dict[str, Path]) -> str:
    rows = []
    for label, path in paths.items():
        meta = json.loads((path / "run.json").read_text())
        stage = meta["timing"]["stage_latency"]
        load = meta["timing"]["load_seconds"]
        rows.append([label, f"{stage['bm25']['median']:.1f} / {stage['bm25']['p95']:.1f}", f"{stage['dense']['median']:.1f} / {stage['dense']['p95']:.1f}",
                     f"{stage['fusion']['median']:.2f}", f"{stage['rerank']['median']:.0f} / {stage['rerank']['p95']:.0f}",
                     f"{stage['counts_mean']['reranked']:.1f}", f"{stage['truncated_pairs_total']}",
                     f"{load.get('embedding_model', 0):.1f} / {load.get('cross_encoder', 0):.1f}", f"{meta['timing']['cold_first_query_ms']:.0f}"])
    return md_table(["Run", "BM25 ms (median / p95)", "Dense ms", "RRF ms", "Rerank ms", "Pairs reranked (mean)", "Truncated pairs",
                     "Model load s (BGE / CE)", "Cold first query ms"], rows)


def rerank_effect_table(path: Path, n: int = 5) -> tuple[str, dict]:
    """Categories where D (cross-encoder) differs most from C (hybrid) in Recall@5."""
    import csv

    with (path / "per_category.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    by_cat: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_cat[r["category"]][r["system"]] = r
    delta = {c: float(d["rerank"]["recall@5"]) - float(d["hybrid"]["recall@5"]) for c, d in by_cat.items()}
    order = sorted(delta, key=delta.get)
    picked = order[-n:][::-1] + order[:n]
    table_rows = []
    for cat in picked:
        d = by_cat[cat]
        table_rows.append([cat, d["hybrid"]["queries"], f"{float(d['random']['recall@5']):.2f}", f"{float(d['bm25']['recall@5']):.2f}",
                           f"{float(d['dense']['recall@5']):.2f}", f"{float(d['hybrid']['recall@5']):.2f}", f"{float(d['rerank']['recall@5']):.2f}",
                           f"{delta[cat]:+.2f}"])
    data = {cat: delta[cat] for cat in picked}
    return md_table(["Category (dev)", "Queries", "Random", "A", "B", "C", "D", "D − C"], table_rows), data


def bm25_grid_table(report: dict) -> str:
    """E10: BM25 Recall@5 (MRR@10) for every (k1, b) on dev."""
    k1s, bs = ("0.5", "0.9", "1.2", "1.6", "2.0"), ("0.25", "0.5", "0.75", "1.0")
    grid = {}
    for k1 in k1s:
        for b in bs:
            e = summary(run_dir(f"E10-bm25-grid_k1-{k1}_b-{b}"))["bm25"]
            grid[(k1, b)] = (e["recall@5"]["mean"], e["mrr@10"]["mean"])
    best = max(grid, key=lambda key: grid[key][0])
    rows = []
    for k1 in k1s:
        cells = []
        for b in bs:
            r5, mrr = grid[(k1, b)]
            text = f"{r5:.3f} <small>({mrr:.3f})</small>"
            if (k1, b) == ("1.2", "0.75"):
                text += " ◆"
            if (k1, b) == best:
                text = f"**{text}**"
            cells.append(text)
        rows.append([f"k1 = {k1}"] + cells)
    report["bm25_grid"] = {f"k1={k1},b={b}": {"recall@5": v[0], "mrr@10": v[1]} for (k1, b), v in grid.items()}
    return md_table(["BM25 Recall@5 (MRR@10)"] + [f"b = {b}" for b in bs], rows)


def sweep_table(variants: list[tuple[str, str]], system: str, report: dict, key: str) -> str:
    """One row per variant: Recall@5, MRR@10, nDCG@5 of `system`, and the paired Recall@5 change vs the first row."""
    from contract_review.evaluation.experiment import load_run
    from contract_review.evaluation.scoring import paired_difference

    base_rows = [r for r in load_run(run_dir(variants[0][1]))["rows"] if r["system"] == system]
    rows, records = [], {}
    for label, name in variants:
        e = summary(run_dir(name))[system]
        if name == variants[0][1]:
            change = "reference"
        else:
            other = [r for r in load_run(run_dir(name))["rows"] if r["system"] == system]
            d = paired_difference(base_rows, other, "recall@5")
            change = f"{d['diff']:+.3f} <small>[{d['low']:+.3f}, {d['high']:+.3f}]</small>" + (" *" if d["significant"] else "")
        records[label] = {m: e[m]["mean"] for m in ("recall@5", "mrr@10", "ndcg@5")}
        rows.append([label, f"{e['recall@5']['mean']:.3f}", f"{e['mrr@10']['mean']:.3f}", f"{e['ndcg@5']['mean']:.3f}", change])
    report[key] = records
    return md_table(["Variant", "Recall@5", "MRR@10", "nDCG@5", "Δ Recall@5 vs reference"], rows)


# ---------------------------------------------------------------------- figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_recall_at_k(path: Path, out: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    s = summary(path)
    ks = [1, 3, 5, 10]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ends = {}
    for system in ["random", *SYSTEMS]:
        ys = [s[system][f"recall@{k}"]["mean"] for k in ks]
        ax.plot(ks, ys, color=COLOR[system], marker=MARKER[system], markersize=5, linewidth=2 if system != "random" else 1.2,
                linestyle="--" if system == "random" else "-")
        ends[system] = ys[-1]
    # Direct labels at the line ends, pushed apart so they never overlap (min gap 0.045).
    placed: list[float] = []
    for system in sorted(ends, key=ends.get, reverse=True):
        y = ends[system]
        if placed and placed[-1] - y < 0.045:
            y = placed[-1] - 0.045
        placed.append(y)
        ax.annotate(f"{SHORT[system]} {ends[system]:.2f}", xy=(ks[-1], ends[system]), xytext=(ks[-1] + 0.45, y), va="center", fontsize=8, color=TEXT,
                    arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.6, shrinkA=0, shrinkB=3))
    ax.set_xticks(ks)
    ax.set_xlabel("K (chunks returned)", fontsize=8, color=TEXT2)
    ax.set_ylabel("Recall@K", fontsize=8, color=TEXT2)
    ax.set_ylim(0, 1)
    ax.set_xlim(0.6, 13.2)
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_quality_latency(base: Path, opt: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    sb, so = summary(base), summary(opt)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for system in SYSTEMS:
        x0, y0 = sb[system]["latency_ms"]["median"], sb[system]["recall@5"]["mean"]
        x1, y1 = so[system]["latency_ms"]["median"], so[system]["recall@5"]["mean"]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=COLOR[system], lw=1.2))
        ax.scatter([x0], [y0], s=36, facecolors="white", edgecolors=COLOR[system], linewidths=1.6, marker=MARKER[system], zorder=3)
        ax.scatter([x1], [y1], s=40, color=COLOR[system], edgecolors="white", linewidths=1.2, marker=MARKER[system], zorder=4)
        left_label = system == "dense"  # B's label would sit on C's baseline marker
        ax.annotate(SHORT[system], (x1, y1), xytext=(-7, 4) if left_label else (7, 4), textcoords="offset points", fontsize=8, color=TEXT,
                    ha="right" if left_label else "left")
    ax.set_xscale("log")
    ax.set_xlabel("Median latency per query, ms (log scale; warm, Apple M4 / MPS)", fontsize=8, color=TEXT2)
    ax.set_ylabel("Recall@5", fontsize=8, color=TEXT2)
    ax.set_title("Test split: hollow = Phase 1.1 baseline, filled = optimized configuration", fontsize=9.5, color=TEXT, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_per_category(data: dict, out: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    cats = list(data)[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 0.2 * len(cats) + 1.0))
    for i, cat in enumerate(cats):
        values = [data[cat][s] for s in SYSTEMS]
        ax.plot([min(values), max(values)], [i, i], color="#d0d0d0", linewidth=1, zorder=1)
        ax.scatter([data[cat]["random"]], [i], marker="|", color=COLOR["random"], s=40, zorder=2)
        for s in SYSTEMS:
            ax.scatter([data[cat][s]], [i], color=COLOR[s], marker=MARKER[s], s=18, edgecolors="white", linewidths=0.6, zorder=3)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([f"{c} ({data[c]['queries']})" for c in cats], fontsize=6.8, color=TEXT)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Recall@5 (number of test queries in brackets; gray bar = random ranking)", fontsize=7.5, color=TEXT2)
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
    handles = [plt.Line2D([], [], color=COLOR[s], marker=MARKER[s], linestyle="", markersize=5, label=SHORT[s]) for s in SYSTEMS]
    ax.legend(handles=handles, loc="lower right", fontsize=7, frameon=False)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, len(cats) - 0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_steps(records: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(records) + 0.9))
    for i, r in enumerate(reversed(records)):
        d = r["diffs"]["recall@5"]
        kept = r["decision"].startswith("kept")
        color = COLOR["bm25"] if kept else "#8c8c8c"
        ax.plot([d["low"], d["high"]], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.scatter([d["diff"]], [i], color=color, s=22, zorder=3, edgecolors="white", linewidths=0.8)
        ax.annotate(r["decision"], (max(d["high"], 0) + 0.004, i), va="center", fontsize=6.8, color=TEXT2)
    labels = [f"{r['experiment']} {SHORT[r['system']]}: {r['change'].replace('`', '')}" for r in reversed(records)]
    labels = [label if len(label) <= 62 else label[:60] + "…" for label in labels]
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks(range(len(records)))
    ax.set_yticklabels(labels, fontsize=6.8, color=TEXT)
    ax.set_xlabel("Paired change in dev Recall@5 (95% contract-bootstrap interval)", fontsize=7.5, color=TEXT2)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_rerank_pool(paths: dict[int, Path], out: Path) -> dict:
    import matplotlib.pyplot as plt

    sizes = sorted(paths)
    recall = [summary(paths[n])["rerank"]["recall@5"]["mean"] for n in sizes]
    mrr = [summary(paths[n])["rerank"]["mrr@10"]["mean"] for n in sizes]
    rerank_ms = [json.loads((paths[n] / "run.json").read_text())["timing"]["stage_latency"]["rerank"]["median"] for n in sizes]
    hybrid = summary(paths[sizes[0]])["hybrid"]["recall@5"]["mean"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    left.plot(sizes, recall, color=COLOR["rerank"], marker=MARKER["rerank"], linewidth=2, label="D Recall@5")
    left.plot(sizes, mrr, color=COLOR["bm25"], marker=MARKER["bm25"], linewidth=2, label="D MRR@10")
    left.axhline(hybrid, color=COLOR["hybrid"], linestyle="--", linewidth=1.2)
    left.annotate("C (no rerank) Recall@5", (sizes[-1], hybrid), xytext=(0, -10), textcoords="offset points", ha="right", fontsize=7, color=TEXT2)
    for ys, name in ((recall, "Recall@5"), (mrr, "MRR@10")):
        left.annotate(name, (sizes[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=TEXT)
    left.set_xlabel("Candidates re-scored", fontsize=7.5, color=TEXT2)
    left.set_title("Quality (dev)", fontsize=8.5, color=TEXT, loc="left")
    right.plot(sizes, rerank_ms, color=TEXT2, marker="o", linewidth=2)
    for x, y in zip(sizes, rerank_ms):
        right.annotate(f"{y:.0f}", (x, y), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7, color=TEXT)
    right.set_xlabel("Candidates re-scored", fontsize=7.5, color=TEXT2)
    right.set_title("Cross-encoder time, median ms", fontsize=8.5, color=TEXT, loc="left")
    right.set_ylim(0, max(rerank_ms) * 1.2)
    for ax in (left, right):
        _style(ax)
        ax.set_xticks(sizes)
    left.set_xlim(sizes[0] - 2, sizes[-1] + 14)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {"sizes": sizes, "recall@5": recall, "mrr@10": mrr, "rerank_ms": rerank_ms, "hybrid_recall@5": hybrid}


def fig_outcomes(counts: dict[str, dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    parts = [("hit", "Relevant chunk in top 5", "#257de0"), ("ranked_below_k", "Relevant chunk below rank 5", "#84b9f3"), ("not_retrieved", "No relevant chunk in the returned list", "#cccccc")]
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    systems = list(SYSTEMS)[::-1]
    for i, system in enumerate(systems):
        total = counts[system]["queries"]
        left = 0.0
        for key, _, color in parts:
            share = counts[system]["outcomes"].get(key, 0) / total
            ax.barh(i, share, left=left, color=color, edgecolor="white", linewidth=2, height=0.6)
            if share > 0.06:
                ax.text(left + share / 2, i, f"{share:.0%}", ha="center", va="center", fontsize=7.5, color="white" if key == "hit" else TEXT)
            left += share
    ax.set_yticks(range(len(systems)))
    ax.set_yticklabels([LABEL[s] for s in systems], fontsize=7.5, color=TEXT)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts]
    ax.legend(handles, [p[1] for p in parts], ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.22))
    _style(ax)
    ax.grid(visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------- analyses
def failure_analysis(path: Path, truths: dict, report: dict) -> tuple[str, str, dict]:
    from contract_review.evaluation import analysis
    from contract_review.evaluation.experiment import load_run

    run = load_run(path)
    counts, confusions = {}, {}
    for system in SYSTEMS:
        rows = analysis.classify(run["results"], truths, system, 5)
        counts[system] = analysis.outcome_counts(rows)
        confusions[system] = analysis.top1_confusions(rows, truths)
    header = ["Configuration", "Queries", "Hit (top 5)", "Below rank 5", "Not in the returned list", "Misses with a split span",
              "Misses with more than 5 relevant chunks", "Reranker demoted / promoted"]
    rows = []
    for system in SYSTEMS:
        c = counts[system]
        o = c["outcomes"]
        demote = f"{c['flags_all']['reranker_demoted']} / {c['flags_all']['reranker_promoted']}" if system == "rerank" else "–"
        rows.append([LABEL[system], str(c["queries"]), str(o.get("hit", 0)), str(o.get("ranked_below_k", 0)), str(o.get("not_retrieved", 0)),
                     str(c["flags_among_misses"]["split_span"]), str(c["flags_among_misses"]["many_relevant"]), demote])
    outcome_md = md_table(header, rows)
    conf_rows = []
    for system in SYSTEMS:
        kinds = confusions[system]["top1_wrong"]
        top = "; ".join(f"{p['query']} → {p['retrieved_label']} ({p['count']})" for p in confusions[system]["top_pairs"][:4])
        conf_rows.append([LABEL[system], str(kinds.get("labelled_for_other_category", 0)), str(kinds.get("unlabelled_chunk", 0)), top])
    conf_md = md_table(["Configuration", "Top-1 is another category's clause", "Top-1 is unlabelled", "Most frequent confusions (query → label of the top-1 chunk)"], conf_rows, "lrrl")
    report["failures"] = {"counts": counts, "confusions": confusions}
    return outcome_md, conf_md, counts


def chunking_analysis(path: Path, truths: dict, report: dict) -> str:
    from contract_review.config import load_settings
    from contract_review.evaluation import analysis
    from contract_review.evaluation.experiment import load_run
    from contract_review.storage.database import ChunkStore

    settings = load_settings(root=ROOT)
    store = ChunkStore.open(settings.database)
    try:
        with store.transaction() as cur:
            cur.execute("SELECT chunk_id, chunk_type, token_count FROM chunks")
            meta = {r["chunk_id"]: r for r in cur.fetchall()}
    finally:
        store.close()
    run = load_run(path)
    split = json.loads((path / "run.json").read_text())["eval"]["split"]
    contract_truths = [t for t in truths.values() if t.setting == "contract" and t.split == split and t.evaluable]
    relevant_ids = {cid for t in contract_truths for cid in t.relevant_chunk_ids}
    split_docs = {t.query_id.split("::")[0] for t in contract_truths}
    split_chunks = [m for cid, m in meta.items() if cid.split("#")[0] in split_docs]
    rel_types = Counter(meta[c]["chunk_type"] for c in relevant_ids)
    all_types = Counter(m["chunk_type"] for m in split_chunks)
    rows = analysis.classify(run["results"], truths, "rerank", 5)
    with_split = [r for r in rows if r["split_span"]]
    without = [r for r in rows if not r["split_span"]]
    hit = lambda rs: sum(r["outcome"] == "hit" for r in rs) / len(rs) if rs else float("nan")
    data = {
        "relevant_chunks": len(relevant_ids), "chunks_in_split": len(split_chunks),
        "relevant_type_share": {k: v / len(relevant_ids) for k, v in rel_types.items()},
        "all_type_share": {k: v / len(split_chunks) for k, v in all_types.items()},
        "relevant_tokens_median": statistics.median(meta[c]["token_count"] for c in relevant_ids),
        "all_tokens_median": statistics.median(m["token_count"] for m in split_chunks),
        "queries_with_split_span": len(with_split), "hit5_with_split_span": hit(with_split),
        "queries_without_split_span": len(without), "hit5_without_split_span": hit(without),
    }
    top1_tokens = {}
    for system in SYSTEMS:
        tokens = [meta[r.lists[system][0][0]]["token_count"] for r in run["results"] if r.lists.get(system)]
        top1_tokens[system] = statistics.median(tokens)
    data["top1_tokens_median"] = top1_tokens
    report["chunking"] = data
    rows_md = [
        ["Chunks in the test contracts / relevant to some query", f"{len(split_chunks):,} / {len(relevant_ids):,}"],
        ["Median tokens: all chunks / relevant chunks", f"{data['all_tokens_median']:.0f} / {data['relevant_tokens_median']:.0f}"],
        ["Median tokens of the top-1 chunk: " + ", ".join(SHORT[s] for s in SYSTEMS), " / ".join(f"{top1_tokens[s]:.0f}" for s in SYSTEMS)],
        ["Share of relevant chunks that are parts of a split clause (`clause_part`)", f"{data['relevant_type_share'].get('clause_part', 0):.1%} (all chunks: {data['all_type_share'].get('clause_part', 0):.1%})"],
        ["Share of relevant chunks that are a preamble", f"{data['relevant_type_share'].get('preamble', 0):.1%} (all chunks: {data['all_type_share'].get('preamble', 0):.1%})"],
        ["Queries with an expert span cut across chunks", f"{len(with_split)} of {len(rows)}"],
        ["D Hit@5 for queries with / without a split span", f"{data['hit5_with_split_span']:.3f} / {data['hit5_without_split_span']:.3f}"],
    ]
    return md_table(["Measurement (test split, optimized configuration)", "Value"], rows_md, "lr")


def dataset_table() -> str:
    card = json.loads((DATASET / "dataset_card.json").read_text())
    splits = ("train", "dev", "test")
    stats = card["per_split"]
    rows_spec = [
        ("Contracts", "contracts"),
        ("(contract, category) pairs", "category_pairs"),
        ("Pairs with the clause present = contract-setting queries", "present_pairs (contract queries)"),
        ("Pairs with the clause absent (not queries)", "absent_pairs (not queries)"),
        ("Expert answer spans", "answer_spans"),
        ("Spans wholly inside one chunk", "spans_inside_one_chunk"),
        ("Spans cut across 2+ chunks", "spans_split_across_chunks"),
        ("Spans overlapping no chunk (chunker gap)", "spans_matching_no_chunk"),
        ("Queries with no relevant chunk (excluded from metrics)", "contract_queries_without_relevant_chunk"),
        ("Corpus-setting queries with >= 1 relevant chunk", "corpus_queries_evaluable"),
    ]
    rows = []
    for label, key in rows_spec:
        values = [stats[sp][key] for sp in splits]
        rows.append([label] + [f"{v:,}" for v in values] + [f"{sum(values):,}"])
    rel = {sp: stats[sp]["relevant_chunks_per_contract_query (10 = 10+)"] for sp in splits}
    for bucket, label in (("1", "Queries with exactly 1 relevant chunk"), ("2", "... with 2"), ("3", "... with 3–9")):
        if bucket == "3":
            values = [sum(v for k, v in rel[sp].items() if 3 <= int(k) <= 9) for sp in splits]
        else:
            values = [rel[sp].get(bucket, 0) for sp in splits]
        rows.append([label] + [f"{v:,}" for v in values] + [f"{sum(values):,}"])
    values = [rel[sp].get("10", 0) for sp in splits]
    rows.append(["... with 10 or more"] + [f"{v:,}" for v in values] + [f"{sum(values):,}"])
    return md_table(["Measured on the dataset build", "train", "dev", "test", "all"], rows)


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "svg.fonttype": "none",
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.05})
    from contract_review.evaluation.dataset import load_ground_truth

    tables, figures = OUT / "tables", OUT / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    contract_metrics = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "ndcg@5", "ndcg@10"]

    (tables / "dataset.md").write_text(dataset_table())
    (tables / "dev_baseline.md").write_text(system_table(run_dir("E00-baseline"), contract_metrics))
    (tables / "dev_formulation.md").write_text(system_table(run_dir("E01-formulation-description"), contract_metrics))
    (tables / "dev_formulation_name.md").write_text(system_table(run_dir("E02-formulation-name"), contract_metrics, include_random=False))
    (tables / "dev_latency.md").write_text(latency_table({"Dev, baseline (E00)": run_dir("E00-baseline"), "Dev, rewritten query (E01)": run_dir("E01-formulation-description")}))
    for name, key in (("E00-baseline", "dev_baseline_rerank_effect"), ("E01-formulation-description", "dev_formulation_rerank_effect")):
        table, data = rerank_effect_table(run_dir(name))
        (tables / f"{key}.md").write_text(table)
        report[key] = data
    (tables / "dev_steps.md").write_text(steps_table(report))
    (tables / "dev_bm25_grid.md").write_text(bm25_grid_table(report))
    e01 = "E01-formulation-description"
    (tables / "dev_bm25_text.md").write_text(sweep_table(
        [("Snowball stemming + English stopwords (default)", e01), ("Keep negations (no, not)", "E11-bm25-stopwords_stopwords-en_keep_negations"),
         ("No stopword removal", "E11-bm25-stopwords_stopwords-none"), ("No stemming", "E12-bm25-no-stemming")], "bm25", report, "bm25_text"))
    (tables / "dev_dense.md").write_text(sweep_table(
        [("BGE with query instruction, HNSW settings (default)", e01), ("No query instruction", "E20-dense-no-instruction"),
         ("Exact search forced (`exact_search = true`)", "E21-dense-exact")], "dense", report, "dense_variants"))
    (tables / "dev_fusion.md").write_text(sweep_table(
        [("RRF k = 60, weights 1 / 1, depth 50 / 50 (default)", e01)]
        + [(f"RRF k = {k}", f"E30-rrf-k_rrf_k-{k}") for k in (1, 10, 30, 100)]
        + [(f"Dense weight {w}", f"E31-rrf-weights_dense_weight-{w}") for w in ("0.5", "0.75", "1.5")]
        + [(f"Depth BM25 {a} / dense {b}", f"E32-candidate-depth_bm25_top_k-{a}_dense_top_k-{b}") for a in (10, 20, 100) for b in (10, 20, 100)],
        "hybrid", report, "fusion_variants"))
    (tables / "dev_stopwords_pipeline.md").write_text(sweep_table(
        [("D, default stopwords (E01)", e01), ("D, no stopword removal (E13)", "E13-bm25-no-stopwords-pipeline")], "rerank", report, "stopwords_pipeline_rerank")
        + "\n" + sweep_table([("C, default stopwords (E01)", e01), ("C, no stopword removal (E13)", "E13-bm25-no-stopwords-pipeline")], "hybrid", report, "stopwords_pipeline_hybrid"))
    fig_steps(report["steps"], figures / "dev_steps.svg")

    pool = {5: "E40-rerank-candidates_candidates-5", 10: "E40-rerank-candidates_candidates-10", 20: "E40-rerank-candidates_candidates-20",
            30: "E01-formulation-description", 50: "E40-rerank-candidates_candidates-50"}
    report["rerank_pool"] = fig_rerank_pool({n: run_dir(name) for n, name in pool.items()}, figures / "dev_rerank_pool.svg")
    pool_rows = [[str(n), f"{report['rerank_pool']['recall@5'][i]:.3f}", f"{report['rerank_pool']['mrr@10'][i]:.3f}", f"{report['rerank_pool']['rerank_ms'][i]:.0f}"]
                 for i, n in enumerate(report["rerank_pool"]["sizes"])]
    (tables / "dev_rerank_pool.md").write_text(md_table(["Candidates re-scored", "D Recall@5", "D MRR@10", "Rerank stage median ms"], pool_rows))

    base, opt = run_dir(FINAL["baseline"]), run_dir(FINAL["optimized"])
    (tables / "test_baseline.md").write_text(system_table(base, contract_metrics))
    (tables / "test_optimized.md").write_text(system_table(opt, contract_metrics))
    (tables / "test_optimized_hits.md").write_text(system_table(opt, ["hit@1", "hit@5", "span_recall@5"], include_random=False))
    (tables / "test_latency.md").write_text(latency_table({"Test, baseline (E90)": base, "Test, optimized (E91)": opt}))
    fig_recall_at_k(opt, figures / "test_recall_at_k.svg", "Recall@K on the test split (optimized configuration)")
    fig_quality_latency(base, opt, figures / "test_quality_latency.svg")
    cat_table, cat_data = per_category_table(opt)
    (tables / "test_per_category.md").write_text(cat_table)
    report["per_category_test"] = cat_data
    fig_per_category(cat_data, figures / "test_per_category.svg", "Recall@5 per CUAD category, test split (optimized configuration)")

    from contract_review.evaluation.experiment import load_run
    from contract_review.evaluation.scoring import paired_difference

    final_rows = []
    run_b, run_o = load_run(base), load_run(opt)
    report["test_baseline_vs_optimized"] = {}
    for system in SYSTEMS:
        rb = [r for r in run_b["rows"] if r["system"] == system]
        ro = [r for r in run_o["rows"] if r["system"] == system]
        cells = []
        for metric in ("recall@5", "mrr@10", "ndcg@5"):
            d = paired_difference(rb, ro, metric)
            report["test_baseline_vs_optimized"].setdefault(system, {})[metric] = d
            cells.append(f"{d['a']:.3f} → {d['b']:.3f} ({d['diff']:+.3f} <small>[{d['low']:+.3f}, {d['high']:+.3f}]</small>)")
        final_rows.append([LABEL[system]] + cells)
    (tables / "test_baseline_vs_optimized.md").write_text(md_table(["Configuration", "Recall@5", "MRR@10", "nDCG@5"], final_rows))

    within = []
    for a, b in (("bm25", "dense"), ("bm25", "hybrid"), ("hybrid", "rerank"), ("bm25", "rerank")):
        cells = []
        for metric in ("recall@5", "mrr@10", "ndcg@5"):
            d = paired_difference([r for r in run_o["rows"] if r["system"] == a], [r for r in run_o["rows"] if r["system"] == b], metric)
            cells.append(f"{d['diff']:+.3f} <small>[{d['low']:+.3f}, {d['high']:+.3f}]</small>" + (" *" if d["significant"] else ""))
            report.setdefault("test_within_optimized", {})[f"{b}-{a}:{metric}"] = d
        within.append([f"{SHORT[b]} vs {SHORT[a]}"] + cells)
    (tables / "test_system_differences.md").write_text(md_table(["Comparison (B − A, test, optimized query)", "Δ Recall@5", "Δ MRR@10", "Δ nDCG@5"], within))

    truths = load_ground_truth(DATASET)
    outcome_md, conf_md, counts = failure_analysis(opt, truths, report)
    (tables / "test_failure_outcomes.md").write_text(outcome_md)
    (tables / "test_failure_confusions.md").write_text(conf_md)
    fig_outcomes(counts, figures / "test_failure_outcomes.svg")
    (tables / "test_chunking.md").write_text(chunking_analysis(opt, truths, report))

    # Dev vs test, same configurations. Dev "optimized": A/B/C from E01 (the pool size does not affect them),
    # D from E40 with 20 candidates, i.e. exactly the configuration E91 ran on test.
    dev_base, dev_opt_abc, dev_opt_d = summary(run_dir("E00-baseline")), summary(run_dir("E01-formulation-description")), \
        summary(run_dir("E40-rerank-candidates_candidates-20"))
    test_base, test_opt = summary(base), summary(opt)
    dvt_rows, dvt = [], {}
    for system in ["random", *SYSTEMS]:
        d_opt = (dev_opt_d if system == "rerank" else dev_opt_abc)[system]
        cells = []
        for label, entry in (("dev_baseline", dev_base[system]), ("test_baseline", test_base[system]), ("dev_optimized", d_opt), ("test_optimized", test_opt[system])):
            cells.append(f"{entry['recall@5']['mean']:.3f}")
            dvt.setdefault(system, {})[label] = entry["recall@5"]["mean"]
        dvt_rows.append([LABEL[system]] + cells)
    report["dev_vs_test_recall@5"] = dvt
    (tables / "dev_vs_test.md").write_text(md_table(["Recall@5", "Dev, baseline (E00)", "Test, baseline (E90)", "Dev, optimized (E01 / E40)", "Test, optimized (E91)"], dvt_rows))

    corpus_metrics = ["precision@1", "precision@5", "precision@10", "recall@30", "mrr@10", "ndcg@10"]
    for key, name in CORPUS.items():
        (tables / f"test_corpus_{key}.md").write_text(system_table(run_dir(name), corpus_metrics))
    run_cb, run_co = load_run(run_dir(CORPUS["baseline"])), load_run(run_dir(CORPUS["optimized"]))
    corpus_rows = []
    for system in SYSTEMS:
        cells = []
        for metric in ("precision@1", "precision@5", "mrr@10", "ndcg@10"):
            d = paired_difference([r for r in run_cb["rows"] if r["system"] == system], [r for r in run_co["rows"] if r["system"] == system], metric)
            report.setdefault("test_corpus_baseline_vs_optimized", {}).setdefault(system, {})[metric] = d
            cells.append(f"{d['a']:.3f} → {d['b']:.3f} ({d['diff']:+.3f} <small>[{d['low']:+.3f}, {d['high']:+.3f}]</small>)" + (" *" if d["significant"] else ""))
        corpus_rows.append([LABEL[system]] + cells)
    (tables / "test_corpus_baseline_vs_optimized.md").write_text(md_table(["Configuration (corpus setting, 40 queries)", "Precision@1", "Precision@5", "MRR@10", "nDCG@10"], corpus_rows))
    ann = json.loads((RUNS / "E97-ann-check__all-corpus" / "ann.json").read_text())
    ann_rows = []
    for scope, entry in [("Whole corpus (34,264 vectors)", ann)] + [(f"Filtered to the {name}", e) for name, e in ann.get("filtered", {}).items()]:
        ann_rows.append([scope, "exact (`exact_search = true`)", "1.000", "1.000", "0", f"{entry['exact']['median_ms']:.1f}"])
        for ef, e in entry["hnsw"].items():
            ann_rows.append(["", f"HNSW, ef_search = {ef}", f"{e['ann_recall@10']['mean']:.3f}", f"{e['ann_recall@50']['mean']:.3f}",
                             str(e["ann_recall@10"]["queries_with_loss"]), f"{e['median_ms']:.1f}"])
    report["ann"] = {k: v for k, v in ann.items() if k != "environment"}
    (tables / "ann_check.md").write_text(md_table(["Scope", "Search", "ANN recall@10", "ANN recall@50", "Queries losing ≥1 of the exact top 10", "Median ms (Python + SQL)"],
                                                  ann_rows, "llrrrr"))
    plan_rows = [[scope, str(p["documents"]), p["plan"]] for scope, p in ann["plans"].items()]
    (tables / "ann_plans.md").write_text(md_table(["Filter", "Contracts", "Plan PostgreSQL chose"], plan_rows, "lrl"))

    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(f"wrote {len(list(tables.glob('*.md')))} tables and {len(list(figures.glob('*.svg')))} figures to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
