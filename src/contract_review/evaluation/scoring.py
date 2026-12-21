"""Score a run against ground truth, and summarise.

This is the ONLY place where retrieval output meets ground truth.

Metrics per setting (definitions in metrics.py):
    contract  Recall@1/3/5/10, Hit@1/5, MRR@10, nDCG@5/10, SpanRecall@5
    corpus    Precision@1/5/10, Recall@30, MRR@10, nDCG@10

Primary decision metric for tuning (declared before any result was seen): contract
setting, dev split, Recall@5. Reason: the generator in later phases will read the
top 5 chunks per clause category, and evidence missing from those 5 cannot be
recovered downstream. MRR@10 and nDCG@5 are guard rails: a change is not kept if
either drops significantly.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from contract_review.evaluation import metrics as m
from contract_review.evaluation.dataset import GroundTruth
from contract_review.evaluation.runner import QueryResult

CONTRACT_METRICS = ("recall@1", "recall@3", "recall@5", "recall@10", "hit@1", "hit@5", "mrr@10", "ndcg@5", "ndcg@10", "span_recall@5")
CORPUS_METRICS = ("precision@1", "precision@5", "precision@10", "recall@30", "mrr@10", "ndcg@10")
PRIMARY_METRIC = "recall@5"
GUARD_METRICS = ("mrr@10", "ndcg@5")


def metric_names(setting: str) -> tuple[str, ...]:
    return CONTRACT_METRICS if setting == "contract" else CORPUS_METRICS


def compute_metric(name: str, ranked: Sequence[str], truth: GroundTruth) -> float:
    relevant = set(truth.relevant_chunk_ids)
    kind, _, k_text = name.partition("@")
    k = int(k_text)
    if kind == "recall":
        return m.recall_at_k(ranked, relevant, k)
    if kind == "hit":
        return m.hit_at_k(ranked, relevant, k)
    if kind == "precision":
        return m.precision_at_k(ranked, relevant, k)
    if kind == "mrr":
        return m.reciprocal_rank(ranked, relevant, k)
    if kind == "ndcg":
        return m.ndcg_at_k(ranked, relevant, k)
    if kind == "span_recall":
        return m.span_recall_at_k(ranked, [s["chunk_ids"] for s in truth.spans], k)
    raise ValueError(f"unknown metric {name!r}")


def score_results(results: Iterable[QueryResult], truths: dict[str, GroundTruth], setting: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """One row per (query, system). Queries without any relevant chunk are skipped and counted."""
    names = metric_names(setting)
    rows: list[dict[str, Any]] = []
    skipped = {"no_relevant_chunk": 0}
    for result in results:
        truth = truths.get(result.query_id)
        if truth is None:
            raise KeyError(f"no ground truth for {result.query_id}: the run and the dataset do not match")
        if not truth.evaluable:
            skipped["no_relevant_chunk"] += 1
            continue
        for system, hits in result.lists.items():
            ranked = [chunk_id for chunk_id, _ in hits]
            row = {
                "query_id": result.query_id,
                "cluster": result.query_id.split("::")[0] if setting == "contract" else result.query_id,
                "category": truth.category,
                "system": system,
                "n_relevant": len(truth.relevant_chunk_ids),
                "n_candidates": truth.n_candidates,
                "n_retrieved": len(ranked),
                "first_relevant_rank": m.first_relevant_rank(ranked, set(truth.relevant_chunk_ids)),
                "latency_ms": result.system_ms(system),
            }
            for name in names:
                row[name] = compute_metric(name, ranked, truth)
            rows.append(row)
    return rows, skipped


# ---------------------------------------------------------------------- random baseline
def random_expectation(name: str, n: int, r: int) -> float:
    """Expected metric value when the n searchable chunks (r of them relevant) are ranked uniformly at random."""
    kind, _, k_text = name.partition("@")
    k = int(k_text)
    depth = min(k, n)
    if kind == "recall":
        return depth / n
    if kind == "hit":
        return 1.0 - math.comb(n - r, depth) / math.comb(n, depth)
    if kind == "precision":
        return r * depth / (n * k)
    if kind == "mrr":  # P(first relevant at rank i) = C(n-i, r-1) / C(n, r)
        total = math.comb(n, r)
        return sum((1.0 / i) * math.comb(n - i, r - 1) / total for i in range(1, min(k, n - r + 1) + 1))
    if kind == "ndcg":  # each position is relevant with probability r/n (linearity of expectation)
        expected_dcg = sum((r / n) / math.log2(i + 1) for i in range(1, depth + 1))
        ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, r) + 1))
        return expected_dcg / ideal
    return float("nan")  # span_recall: depends on how spans map to chunks; not computed


def random_rows(truths: Iterable[GroundTruth], setting: str, query_ids: set[str]) -> list[dict[str, Any]]:
    rows = []
    for truth in truths:
        if truth.query_id not in query_ids or not truth.evaluable:
            continue
        row = {
            "query_id": truth.query_id,
            "cluster": truth.query_id.split("::")[0] if setting == "contract" else truth.query_id,
            "category": truth.category, "system": "random", "n_relevant": len(truth.relevant_chunk_ids),
            "n_candidates": truth.n_candidates, "n_retrieved": truth.n_candidates, "first_relevant_rank": None, "latency_ms": 0.0,
        }
        for name in metric_names(setting):
            row[name] = random_expectation(name, truth.n_candidates, len(truth.relevant_chunk_ids))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------- summaries
def summarize(rows: Sequence[dict[str, Any]], setting: str, n_resamples: int = 2000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Per system: mean and 95% contract-cluster bootstrap interval of every metric, plus latency."""
    by_system: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_system[row["system"]].append(row)
    summary = {}
    for system, items in by_system.items():
        clusters = [r["cluster"] for r in items]
        entry: dict[str, Any] = {"queries": len(items), "contracts": len(set(clusters))}
        for name in metric_names(setting):
            values = [r[name] for r in items]
            if any(isinstance(v, float) and math.isnan(v) for v in values):
                entry[name] = None
                continue
            interval = m.cluster_bootstrap(values, clusters, n_resamples, seed)
            entry[name] = {"mean": interval.mean, "low": interval.low, "high": interval.high}
        latencies = np.array([r["latency_ms"] for r in items])
        entry["latency_ms"] = {
            "median": float(np.median(latencies)), "p95": float(np.percentile(latencies, 95)),
            "mean": float(latencies.mean()), "max": float(latencies.max()),
        }
        entry["mean_retrieved"] = float(np.mean([r["n_retrieved"] for r in items]))
        summary[system] = entry
    return summary


def per_category(rows: Sequence[dict[str, Any]], setting: str) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["system"], row["category"])].append(row)
    out = []
    for (system, category), items in sorted(groups.items()):
        entry = {"system": system, "category": category, "queries": len(items)}
        for name in metric_names(setting):
            entry[name] = float(np.mean([r[name] for r in items]))
        out.append(entry)
    return out


def stage_latency(results: Sequence[QueryResult]) -> dict[str, Any]:
    """Median / p95 per stage and the candidate counts, from the recorded (warm) queries."""
    stages = sorted({stage for r in results for stage in r.ms})
    out: dict[str, Any] = {}
    for stage in stages:
        values = np.array([r.ms[stage] for r in results if stage in r.ms])
        out[stage] = {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)), "mean": float(values.mean())}
    counts = sorted({key for r in results for key in r.counts})
    out["counts_mean"] = {key: float(np.mean([r.counts[key] for r in results if key in r.counts])) for key in counts}
    out["truncated_pairs_total"] = int(sum(r.counts.get("truncated_pairs", 0) for r in results))
    return out


def paired_difference(rows_a: Sequence[dict], rows_b: Sequence[dict], metric: str, n_resamples: int = 2000, seed: int = 0) -> dict[str, Any]:
    """B - A on the queries both contain, with a contract-cluster bootstrap 95% interval."""
    a = {r["query_id"]: r for r in rows_a}
    b = {r["query_id"]: r for r in rows_b}
    common = sorted(a.keys() & b.keys())
    if len(common) != len(a) or len(common) != len(b):
        raise ValueError(f"the two runs cover different queries ({len(a)} vs {len(b)}, {len(common)} shared)")
    diffs = [b[q][metric] - a[q][metric] for q in common]
    interval = m.cluster_bootstrap(diffs, [a[q]["cluster"] for q in common], n_resamples, seed)
    return {
        "metric": metric, "queries": len(common), "a": float(np.mean([a[q][metric] for q in common])),
        "b": float(np.mean([b[q][metric] for q in common])), "diff": interval.mean, "low": interval.low, "high": interval.high,
        "better": sum(1 for d in diffs if d > 0), "worse": sum(1 for d in diffs if d < 0), "same": sum(1 for d in diffs if d == 0),
        "significant": interval.low > 0 or interval.high < 0,
    }
