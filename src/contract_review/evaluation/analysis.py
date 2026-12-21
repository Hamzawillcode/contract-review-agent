"""Failure analysis: WHY a query missed, measured from offsets and labels (not guessed).

For one system and cutoff K, every evaluable query gets exactly one outcome:

    hit              at least one relevant chunk in the top K
    not_retrieved    no relevant chunk anywhere in the system's ranked list
    ranked_below_k   a relevant chunk is in the list, but the first one is below rank K

and descriptive flags that explain hard cases:

    many_relevant    |R| > K, so Recall@K cannot reach 1 even with a perfect ranking
    split_span       an expert span is cut across two or more chunks
    reranker_demoted (rerank only) a relevant chunk was in the hybrid top K but the
                     cross-encoder pushed every relevant chunk out of the top K

Confusions: when the top-1 chunk is not relevant, we look up whether CUAD's experts
labelled that chunk for a DIFFERENT category of the same contract (for example the
query "Uncapped Liability" returning the "Cap On Liability" clause). That separates
"related but wrong clause" from "chunk nobody labelled".
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from contract_review.evaluation.dataset import GroundTruth
from contract_review.evaluation.runner import QueryResult


def outcome(ranked: Sequence[str], relevant: set[str], k: int) -> str:
    first = next((rank for rank, cid in enumerate(ranked, start=1) if cid in relevant), None)
    if first is None:
        return "not_retrieved"
    return "hit" if first <= k else "ranked_below_k"


def classify(results: Iterable[QueryResult], truths: dict[str, GroundTruth], system: str, k: int = 5) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        truth = truths[result.query_id]
        if not truth.evaluable or system not in result.lists:
            continue
        relevant = set(truth.relevant_chunk_ids)
        ranked = [cid for cid, _ in result.lists[system]]
        row = {
            "query_id": result.query_id,
            "category": truth.category,
            "outcome": outcome(ranked, relevant, k),
            "many_relevant": len(relevant) > k,
            "split_span": any(s["chunk_ids"] and not s["contained_in"] for s in truth.spans),
            "n_candidates": truth.n_candidates,
            "top1": ranked[0] if ranked else None,
        }
        if system == "rerank" and "hybrid" in result.lists:
            hybrid_top = {cid for cid, _ in result.lists["hybrid"][:k]}
            row["reranker_demoted"] = bool(hybrid_top & relevant) and row["outcome"] != "hit"
            row["reranker_promoted"] = not (hybrid_top & relevant) and row["outcome"] == "hit"
        rows.append(row)
    return rows


def outcome_counts(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(r["outcome"] for r in rows)
    flags = {flag: sum(1 for r in rows if r.get(flag)) for flag in ("many_relevant", "split_span", "reranker_demoted", "reranker_promoted")}
    misses = [r for r in rows if r["outcome"] != "hit"]
    return {
        "queries": len(rows),
        "outcomes": dict(counts),
        "flags_all": flags,
        "flags_among_misses": {flag: sum(1 for r in misses if r.get(flag)) for flag in ("many_relevant", "split_span", "reranker_demoted")},
    }


def label_index(truths: dict[str, GroundTruth]) -> dict[str, set[str]]:
    """chunk_id -> categories whose expert spans overlap it (contract setting)."""
    index: dict[str, set[str]] = defaultdict(set)
    for truth in truths.values():
        if truth.setting == "contract":
            for chunk_id in truth.relevant_chunk_ids:
                index[chunk_id].add(truth.category)
    return index


def top1_confusions(rows: Sequence[dict[str, Any]], truths: dict[str, GroundTruth]) -> dict[str, Any]:
    """For queries whose top-1 chunk is not relevant: what did the experts label that chunk as?"""
    labels = label_index(truths)
    pairs: Counter[tuple[str, str]] = Counter()
    kinds = Counter()
    for row in rows:
        truth = truths[row["query_id"]]
        top1 = row["top1"]
        if top1 is None or top1 in truth.relevant_chunk_ids:
            continue
        other = labels.get(top1, set()) - {truth.category}
        if other:
            kinds["labelled_for_other_category"] += 1
            for category in other:
                pairs[(truth.category, category)] += 1
        else:
            kinds["unlabelled_chunk"] += 1
    return {"top1_wrong": dict(kinds), "top_pairs": [{"query": q, "retrieved_label": c, "count": n} for (q, c), n in pairs.most_common(15)]}
