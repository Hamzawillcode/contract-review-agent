"""Ranking metrics and confidence intervals. Pure functions, no I/O.

Notation for one query:
    ranked  the retrieved chunk ids, best first (no duplicates)
    R       the set of relevant chunk ids (never empty: queries without a relevant
            chunk are excluded before scoring, because the metrics are undefined)
    top_k   ranked[:k]

    Recall@K     = |top_k ∩ R| / |R|
    Hit@K        = 1 if |top_k ∩ R| > 0 else 0          (a.k.a. Success@K)
    Precision@K  = |top_k ∩ R| / K                       (K, not len(top_k): trec_eval convention)
    RR           = 1 / rank of the first relevant chunk in `ranked`, 0 if none was retrieved
    nDCG@K       = DCG@K / IDCG@K, with binary gains:
                   DCG@K  = sum_{i=1..K} rel_i / log2(i + 1)
                   IDCG@K = sum_{i=1..min(K, |R|)} 1 / log2(i + 1)   (all relevant chunks first)

A system's score is the MEAN over queries (so MRR = mean RR).

Worked example (also in tests/test_eval_metrics.py and the PDF): R = {a, b}, ranked = [x, a, y, b]
    Recall@1 = 0, Recall@3 = 1/2, Recall@5 = 2/2 = 1
    RR = 1/2
    DCG@5 = 1/log2(3) + 1/log2(5) = 0.6309 + 0.4307 = 1.0616
    IDCG@5 = 1/log2(2) + 1/log2(3) = 1 + 0.6309 = 1.6309
    nDCG@5 = 0.6509
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _check(ranked: Sequence[str], relevant: set[str] | frozenset[str], k: int | None = None) -> None:
    if not relevant:
        raise ValueError("relevant set is empty: the metric is undefined for this query")
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked list contains duplicate ids")
    if k is not None and k <= 0:
        raise ValueError("k must be positive")


def hits_in_top_k(ranked: Sequence[str], relevant: set[str], k: int) -> int:
    return sum(1 for chunk_id in ranked[:k] if chunk_id in relevant)


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    _check(ranked, relevant, k)
    return hits_in_top_k(ranked, relevant, k) / len(relevant)


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    _check(ranked, relevant, k)
    return 1.0 if hits_in_top_k(ranked, relevant, k) else 0.0


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    _check(ranked, relevant, k)
    return hits_in_top_k(ranked, relevant, k) / k


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int | None = None) -> float:
    """1 / rank of the first relevant chunk. With k (e.g. MRR@10), ranks beyond k score 0,
    so systems that return lists of different lengths are compared on equal terms."""
    _check(ranked, relevant, k)
    for rank, chunk_id in enumerate(ranked[:k] if k else ranked, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def first_relevant_rank(ranked: Sequence[str], relevant: set[str]) -> int | None:
    for rank, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return rank
    return None


def dcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return sum(1.0 / math.log2(rank + 1) for rank, chunk_id in enumerate(ranked[:k], start=1) if chunk_id in relevant)


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    _check(ranked, relevant, k)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg_at_k(ranked, relevant, k) / ideal


def span_recall_at_k(ranked: Sequence[str], span_chunk_ids: Sequence[Sequence[str]], k: int) -> float:
    """Fraction of expert answer SPANS touched by at least one chunk in the top k.

    Unlike chunk-level Recall@K, this does not change when a chunker cuts one span
    into two chunks, so it is the fairer number when chunkings are compared.
    Spans that overlap no chunk count as misses.
    """
    if not span_chunk_ids:
        raise ValueError("no spans")
    top = set(ranked[:k])
    return sum(1 for chunk_ids in span_chunk_ids if top.intersection(chunk_ids)) / len(span_chunk_ids)


# ---------------------------------------------------------------------- uncertainty
@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.low:.3f}, {self.high:.3f}]"


def cluster_bootstrap(values: Sequence[float], clusters: Sequence[str], n_resamples: int = 2000, seed: int = 0, confidence: float = 0.95) -> Interval:
    """Mean with a percentile bootstrap interval that resamples CLUSTERS (contracts), not queries.

    Queries of one contract are correlated (same drafting style, same chunking), so
    resampling individual queries would understate the uncertainty. Drawing contracts
    with replacement is equivalent to giving each contract a multinomial weight.
    For a paired comparison pass the per-query DIFFERENCES (system B - system A).
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("no values")
    if len(clusters) != values.size:
        raise ValueError("values and clusters must have the same length")
    names, index = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(index, weights=values, minlength=len(names))
    counts = np.bincount(index, minlength=len(names)).astype(float)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(names), np.full(len(names), 1.0 / len(names)), size=n_resamples)
    means = (weights @ sums) / (weights @ counts)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return Interval(float(values.mean()), float(low), float(high))
