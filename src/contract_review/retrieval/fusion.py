"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

    RRF(chunk) = sum over lists L containing the chunk of  weight_L / (k + rank_L(chunk))

Only RANKS are used, never the raw scores. That is the point: a BM25 score
of 14.2 and a cosine similarity of 0.83 are on unrelated scales, so adding
them would be meaningless, but "1st in BM25" and "3rd in dense" are
comparable. A chunk missing from a list simply gets no contribution from it.

Worked example (k = 60, equal weights):
    BM25 ranking : A, B, C          dense ranking : C, A, D
    A: 1/61 + 1/62 = 0.03252        (1st + 2nd)
    C: 1/63 + 1/61 = 0.03227        (3rd + 1st)
    B: 1/62        = 0.01613
    D: 1/63        = 0.01587
    fused order  : A, C, B, D

This module is pure Python with no I/O, so it can be tested by hand.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FusedItem:
    item_id: str
    rank: int  # 1-based position in the fused list
    score: float  # RRF score (NOT comparable with BM25 or cosine scores)
    # Per input list: (rank in that list, contribution weight / (k + rank)).
    contributions: dict[str, tuple[int, float]] = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[str]],
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[FusedItem]:
    """Fuse ranked id lists (best first). Returns every id that appears in any list.

    Ties (equal RRF score) are broken deterministically: first by the best rank
    the item achieved in any list, then by item id.
    """
    if k < 0:
        raise ValueError("RRF k must be >= 0")
    weights = dict(weights or {})
    for name in weights:
        if name not in ranked_lists:
            raise ValueError(f"weight given for unknown list {name!r}")
    scores: dict[str, float] = {}
    contributions: dict[str, dict[str, tuple[int, float]]] = {}
    best_rank: dict[str, int] = {}
    for name, ids in ranked_lists.items():
        weight = float(weights.get(name, 1.0))
        if weight < 0:
            raise ValueError(f"weight for {name!r} must be >= 0")
        if len(set(ids)) != len(ids):
            raise ValueError(f"list {name!r} contains duplicate ids")
        for rank, item_id in enumerate(ids, start=1):
            contribution = weight / (k + rank)
            scores[item_id] = scores.get(item_id, 0.0) + contribution
            contributions.setdefault(item_id, {})[name] = (rank, contribution)
            best_rank[item_id] = min(best_rank.get(item_id, rank), rank)
    order = sorted(scores, key=lambda item_id: (-scores[item_id], best_rank[item_id], item_id))
    return [
        FusedItem(item_id=item_id, rank=position, score=scores[item_id], contributions=contributions[item_id])
        for position, item_id in enumerate(order, start=1)
    ]
