"""Reciprocal Rank Fusion: the maths, weights, ties and invalid input."""

import pytest

from contract_review.retrieval.fusion import reciprocal_rank_fusion


def test_worked_example_from_the_docs():
    fused = reciprocal_rank_fusion({"bm25": ["A", "B", "C"], "dense": ["C", "A", "D"]}, k=60)
    assert [f.item_id for f in fused] == ["A", "C", "B", "D"]
    scores = {f.item_id: f.score for f in fused}
    assert scores["A"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["C"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["B"] == pytest.approx(1 / 62)
    assert scores["D"] == pytest.approx(1 / 63)
    a = fused[0]
    assert a.rank == 1 and a.contributions == {"bm25": (1, pytest.approx(1 / 61)), "dense": (2, pytest.approx(1 / 62))}


def test_weights_change_the_order():
    fused = reciprocal_rank_fusion({"bm25": ["A", "B", "C"], "dense": ["C", "A", "D"]}, k=60, weights={"dense": 2.0})
    assert [f.item_id for f in fused] == ["C", "A", "D", "B"]
    assert fused[0].score == pytest.approx(1 / 63 + 2 / 61)


def test_zero_weight_ignores_a_list_but_keeps_its_items():
    fused = reciprocal_rank_fusion({"bm25": ["A", "B"], "dense": ["C"]}, weights={"dense": 0.0})
    assert [f.item_id for f in fused][:2] == ["A", "B"] and fused[-1].item_id == "C" and fused[-1].score == 0.0


def test_ties_are_broken_deterministically():
    # X is 1st in bm25 only, Y is 1st in dense only: equal RRF score and equal best rank -> id order.
    fused = reciprocal_rank_fusion({"bm25": ["X"], "dense": ["Y"]})
    assert [f.item_id for f in fused] == ["X", "Y"]
    assert reciprocal_rank_fusion({"dense": ["Y"], "bm25": ["X"]})[0].item_id == "X"


def test_k_flattens_rank_differences():
    small_k = reciprocal_rank_fusion({"a": ["1", "2"]}, k=0)
    large_k = reciprocal_rank_fusion({"a": ["1", "2"]}, k=1000)
    assert small_k[0].score / small_k[1].score == pytest.approx(2.0)  # 1/1 vs 1/2
    assert large_k[0].score / large_k[1].score == pytest.approx(1002 / 1001)


def test_edge_cases():
    assert reciprocal_rank_fusion({"bm25": [], "dense": []}) == []
    assert [f.item_id for f in reciprocal_rank_fusion({"only": ["b", "a", "c"]})] == ["b", "a", "c"]
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"bm25": ["A", "A"]})
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"bm25": ["A"]}, k=-1)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"bm25": ["A"]}, weights={"dense": 1.0})
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"bm25": ["A"]}, weights={"bm25": -1.0})
