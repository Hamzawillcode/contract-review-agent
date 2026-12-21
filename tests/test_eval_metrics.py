"""Ranking metrics against values worked out by hand (the same examples are in the Phase 1.2 PDF)."""

import math

import numpy as np
import pytest

from contract_review.evaluation import metrics as m
from contract_review.evaluation.dataset import GroundTruth
from contract_review.evaluation.scoring import compute_metric, paired_difference, random_expectation

RANKED = ["x", "a", "y", "b"]
RELEVANT = {"a", "b"}


def test_recall_hit_precision_at_k():
    assert m.recall_at_k(RANKED, RELEVANT, 1) == 0.0
    assert m.recall_at_k(RANKED, RELEVANT, 3) == 0.5
    assert m.recall_at_k(RANKED, RELEVANT, 5) == 1.0  # K beyond the list length: nothing more to find
    assert m.hit_at_k(RANKED, RELEVANT, 1) == 0.0 and m.hit_at_k(RANKED, RELEVANT, 2) == 1.0
    assert m.precision_at_k(RANKED, RELEVANT, 4) == 0.5
    assert m.precision_at_k(RANKED, RELEVANT, 10) == 0.2  # divides by K, not by the 4 retrieved


def test_reciprocal_rank_with_and_without_cutoff():
    assert m.reciprocal_rank(RANKED, RELEVANT) == 0.5
    assert m.reciprocal_rank(["x", "y", "a"], {"a"}, k=2) == 0.0  # first relevant at rank 3 > cutoff 2
    assert m.reciprocal_rank(["x", "y", "a"], {"a"}, k=10) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(["x", "y"], {"a"}) == 0.0  # never retrieved
    assert m.first_relevant_rank(RANKED, RELEVANT) == 2


def test_ndcg_worked_example():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)  # relevant at ranks 2 and 4
    idcg = 1 / math.log2(2) + 1 / math.log2(3)  # both relevant at ranks 1 and 2
    assert m.dcg_at_k(RANKED, RELEVANT, 5) == pytest.approx(1.0616, abs=1e-4)
    assert m.ndcg_at_k(RANKED, RELEVANT, 5) == pytest.approx(dcg / idcg)
    assert m.ndcg_at_k(RANKED, RELEVANT, 5) == pytest.approx(0.6509, abs=1e-4)
    assert m.ndcg_at_k(["a", "b", "x"], RELEVANT, 3) == pytest.approx(1.0)  # perfect ranking
    # IDCG uses min(K, |R|) ideal positions: one relevant chunk at rank 1 is perfect at any K.
    assert m.ndcg_at_k(["a", "x"], {"a"}, 10) == pytest.approx(1.0)
    assert m.ndcg_at_k(["x", "y"], {"a"}, 10) == 0.0


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        m.recall_at_k(RANKED, set(), 5)  # undefined without relevant chunks
    with pytest.raises(ValueError):
        m.recall_at_k(["a", "a"], {"a"}, 5)  # duplicate ids would double-count
    with pytest.raises(ValueError):
        m.ndcg_at_k(RANKED, RELEVANT, 0)


def test_span_recall_counts_spans_not_chunks():
    # Span 1 was cut into chunks c1 + c2; span 2 lies in c5. Retrieving c2 alone already touches span 1.
    spans = [["c1", "c2"], ["c5"]]
    assert m.span_recall_at_k(["c2", "c9"], spans, 2) == 0.5
    assert m.span_recall_at_k(["c2", "c5"], spans, 2) == 1.0
    assert m.span_recall_at_k(["c2"], [["c1", "c2"], []], 5) == 0.5  # a span with no chunk counts as missed


def test_compute_metric_dispatch_matches_functions():
    truth = GroundTruth("d::Cat", "contract", "dev", "Cat", ("a", "b"), spans=({"chunk_ids": ["a"]}, {"chunk_ids": ["b"]}), n_spans=2)
    assert compute_metric("recall@3", RANKED, truth) == 0.5
    assert compute_metric("mrr@10", RANKED, truth) == 0.5
    assert compute_metric("ndcg@5", RANKED, truth) == pytest.approx(0.6509, abs=1e-4)
    assert compute_metric("span_recall@5", RANKED, truth) == 1.0
    with pytest.raises(ValueError):
        compute_metric("map@5", RANKED, truth)


def test_random_expectation_matches_simulation():
    n, r = 12, 2
    rng = np.random.default_rng(7)
    chunks = [f"c{i}" for i in range(n)]
    relevant = {"c0", "c1"}
    sims = {"recall@5": [], "hit@5": [], "mrr@10": [], "ndcg@5": []}
    for _ in range(20000):
        ranked = list(rng.permutation(chunks))
        sims["recall@5"].append(m.recall_at_k(ranked, relevant, 5))
        sims["hit@5"].append(m.hit_at_k(ranked, relevant, 5))
        sims["mrr@10"].append(m.reciprocal_rank(ranked, relevant, 10))
        sims["ndcg@5"].append(m.ndcg_at_k(ranked, relevant, 5))
    for name, values in sims.items():
        assert random_expectation(name, n, r) == pytest.approx(np.mean(values), abs=0.01), name
    assert random_expectation("recall@10", 4, 1) == 1.0  # a 4-chunk contract: top 10 holds everything


def test_cluster_bootstrap_is_deterministic_and_brackets_the_mean():
    values = [1, 0, 1, 1, 0, 0, 1, 0]
    clusters = ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"]
    first = m.cluster_bootstrap(values, clusters, n_resamples=500, seed=3)
    again = m.cluster_bootstrap(values, clusters, n_resamples=500, seed=3)
    assert first == again
    assert first.low <= first.mean <= first.high and first.mean == 0.5
    single = m.cluster_bootstrap([0.4, 0.6], ["d1", "d1"], n_resamples=100)
    assert single.low == single.high == pytest.approx(0.5)  # one cluster: no between-contract variation


def test_paired_difference_requires_same_queries_and_flags_significance():
    a = [{"query_id": f"q{i}", "cluster": f"d{i}", "recall@5": 0.0} for i in range(30)]
    b = [{"query_id": f"q{i}", "cluster": f"d{i}", "recall@5": 1.0} for i in range(30)]
    d = paired_difference(a, b, "recall@5", n_resamples=200)
    assert d["diff"] == 1.0 and d["significant"] and d["better"] == 30
    with pytest.raises(ValueError):
        paired_difference(a, b[:-1], "recall@5")
