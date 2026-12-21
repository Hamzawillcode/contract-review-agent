"""Evaluation dataset building, ground-truth isolation, and the runner (with fake retrievers)."""

import dataclasses
import inspect

import pytest

from contract_review.evaluation import runner as runner_module
from contract_review.evaluation.dataset import (
    FORMULATIONS,
    EvalQuery,
    GroundTruth,
    build_dataset,
    load_ground_truth,
    load_queries,
    write_dataset,
)
from contract_review.evaluation.runner import run_queries, run_query
from contract_review.evaluation.splits import SplitManifest
from contract_review.retrieval.fusion import reciprocal_rank_fusion
from contract_review.retrieval.hybrid import HybridRetriever
from tests.helpers import make_hit
from tests.test_eval_labels import CONTEXT, LAW_END, LAW_START, TERM, make_entry, question

TITLE_A, TITLE_B = "ACME_2020-EX-10-SUPPLY AGREEMENT", "BETA_2019-EX-10-LICENSE AGREEMENT"
DOC_A, DOC_B = "cuad-acme-2020-ex-10-supply-agreement", "cuad-beta-2019-ex-10-license-agreement"
MANIFEST = SplitManifest("test-split", 1, "hand-made", {"train": (), "dev": (TITLE_A,), "test": (TITLE_B,)})


def chunk_rows(document_id: str, bounds: list[tuple[int, int]]) -> list[dict]:
    return [
        {"document_id": document_id, "chunk_id": f"{document_id}#c{i:04d}", "chunk_index": i, "char_start": s, "char_end": e, "text": CONTEXT[s:e]}
        for i, (s, e) in enumerate(bounds)
    ]


BOUNDS = [(0, TERM[0] - 1), (TERM[0], TERM[1]), (TERM[1] + 1, LAW_END), (LAW_END + 1, len(CONTEXT))]


@pytest.fixture
def dataset():
    entries = [
        make_entry(TITLE_A, {"Category 03": [(LAW_START, LAW_END)], "Category 07": [TERM, (LAW_START, LAW_END)]}),
        make_entry(TITLE_B, {"Category 03": [(LAW_START, LAW_END)]}),
    ]
    return build_dataset(entries, MANIFEST, chunk_rows(DOC_A, BOUNDS) + chunk_rows(DOC_B, BOUNDS))


def test_dataset_queries_and_ground_truth(dataset):
    contract = [q for q in dataset.queries if q.setting == "contract"]
    assert sorted(q.query_id for q in contract) == [f"{DOC_A}::Category 03", f"{DOC_A}::Category 07", f"{DOC_B}::Category 03"]
    law = dataset.ground_truth[f"{DOC_A}::Category 03"]
    assert law.relevant_chunk_ids == (f"{DOC_A}#c0002",) and law.n_candidates == 4 and law.split == "dev"
    two_spans = dataset.ground_truth[f"{DOC_A}::Category 07"]
    assert two_spans.relevant_chunk_ids == (f"{DOC_A}#c0001", f"{DOC_A}#c0002") and two_spans.n_spans == 2
    # Corpus setting: one query per (split, category); relevant = that category's chunks in that split only.
    corpus_dev = dataset.ground_truth["corpus::dev::Category 03"]
    assert corpus_dev.relevant_chunk_ids == (f"{DOC_A}#c0002",) and corpus_dev.n_candidates == 4
    assert not dataset.ground_truth["corpus::dev::Category 00"].evaluable  # no contract has it
    corpus_query = next(q for q in dataset.queries if q.query_id == "corpus::test::Category 03")
    assert corpus_query.document_ids == (DOC_B,)  # searches the split's contracts, no single-contract filter
    stats = dataset.card["per_split"]["dev"]
    assert stats["present_pairs (contract queries)"] == 2 and stats["absent_pairs (not queries)"] == 39


def test_chunk_offsets_are_verified_against_the_cuad_text():
    rows = chunk_rows(DOC_A, BOUNDS)
    rows[1]["text"] = rows[1]["text"].upper()  # a stored chunk that is not the exact CUAD slice
    with pytest.raises(ValueError, match="not the CUAD context slice"):
        build_dataset([make_entry(TITLE_A)], dataclasses.replace(MANIFEST, splits={"train": (), "dev": (TITLE_A,), "test": ()}), rows)


# ---------------------------------------------------------------------- ground-truth isolation
def test_eval_query_has_no_answer_information():
    fields = {f.name for f in dataclasses.fields(EvalQuery)}
    assert fields == {"query_id", "setting", "split", "category", "document_ids", "question", "description"}
    assert not fields & {"spans", "answers", "relevant_chunk_ids", "answer_start", "text"}


def test_query_and_ground_truth_files_are_separate(dataset, tmp_path):
    write_dataset(dataset, tmp_path)
    (tmp_path / "ground_truth.jsonl").unlink()  # the retriever side must not need it
    queries = load_queries(tmp_path, split="dev", setting="contract")
    assert len(queries) == 2 and all(isinstance(q, EvalQuery) for q in queries)
    raw = (tmp_path / "queries.jsonl").read_text()
    assert "relevant_chunk_ids" not in raw and "answer_start" not in raw and "spans" not in raw
    with pytest.raises(FileNotFoundError):
        load_ground_truth(tmp_path)


def test_answer_text_inside_a_query_is_rejected():
    leaky = make_entry(TITLE_A, {"Category 03": [(LAW_START, LAW_END)]})
    leaky["paragraphs"][0]["qas"][3]["question"] = question("Category 03", "Find: " + CONTEXT[LAW_START:LAW_END])
    with pytest.raises(ValueError, match="leakage"):
        build_dataset([leaky], dataclasses.replace(MANIFEST, splits={"train": (), "dev": (TITLE_A,), "test": ()}), chunk_rows(DOC_A, BOUNDS))


def test_runner_never_touches_ground_truth():
    source = inspect.getsource(runner_module)
    assert "GroundTruth" not in source and "load_ground_truth" not in source and "relevant_chunk_ids" not in source
    truth = GroundTruth("q", "contract", "dev", "Cat", ("a",))
    with pytest.raises(TypeError):
        run_query(FakeService(), truth, ["bm25"], "cuad_question")


def test_query_formulations_are_derived_from_the_cuad_question_only():
    query = EvalQuery("d::Governing Law", "contract", "dev", "Governing Law", ("d",), question("Governing Law", "Which law governs?"), "Which law governs?")
    assert query.text("cuad_question") == query.question
    assert query.text("category_description") == "Governing Law. Which law governs?"
    assert query.text("category_name") == "Governing Law"
    assert set(FORMULATIONS) == {"cuad_question", "category_description", "category_name"}
    with pytest.raises(ValueError):
        query.text("llm_paraphrase")


# ---------------------------------------------------------------------- runner with fake retrievers
class FakeRetriever:
    def __init__(self, ids, stage):
        self.ids, self.stage, self.calls = ids, stage, []

    def search(self, query, top_k, document_ids=None):
        self.calls.append((query, top_k, tuple(document_ids or ())))
        return [make_hit(cid, **{f"{self.stage}_rank": r, f"{self.stage}_score": 1.0 / r}) for r, cid in enumerate(self.ids[:top_k], start=1)]


class ReversingReranker:
    last_seconds, last_truncated = 0.001, 0

    def rerank(self, query, hits, top_k=None):
        return [dataclasses.replace(h, rerank_rank=i, rerank_score=float(-i)) for i, h in enumerate(reversed(hits), start=1)][:top_k]


class FakeService:
    def __init__(self, candidates: int = 3):
        from contract_review.config import load_settings

        base = load_settings()
        self.settings = dataclasses.replace(base, rerank=dataclasses.replace(base.rerank, candidates=candidates))
        self.bm25 = FakeRetriever(["d#a", "d#b", "d#c"], "bm25")
        self.dense = FakeRetriever(["d#c", "d#d", "d#a", "d#e"], "dense")
        self.hybrid = HybridRetriever(self.bm25, self.dense, self.settings.hybrid)
        self.reranker = ReversingReranker()
        self.load_seconds = {}

    def warm_up(self, method):
        pass


QUERY = EvalQuery("d::Cat", "contract", "dev", "Cat", ("d",), question("Cat"), "Some description")


def test_runner_lists_are_consistent_across_configurations():
    service = FakeService(candidates=3)
    result = run_query(service, QUERY, ["bm25", "dense", "hybrid", "rerank"], "cuad_question")
    ids = {s: [cid for cid, _ in hits] for s, hits in result.lists.items()}
    assert ids["bm25"] == ["d#a", "d#b", "d#c"] and ids["dense"] == ["d#c", "d#d", "d#a", "d#e"]
    hybrid = service.settings.hybrid
    fused = reciprocal_rank_fusion({"bm25": ids["bm25"], "dense": ids["dense"]}, k=hybrid.rrf_k, weights={"bm25": hybrid.bm25_weight, "dense": hybrid.dense_weight})
    assert ids["hybrid"] == [item.item_id for item in fused]  # RRF of exactly the A and B lists
    assert set(ids["rerank"]) == set(ids["hybrid"][:3])  # D re-orders exactly C's first `candidates` chunks
    assert ids["rerank"] == list(reversed(ids["hybrid"][:3]))
    # A, B and C come from ONE hybrid call, so they saw the same query text and the same contract filter.
    assert len(service.bm25.calls) == len(service.dense.calls) == 1
    assert service.bm25.calls[0][2] == ("d",)
    assert result.system_ms("rerank") == pytest.approx(result.system_ms("hybrid") + result.ms["rerank"])
    assert result.system_ms("hybrid") == pytest.approx(result.ms["bm25"] + result.ms["dense"] + result.ms["fusion"])


def test_runner_uses_the_chosen_formulation_and_warms_up():
    service = FakeService()
    results, timings = run_queries(service, [QUERY, dataclasses.replace(QUERY, query_id="d::Other")], ["bm25"], "category_name", warmup=1)
    assert [r.query_id for r in results] == ["d::Cat", "d::Other"]
    assert service.bm25.calls[0][0] == "Cat"  # category_name formulation was sent, not the full question
    assert timings.warmup_queries == 1 and timings.measured_queries == 2 and timings.cold_first_query_ms is not None
    with pytest.raises(ValueError):
        run_queries(service, [QUERY], ["bm25", "colbert"])


# ---------------------------------------------------------------------- experiment configs
def test_sweep_expands_to_one_run_per_combination(tmp_path):
    from contract_review.evaluation.experiment import apply_overrides, load_experiments

    path = tmp_path / "grid.toml"
    path.write_text(
        '[experiment]\nid = "E10"\nname = "bm25-grid"\n[eval]\nsplit = "dev"\nsystems = ["bm25"]\n'
        '[overrides.bm25]\nstemmer = "english"\n[sweep]\n"bm25.k1" = [0.9, 1.2]\n"bm25.b" = [0.5, 0.75]\n'
    )
    configs = load_experiments(path)
    assert [c.name for c in configs] == ["bm25-grid_k1-0.9_b-0.5", "bm25-grid_k1-0.9_b-0.75", "bm25-grid_k1-1.2_b-0.5", "bm25-grid_k1-1.2_b-0.75"]
    assert configs[1].overrides == {"bm25": {"stemmer": "english", "k1": 0.9, "b": 0.75}}
    assert len({c.run_name for c in configs}) == 4  # every variant gets its own run directory
    from contract_review.config import load_settings

    base = load_settings()
    tuned = apply_overrides(base, configs[1].overrides)
    assert (tuned.bm25.k1, tuned.bm25.b) == (0.9, 0.75) and base.bm25.k1 == 1.2  # the base settings are untouched
    with pytest.raises(ValueError):
        apply_overrides(base, {"bm25": {"k2": 1.0}})


def test_bm25_stopword_options_keep_negations():
    from contract_review.config import Bm25Settings
    from contract_review.retrieval.bm25 import Bm25Analyzer

    text = "Licensee shall not sue and no party may assign"
    assert "not" not in Bm25Analyzer(Bm25Settings(stopwords="en")).tokenize(text)
    kept = Bm25Analyzer(Bm25Settings(stopwords="en_keep_negations")).tokenize(text)
    assert "not" in kept and "no" in kept and "and" not in kept
    with pytest.raises(ValueError):
        Bm25Analyzer(Bm25Settings(stopwords="english"))  # unknown names are rejected, not silently ignored
