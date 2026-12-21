"""BM25: analyzer, the Lucene formula checked by hand, filtering, edge cases, persistence."""

import math

import pytest

from contract_review.config import Bm25Settings
from contract_review.retrieval.bm25 import Bm25Analyzer, Bm25Index, Bm25Retriever, StaleIndexError

PLAIN = Bm25Settings(stemmer="", stopwords="")  # tokens = lowercase words, so the maths is easy to follow
ROWS = [
    ("d0#c0000", "d0", "termin agreement"),
    ("d1#c0000", "d1", "govern law delawar"),
    ("d2#c0000", "d2", "termin notic termin"),
]


def lucene_bm25(tf: int, df: int, n_docs: int, doc_len: int, avg_len: float, k1: float = 1.2, b: float = 0.75) -> float:
    idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
    return idf * tf / (tf + k1 * (1 - b + b * doc_len / avg_len))


def test_analyzer_lowercases_removes_stopwords_and_stems():
    analyzer = Bm25Analyzer(Bm25Settings())
    assert analyzer.tokenize("The Agreement may be TERMINATED upon notice") == ["agreement", "may", "termin", "upon", "notic"]
    assert len({analyzer.tokenize(w)[0] for w in ("terminate", "termination", "terminated", "terminating")}) == 1
    # Known behaviour: the Lucene English stopword list includes "not" and "no".
    assert analyzer.tokenize("Licensee shall not assign") == ["license", "shall", "assign"]


def test_scores_match_the_lucene_formula_by_hand():
    index = Bm25Index.build(ROWS, Bm25Analyzer(PLAIN), PLAIN, corpus_fingerprint="fp")
    results = dict(index.search(["termin"], top_k=10))
    avg_len = (2 + 3 + 3) / 3
    assert results["d0#c0000"] == pytest.approx(lucene_bm25(tf=1, df=2, n_docs=3, doc_len=2, avg_len=avg_len), rel=1e-6)
    assert results["d2#c0000"] == pytest.approx(lucene_bm25(tf=2, df=2, n_docs=3, doc_len=3, avg_len=avg_len), rel=1e-6)
    assert "d1#c0000" not in results  # shares no term with the query: score 0, not returned
    # Multi-term query = sum of per-term scores.
    both = dict(index.search(["termin", "notic"], top_k=10))
    expected = lucene_bm25(2, 2, 3, 3, avg_len) + lucene_bm25(1, 1, 3, 3, avg_len)
    assert both["d2#c0000"] == pytest.approx(expected, rel=1e-6)


def test_ranking_order_and_top_k():
    index = Bm25Index.build(ROWS, Bm25Analyzer(PLAIN), PLAIN, corpus_fingerprint="fp")
    assert [cid for cid, _ in index.search(["termin"], top_k=10)] == ["d2#c0000", "d0#c0000"]
    assert len(index.search(["termin"], top_k=1)) == 1


def test_document_filter():
    index = Bm25Index.build(ROWS, Bm25Analyzer(PLAIN), PLAIN, corpus_fingerprint="fp")
    assert [cid for cid, _ in index.search(["termin"], 10, document_ids=["d0"])] == ["d0#c0000"]
    assert index.search(["termin"], 10, document_ids=["d1"]) == []


def test_empty_and_unknown_queries_return_nothing():
    index = Bm25Index.build(ROWS, Bm25Analyzer(PLAIN), PLAIN, corpus_fingerprint="fp")
    assert index.search([], 10) == []  # bm25s itself raises IndexError on []
    assert index.search(["zzz"], 10) == []


def test_empty_corpus_rejected():
    with pytest.raises(ValueError):
        Bm25Index.build([], Bm25Analyzer(PLAIN), PLAIN, corpus_fingerprint="fp")


def test_save_load_roundtrip(tmp_path):
    index = Bm25Index.build(ROWS, Bm25Analyzer(PLAIN), PLAIN, corpus_fingerprint="fp-1")
    index.save(tmp_path)
    loaded = Bm25Index.load(tmp_path)
    assert loaded.search(["termin", "notic"], 10) == index.search(["termin", "notic"], 10)
    assert loaded.manifest["corpus_fingerprint"] == "fp-1" and loaded.manifest["num_chunks"] == 3


class FakeStore:
    def __init__(self, fingerprint: str) -> None:
        self.fingerprint = fingerprint

    def corpus_fingerprint(self) -> str:
        return self.fingerprint

    def get_chunks(self, ids):
        return {
            cid: dict(chunk_id=cid, document_id=cid.split("#")[0], chunk_index=0, text="t", index_text="t", heading_path=None,
                      char_start=0, char_end=1, page_start=None, page_end=None, chunk_type="clause")
            for cid in ids
        }


def test_retriever_detects_stale_index_and_settings_change(tmp_path):
    Bm25Index.build(ROWS, Bm25Analyzer(PLAIN), PLAIN, corpus_fingerprint="fp-1").save(tmp_path)
    retriever = Bm25Retriever.load(tmp_path, PLAIN, FakeStore("fp-1"))
    hits = retriever.search("termin", top_k=5)
    assert [(h.chunk_id, h.bm25_rank) for h in hits] == [("d2#c0000", 1), ("d0#c0000", 2)]
    assert hits[0].dense_score is None and hits[0].rrf_score is None  # other stages untouched
    with pytest.raises(StaleIndexError):
        Bm25Retriever.load(tmp_path, PLAIN, FakeStore("fp-2"))  # database changed since the build
    with pytest.raises(StaleIndexError):
        Bm25Retriever.load(tmp_path, Bm25Settings(stemmer="", stopwords="", k1=2.0), FakeStore("fp-1"))
    with pytest.raises(StaleIndexError):
        Bm25Retriever.load(tmp_path / "nothing-here", PLAIN, FakeStore("fp-1"))


def test_stopword_only_query(tmp_path):
    settings = Bm25Settings()
    Bm25Index.build(ROWS, Bm25Analyzer(settings), settings, corpus_fingerprint="fp").save(tmp_path)
    retriever = Bm25Retriever.load(tmp_path, settings, FakeStore("fp"))
    assert retriever.search("the of and", top_k=5) == []
