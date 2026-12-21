"""Approximate (HNSW) vs exact vector search: how much does the index approximation cost?

This check needs NO relevance labels. For each query vector we compute the exact top-k
(sequential scan, every distance computed) and the HNSW top-k at several ef_search values,
then report

    ANN recall@k = |HNSW top-k ∩ exact top-k| / k      (1.0 = the index lost nothing)

and the SQL time of each. It answers "is the HNSW index a source of retrieval error?"
separately from "is the embedding model good at finding clauses?".

We also record PostgreSQL's plan (EXPLAIN ANALYZE) for three filter scopes, because the
planner decides whether HNSW is used at all: one contract, one split (102 contracts),
and the whole corpus.
"""

from __future__ import annotations

import dataclasses
import re
import statistics
import time
from collections.abc import Sequence
from typing import Any


def _plan_kind(plan: str) -> str:
    if re.search(r"Index Scan using \w*hnsw", plan):
        return "HNSW index scan (approximate)"
    if "Seq Scan" in plan or "Bitmap Heap Scan" in plan or "Index Scan using chunks_document_id_idx" in plan:
        return "exact (scan + sort by distance)"
    return "other"


def ann_check(service, texts: Sequence[str], k_values: Sequence[int] = (10, 50), ef_values: Sequence[int] = (40, 100, 200),
              scopes: dict[str, list[str] | None] | None = None,
              filtered: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """ANN recall on the whole corpus (report["exact"], report["hnsw"]) and, for each entry of
    `filtered`, on a document_id-filtered search (report["filtered"][name]). With a filter,
    pgvector's iterative index scan keeps walking the graph until enough rows pass the filter,
    so its recall can differ from the unfiltered case."""
    store, base = service.store, service.settings.dense
    depth = max(k_values)
    exact_settings = dataclasses.replace(base, exact_search=True)
    vectors = [service.embedder.embed_query(text) for text in texts]

    def timed(vector, settings, document_ids=None):
        started = time.perf_counter()
        rows = store.vector_search(vector, depth, settings, document_ids)
        return [r["chunk_id"] for r in rows], (time.perf_counter() - started) * 1000

    for vector in vectors[:3]:  # warm the buffer cache so the first timed query is not an outlier
        timed(vector, exact_settings)
        timed(vector, base)

    def compare(document_ids):
        exact = [timed(v, exact_settings, document_ids) for v in vectors]
        result = {"exact": {"median_ms": statistics.median(t for _, t in exact)}, "hnsw": {}}
        for ef in ef_values:
            settings = dataclasses.replace(base, hnsw_ef_search=ef, exact_search=False)
            approx = [timed(v, settings, document_ids) for v in vectors]
            entry = {"median_ms": statistics.median(t for _, t in approx)}
            for k in k_values:
                overlaps = [len(set(a[:k]) & set(e[:k])) / k for (a, _), (e, _) in zip(approx, exact)]
                entry[f"ann_recall@{k}"] = {"mean": statistics.mean(overlaps), "min": min(overlaps),
                                            "queries_with_loss": sum(1 for o in overlaps if o < 1.0)}
            result["hnsw"][ef] = entry
        return result

    report: dict[str, Any] = {"queries": len(texts), "corpus_vectors": store.stats()["embedded"], "k_values": list(k_values)}
    report.update(compare(None))
    report["filtered"] = {name: {"documents": len(ids)} | compare(ids) for name, ids in (filtered or {}).items()}
    plans = {}
    for name, document_ids in (scopes or {}).items():
        plan = store.explain_vector_search(vectors[0], depth, base, document_ids)
        plans[name] = {"documents": len(document_ids) if document_ids else "all", "plan": _plan_kind(plan),
                       "plan_head": plan.splitlines()[:14]}
    report["plans"] = plans
    return report
