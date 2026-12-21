"""End-to-end evaluation of the agent on CUAD contracts (Stage 2 and 3).

    run_dir = run_agent_eval(...)            # every contract x mode -> <run>/<mode>/<document>.json
    scores  = score_agent_run(run_dir, ...)  # metrics against CUAD's expert labels -> scores.json

Ground truth (CUAD expert labels, never shown to the agent):
  clause presence   a clause type is present in a contract iff CUAD has at least one span for it
  span hit          a present clause found by the agent has a verified quote overlapping an expert span
  risk flags        the SAME playbook applied to the expert presence labels gives the reference flags,
                    so risk precision/recall measure what clause-extraction errors do to the risk report
  context relevance (RAG Triad, deterministic) share of the chunks shown that overlap an expert span
There is no CUAD ground truth for redlines: they are checked in code (is the passage to replace real
contract text?) and, optionally, by the LLM judge; neither is a lawyer's judgement.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from contract_review.risk.playbook import Playbook, band_for, score_contract

VERIFIED = ("exact", "whitespace", "typography")


# --------------------------------------------------------------------------- selection and running
def select_contracts(document_ids: Sequence[str], n: int, seed: int) -> list[str]:
    ids = sorted(document_ids)
    random.Random(seed).shuffle(ids)
    return ids[:n]


def run_agent_eval(graph, documents: Sequence[str], modes: Sequence[str], run_dir: Path, max_concurrency: int, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Run the graph (review_mode auto) on every contract and mode; resumable; stops on quota."""
    from contract_review.generation.llm import QuotaExhaustedError

    run_dir.mkdir(parents=True, exist_ok=True)
    status = {"completed": 0, "skipped": 0, "stopped": None}
    for document_id in documents:
        for mode in modes:
            path = run_dir / mode / f"{document_id}.json"
            if path.exists():
                status["skipped"] += 1
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            try:
                state = graph.invoke(
                    {"document_id": document_id, "mode": mode, "review_mode": "auto"},
                    {"max_concurrency": max_concurrency, "run_name": f"review {mode}", "tags": ["eval", mode], "metadata": {"document_id": document_id, "mode": mode}},
                )
            except QuotaExhaustedError as error:
                status["stopped"] = f"quota exhausted at {document_id} ({mode}): {str(error)[:120]}"
                progress(f"  stopped: {status['stopped']}")
                return status
            wall = time.perf_counter() - started
            record = {
                "document_id": document_id,
                "mode": mode,
                "wall_seconds": round(wall, 3),
                "report": state["report"],
                "extractions": state["extractions"],
                "retrieval": state.get("retrieval"),
                "long_context": state.get("long_context"),
            }
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n")
            status["completed"] += 1
            report = state["report"]
            progress(f"  {mode:<12} {document_id[:60]:<60} {wall:6.1f}s  present {report['n_present']:>2}/41  risk {report['risk']['score']:>5} ({report['risk']['band']})  redlines {len(report['redlines'])}  calls {report['usage']['calls']}  errors {len(report['errors'])}")
    return status


def load_records(run_dir: Path, mode: str) -> list[dict[str, Any]]:
    folder = run_dir / mode
    if not folder.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


# --------------------------------------------------------------------------- metrics
def _prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else (0.0 if precision is not None and recall is not None else None)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _overlaps(a0: int, a1: int, spans) -> bool:
    return any(a0 < s.end and s.start < a1 for s in spans)


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def score_mode(records: list[dict[str, Any]], gold: dict[tuple[str, str], Any], playbook: Playbook, chunk_offsets: dict[str, tuple[int, int]], cost: Callable[[int, int], float]) -> dict[str, Any]:
    """gold: (document_id, category) -> CuadAnnotation."""
    counts = {"final": defaultdict(int), "raw": defaultdict(int), "before_check": defaultdict(int)}
    check = {"checked": 0, "withdrawn_tp": 0, "withdrawn_fp": 0, "no_verdict": 0, "errors": 0, "calls": 0, "seconds": [], "prompt_tokens": 0, "output_tokens": 0}
    has_check = False
    per_category: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    span_hits, quotes, raw_quotes = [], defaultdict(int), defaultdict(int)
    context_precision, context_hit = [], []
    revised = revised_flipped = 0
    risk_tp = risk_fp = risk_fn = 0
    risk_abs_errors, band_agree = [], []
    per_rule: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    redline_kinds = defaultdict(int)
    redline_quote = defaultdict(int)
    redline_errors = 0
    latencies, calls, costs, prompt_tokens, output_tokens = [], [], [], [], []
    unknown = 0
    contracts_with_errors = 0

    for record in records:
        document_id = record["document_id"]
        report = record["report"]
        latencies.append(record["wall_seconds"])
        usage = report["usage"]
        calls.append(usage["calls"])
        prompt_tokens.append(usage["prompt_tokens"])
        output_tokens.append(usage["output_tokens"] + usage["thoughts_tokens"])
        costs.append(cost(usage["prompt_tokens"], usage["output_tokens"] + usage["thoughts_tokens"]))
        if report["errors"]:
            contracts_with_errors += 1
        presence_info = report.get("presence_check") or {}
        if presence_info.get("enabled"):
            has_check = True
            check["errors"] += bool(presence_info.get("error"))
            check["calls"] += 1 if presence_info.get("checked") else 0
            if presence_info.get("checked"):
                check["seconds"].append(presence_info.get("seconds") or 0.0)
                check["prompt_tokens"] += (presence_info.get("usage") or {}).get("prompt_tokens", 0)
                check["output_tokens"] += (presence_info.get("usage") or {}).get("output_tokens", 0) + (presence_info.get("usage") or {}).get("thoughts_tokens", 0)
        gold_presence = {}
        for extraction in record["extractions"]:
            category = extraction["category"]
            annotation = gold[(document_id, category)]
            truth = annotation.is_present
            gold_presence[category] = truth
            before = extraction.get("present_before_check", extraction["present"])
            if extraction.get("presence_check"):
                check["checked"] += 1
                verdict = extraction["presence_check"]["verdict"]
                check["no_verdict"] += verdict == "no verdict"
                if verdict == "absent":
                    check["withdrawn_tp" if truth else "withdrawn_fp"] += 1
            for key, predicted in (("final", extraction["present"]), ("raw", extraction["raw_present"]), ("before_check", before)):
                if predicted is None:
                    counts[key]["unknown"] += 1
                    continue
                cell = ("tp" if truth else "fp") if predicted else ("fn" if truth else "tn")
                counts[key][cell] += 1
                if key == "final":
                    per_category[category][cell] += 1
            if extraction["present"] is None:
                unknown += 1
            for citation in extraction["citations"]:
                quotes[citation["status"]] += 1
            for citation in extraction["raw_citations"]:
                raw_quotes[citation["status"]] += 1
            if truth and extraction["present"]:
                span_hits.append(float(any(c["status"] in VERIFIED and c.get("doc_start") is not None and _overlaps(c["doc_start"], c["doc_end"], annotation.spans) for c in extraction["citations"])))
            if truth:
                shown = extraction["evidence_chunk_ids"]
                relevant = [c for c in shown if c in chunk_offsets and _overlaps(*chunk_offsets[c], annotation.spans)]
                if shown:
                    context_precision.append(len(relevant) / len(shown))
                    context_hit.append(float(bool(relevant)))
            if extraction.get("revised"):
                revised += 1
                if extraction["raw_present"] and extraction["present"] is False:
                    revised_flipped += 1

        # risk: the same playbook on the expert labels
        gold_report = score_contract(playbook, gold_presence)
        predicted_presence = {e["category"]: e["present"] for e in record["extractions"]}
        evaluated_rules = {r.id for r in playbook.rules if predicted_presence.get(r.category) is not None}
        gold_fired = gold_report.fired & evaluated_rules
        pred_fired = {f["rule_id"] for f in report["risk"]["findings"]}
        risk_tp += len(gold_fired & pred_fired)
        risk_fp += len(pred_fired - gold_fired)
        risk_fn += len(gold_fired - pred_fired)
        for rule in evaluated_rules:
            cell = ("tp" if rule in gold_fired else "fp") if rule in pred_fired else ("fn" if rule in gold_fired else "tn")
            per_rule[rule][cell] += 1
        risk_abs_errors.append(abs(report["risk"]["score"] - gold_report.score))
        band_agree.append(float(report["risk"]["band"] == band_for(playbook, gold_report.score)))
        for redline in report["redlines"]:
            redline_kinds[redline["kind"]] += 1
            if redline.get("error"):
                redline_errors += 1
            if redline["kind"] == "amend":
                redline_quote["verified" if redline.get("quote_status") in VERIFIED else (redline.get("quote_status") or "none")] += 1

    def extraction_metrics(c):
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        out = _prf(tp, fp, fn)
        out.update(tn=tn, unknown=c["unknown"], accuracy=(tp + tn) / (tp + fp + fn + tn) if tp + fp + fn + tn else None,
                   false_positive_rate=fp / (fp + tn) if fp + tn else None)
        return out

    macro = []
    category_table = {}
    for category, c in sorted(per_category.items()):
        m = _prf(c["tp"], c["fp"], c["fn"])
        m.update(tn=c["tn"], support=c["tp"] + c["fn"])
        category_table[category] = m
        if m["f1"] is not None:
            macro.append(m["f1"])
    n_quotes = sum(quotes.values())
    n_raw_quotes = sum(raw_quotes.values())
    n_amend = sum(redline_quote.values())
    return {
        "contracts": len(records),
        "clause_decisions": len(records) * 41,
        "extraction": extraction_metrics(counts["final"]),
        "extraction_before_verification": extraction_metrics(counts["raw"]),
        "extraction_before_presence_check": extraction_metrics(counts["before_check"]) if has_check else None,
        "presence_check": ({k: v for k, v in check.items() if k != "seconds"} | {"seconds_median": _pct(check["seconds"], 0.5)}) if has_check else None,
        "macro_f1_over_categories": statistics.mean(macro) if macro else None,
        "span_hit": statistics.mean(span_hits) if span_hits else None,
        "span_hit_n": len(span_hits),
        "quotes_final": dict(quotes),
        "quote_verified_rate_final": sum(quotes[s] for s in VERIFIED) / n_quotes if n_quotes else None,
        "quotes_first_reply": dict(raw_quotes),
        "quote_verified_rate_first_reply": sum(raw_quotes[s] for s in VERIFIED) / n_raw_quotes if n_raw_quotes else None,
        "self_reflection": {"clauses_revised": revised, "revised_and_withdrawn": revised_flipped},
        "context_precision": statistics.mean(context_precision) if context_precision else None,
        "context_hit": statistics.mean(context_hit) if context_hit else None,
        "context_n": len(context_precision),
        "risk_flags": _prf(risk_tp, risk_fp, risk_fn),
        "risk_score_mae": statistics.mean(risk_abs_errors) if risk_abs_errors else None,
        "risk_band_agreement": statistics.mean(band_agree) if band_agree else None,
        "risk_per_rule": {rule: dict(c) for rule, c in sorted(per_rule.items())},
        "redlines": {"kinds": dict(redline_kinds), "amend_original_text": dict(redline_quote), "amend_verified_rate": redline_quote["verified"] / n_amend if n_amend else None, "errors": redline_errors},
        "reliability": {"clause_types_failed": unknown, "contracts_with_errors": contracts_with_errors},
        "latency_seconds": {"mean": statistics.mean(latencies) if latencies else None, "median": _pct(latencies, 0.5), "p95": _pct(latencies, 0.95)},
        "llm_calls_per_contract": statistics.mean(calls) if calls else None,
        "input_tokens_per_contract": statistics.mean(prompt_tokens) if prompt_tokens else None,
        "output_tokens_per_contract": statistics.mean(output_tokens) if output_tokens else None,
        "cost_usd_per_contract": statistics.mean(costs) if costs else None,
        "per_category": category_table,
    }


def score_agent_run(run_dir: Path, modes: Sequence[str], gold, playbook: Playbook, chunk_offsets, cost, only_common: bool = True) -> dict[str, Any]:
    """Score each mode; by default only on contracts every mode completed (a paired comparison)."""
    records = {mode: load_records(run_dir, mode) for mode in modes}
    if only_common and len(modes) > 1:
        common = set.intersection(*({r["document_id"] for r in recs} for recs in records.values()))
        records = {mode: [r for r in recs if r["document_id"] in common] for mode, recs in records.items()}
    scores = {"run": run_dir.name, "modes": {mode: score_mode(recs, gold, playbook, chunk_offsets, cost) for mode, recs in records.items()}}
    scores["documents"] = sorted({r["document_id"] for recs in records.values() for r in recs})
    (run_dir / "scores.json").write_text(json.dumps(scores, indent=1, default=str) + "\n")
    return scores


# --------------------------------------------------------------------------- judge (RAG Triad)
def judge_file(run_dir: Path, mode: str, tag: str | None = None) -> Path:
    return run_dir / (f"judge-{mode}-{tag}.jsonl" if tag else f"judge-{mode}.jsonl")


def judge_agent_run(run_dir: Path, mode: str, client, judge_settings, gold, chunk_text: Callable[[list[str]], dict[str, str]], max_workers: int = 4,
                    progress: Callable[[str], None] = print, with_correctness: bool = True, sample: int | None = None, seed: int = 7, tag: str | None = None) -> Path:
    """LLM judge on every clause the agent reported present: faithfulness and answer relevance
    (reference-free grounding call) and correctness against the CUAD expert text (when CUAD has it).
    Resumable: judge.jsonl keeps finished items."""
    from concurrent.futures import ThreadPoolExecutor

    from contract_review.evaluation.generation.judge import judge_example
    from contract_review.generation.llm import QuotaExhaustedError

    out_path = judge_file(run_dir, mode, tag)
    done = set()
    if out_path.exists():
        done = {(j["document_id"], j["category"]) for j in map(json.loads, out_path.read_text().splitlines()) if j.get("grounding") is not None or j.get("skipped")}
    items = []
    for record in load_records(run_dir, mode):
        for extraction in record["extractions"]:
            key = (record["document_id"], extraction["category"])
            if key in done or not extraction["present"] or not extraction.get("final_output"):
                continue
            items.append((record["document_id"], extraction))
    if sample is not None:  # a seeded sample of the eligible clauses (same sample for any judge model)
        items.sort(key=lambda item: (item[0], item[1]["category"]))
        random.Random(seed).shuffle(items)
        items = items[: max(0, sample - len(done))]
    progress(f"  judging {len(items)} answered clauses ({mode}, correctness {'on' if with_correctness else 'off'})")

    def labels_for(extraction):
        labels = extraction["labels"]
        if mode == "long_context":  # judge only the cited excerpts (the whole contract would dominate the judge's context)
            output = extraction["final_output"]
            cited = {c["evidence_id"].strip().strip("[]") for claim in output["claims"] for c in claim["citations"]}
            labels = {k: v for k, v in labels.items() if k in cited}
        return labels

    # Chunk text is read here, before the thread pool: the store's database connection is not thread-safe.
    all_ids = sorted({cid for _, extraction in items for cid in labels_for(extraction).values()})
    chunk_texts = chunk_text(all_ids) if all_ids else {}

    def work(item):
        document_id, extraction = item
        labels = labels_for(extraction)
        output = extraction["final_output"]
        texts = {cid: chunk_texts[cid] for cid in labels.values() if cid in chunk_texts}
        annotation = gold[(document_id, extraction["category"])]
        reference = None
        if with_correctness and annotation.spans:
            reference = {"kind": "contract text highlighted by CUAD expert annotators as the relevant clause", "text": " ... ".join(s.text for s in annotation.spans)[:6000]}
        judged = judge_example(client, judge_settings, extraction["question"], output, labels, texts, reference)
        return {"document_id": document_id, "category": extraction["category"], "mode": mode, "judge": judge_settings.fingerprint(), **judged}

    stopped = None
    with out_path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(work, item) for item in items]
        for n, future in enumerate(futures, 1):
            try:
                result = future.result()
            except QuotaExhaustedError as error:
                stopped = str(error)[:160]
                for other in futures:
                    other.cancel()
                break
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            if n % 10 == 0:
                progress(f"    {n}/{len(items)}")
    if stopped:
        progress(f"  stopped: {stopped}")
    return out_path


def _judge_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def score_judgements(run_dir: Path, mode: str, tag: str | None = None) -> dict[str, Any] | None:
    from contract_review.evaluation.generation import metrics as gm

    path = judge_file(run_dir, mode, tag)
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    faith, unsupported, relevance, correct = [], [], [], []
    for row in rows:
        grounding = row.get("grounding")
        if grounding:
            value = gm.faithfulness(grounding)
            if value is not None:
                faith.append(value)
                unsupported.append(float(gm.has_unsupported_claim(grounding)))
            rel = gm.answer_relevance(grounding)
            if rel is not None:
                relevance.append(rel)
        if row.get("correctness"):
            correct.append(gm.correctness(row["correctness"]))
    mean = lambda v: statistics.mean(v) if v else None  # noqa: E731
    models = sorted({m for row in rows for m in row.get("served_model_versions", []) if m})
    return {"judged": len(rows), "faithfulness": mean(faith), "faithfulness_n": len(faith), "answers_with_unsupported_claim": mean(unsupported),
            "answer_relevance": mean(relevance), "answer_relevance_n": len(relevance), "correctness": mean(correct), "correctness_n": len(correct),
            "errors": sum(1 for row in rows if row.get("errors")), "served_models": models}


def judge_agreement(run_dir: Path, mode: str, tag_a: str | None, tag_b: str) -> dict[str, Any] | None:
    """Agreement of two judges on the clauses both judged (the consistency check)."""
    from contract_review.evaluation.generation import metrics as gm

    a = {(r["document_id"], r["category"]): r for r in _judge_rows(judge_file(run_dir, mode, tag_a)) if r.get("grounding")}
    b = {(r["document_id"], r["category"]): r for r in _judge_rows(judge_file(run_dir, mode, tag_b)) if r.get("grounding")}
    common = sorted(a.keys() & b.keys())
    if not common:
        return None
    faith_diff, rel_diff, unsupported_agree, correct_agree, pairs = [], [], [], [], []
    for key in common:
        ga, gb = a[key]["grounding"], b[key]["grounding"]
        fa, fb = gm.faithfulness(ga), gm.faithfulness(gb)
        if fa is not None and fb is not None:
            faith_diff.append(abs(fa - fb))
            unsupported_agree.append(float(gm.has_unsupported_claim(ga) == gm.has_unsupported_claim(gb)))
        ra, rb = gm.answer_relevance(ga), gm.answer_relevance(gb)
        if ra is not None and rb is not None:
            rel_diff.append(abs(ra - rb))
        if a[key].get("correctness") and b[key].get("correctness"):
            va, vb = a[key]["correctness"]["verdict"], b[key]["correctness"]["verdict"]
            correct_agree.append(float(va == vb))
            pairs.append((va, vb))
    mean = lambda v: statistics.mean(v) if v else None  # noqa: E731
    models_b = sorted({m for r in b.values() for m in r.get("served_model_versions", []) if m})
    return {"n": len(common), "judge_b_served_models": models_b,
            "faithfulness_mean_abs_diff": mean(faith_diff), "unsupported_claim_agreement": mean(unsupported_agree),
            "answer_relevance_mean_abs_diff": mean(rel_diff), "correctness_agreement": mean(correct_agree), "correctness_n": len(correct_agree),
            "correctness_pairs": pairs,
            "faithfulness_a": mean([gm.faithfulness(a[k]["grounding"]) for k in common if gm.faithfulness(a[k]["grounding"]) is not None]),
            "faithfulness_b": mean([gm.faithfulness(b[k]["grounding"]) for k in common if gm.faithfulness(b[k]["grounding"]) is not None])}
