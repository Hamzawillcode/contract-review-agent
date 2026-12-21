"""`cra` command line: run every retrieval component on its own.

    cra db init | status | reset --yes          database schema (PostgreSQL + pgvector)
    cra extract PATH                            document processor only (txt / pdf)
    cra chunk PATH | --cuad TITLE               chunker only (no database)
    cra ingest cuad|files ...                   load -> chunk -> store -> embed -> BM25 index
    cra embed [--all]                           embed chunks that have no vector yet
    cra index bm25                              rebuild the BM25 index from the database
    cra docs / cra chunks DOC                   inspect what is stored
    cra search bm25|dense|hybrid|rerank QUERY   retrieve (add -v for the stage-by-stage trace)
    cra rerank QUERY --chunk-ids ...            cross-encoder only, on chunks you choose
    cra fuse bm25=a,b,c dense=c,a,d             Reciprocal Rank Fusion only (pure maths)
    cra eval split|dataset|run|summary|compare|show   Phase 1.2 evaluation (see evaluation/cli.py)
    cra gen key|models|ask|dataset|run|judge|score|...  Phase 1.3 generator (see evaluation/generation/cli.py)

Logging goes to stderr and never contains contract text. Chunk text is printed
to stdout only by commands whose purpose is to show it (search, chunk, chunks).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

from contract_review.config import Settings, load_settings

log = logging.getLogger("contract_review.cli")


# ---------------------------------------------------------------------- output helpers
def _preview(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _location(hit) -> str:
    pages = "-" if hit.page_start is None else (f"{hit.page_start}" if hit.page_start == hit.page_end else f"{hit.page_start}-{hit.page_end}")
    part = f" {hit.metadata.get('part')}/{hit.metadata.get('parts')}" if hit.metadata.get("parts", 1) > 1 else ""
    return f"chars {hit.char_start}-{hit.char_end} | pages {pages} | {hit.chunk_type}{part} | {hit.token_count} tok"


def _stages(hit, show_missing: bool) -> str:
    parts = []
    if hit.bm25_rank is not None:
        parts.append(f"bm25 #{hit.bm25_rank} {hit.bm25_score:.3f}")
    elif show_missing:
        parts.append("bm25 —")
    if hit.dense_rank is not None:
        parts.append(f"dense #{hit.dense_rank} cos {hit.dense_score:.4f}")
    elif show_missing:
        parts.append("dense —")
    if hit.rrf_rank is not None:
        parts.append(f"rrf #{hit.rrf_rank} {hit.rrf_score:.5f}")
    if hit.rerank_rank is not None:
        parts.append(f"rerank #{hit.rerank_rank} logit {hit.rerank_score:+.3f}")
    return " | ".join(parts)


def _print_hits(hits, settings: Settings, full: bool, show_missing: bool = False) -> None:
    if not hits:
        print("  (no results)")
    for position, hit in enumerate(hits, start=1):
        print(f"{position:>3}. {hit.chunk_id}   {_stages(hit, show_missing)}")
        print(f"     [{_preview(hit.document_title or hit.document_id, 60)}] {hit.heading_path or '(no heading)'}")
        print(f"     {_location(hit)}")
        if full:
            print("     " + hit.text.replace("\n", "\n     "))
        else:
            print(f"     \"{_preview(hit.text, settings.output.preview_chars)}\"")


def _compact(hits, stage: str) -> list[dict]:
    return [{"chunk_id": h.chunk_id, "rank": getattr(h, f"{stage}_rank"), "score": getattr(h, f"{stage}_score")} for h in hits]


# ---------------------------------------------------------------------- shared builders
def _chunker(settings: Settings):
    from contract_review.chunking.clause_chunker import ClauseAwareChunker
    from contract_review.chunking.tokens import make_token_counter

    counter = make_token_counter(settings.chunking.token_counter, settings.embedding.model_name, settings.embedding.revision)
    return ClauseAwareChunker(settings.chunking, counter)


def _store(settings: Settings, require_schema: bool = True):
    from contract_review.storage.database import ChunkStore

    store = ChunkStore.open(settings.database)
    if require_schema:
        store.require_schema()
    return store


def _resolve_docs(store, references) -> list[str] | None:
    return [store.resolve_document(ref) for ref in references] if references else None


# ---------------------------------------------------------------------- commands
def cmd_db(args, settings: Settings) -> int:
    store = _store(settings, require_schema=False)
    try:
        if args.action == "init":
            store.init_schema(settings.embedding.dimension, settings.dense)
            print(f"schema ready: documents, chunks (embedding vector({settings.embedding.dimension})), index_settings")
        elif args.action == "reset":
            if not args.yes:
                print("refusing to drop tables without --yes", file=sys.stderr)
                return 2
            store.reset()
            print("dropped tables documents, chunks, index_settings (run `cra db init` to recreate)")
        else:
            store.require_schema()
            from contract_review.retrieval.bm25 import MANIFEST
            from contract_review.retrieval.dense import EMBEDDING_CONFIG_KEY

            stats = store.stats()
            for key, value in stats.items():
                print(f"{key:>18}: {value}")
            config = store.get_setting(EMBEDDING_CONFIG_KEY)
            print(f"{'embedding_config':>18}: {json.dumps(config) if config else '(none yet)'}")
            manifest_path = settings.paths.bm25_index_dir / MANIFEST
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                fresh = manifest.get("corpus_fingerprint") == store.corpus_fingerprint()
                print(f"{'bm25_index':>18}: {manifest['num_chunks']} chunks, {manifest['vocabulary_size']} terms, {'up to date' if fresh else 'STALE (run cra index bm25)'}")
            else:
                print(f"{'bm25_index':>18}: (not built)")
    finally:
        store.close()
    return 0


def cmd_extract(args, settings: Settings) -> int:
    from contract_review.ingestion.loaders import load_document

    document = load_document(Path(args.path))
    print(f"document_id : {document.document_id}")
    print(f"format      : {document.source_format}")
    print(f"characters  : {len(document.text)}")
    print(f"sha256      : {document.sha256[:16]}…")
    print(f"pages       : {document.num_pages or '- (format has no pages)'}")
    for page in document.pages[: args.pages]:
        print(f"  page {page.page_number:>3}: chars {page.char_start}-{page.char_end} ({page.char_end - page.char_start} chars)")
    if document.num_pages and document.num_pages > args.pages:
        print(f"  … {document.num_pages - args.pages} more pages (use --pages N)")
    print(f"metadata    : {json.dumps(document.metadata)}")
    if args.show_text:
        print("-" * 72)
        print(document.text[: args.show_text])
    return 0


def cmd_chunk(args, settings: Settings) -> int:
    if args.cuad:
        from contract_review.ingestion.cuad import cuad_document, select_cuad_entries

        entries = select_cuad_entries(settings.paths.cuad_json, title_filter=args.cuad)
        if len(entries) != 1:
            titles = [e["title"] for e in entries[:5]]
            print(f"--cuad {args.cuad!r} matches {len(entries)} contracts {titles}; be more specific", file=sys.stderr)
            return 2
        document = cuad_document(entries[0], settings.paths.cuad_json)
    elif args.path:
        from contract_review.ingestion.loaders import load_document

        document = load_document(Path(args.path))
    else:
        print("give a PATH or --cuad TITLE", file=sys.stderr)
        return 2
    chunker = _chunker(settings)
    chunks, report = chunker.chunk_with_report(document)
    if args.json:
        print(json.dumps({"report": asdict(report), "chunker_fingerprint": chunker.fingerprint, "chunks": [asdict(c) for c in chunks]}, indent=2))
        return 0
    tokens = sorted(c.token_count for c in chunks) or [0]
    print(f"{document.document_id}: {len(document.text)} chars -> {report.chunks} chunks "
          f"(boundaries {report.boundaries}, units {report.units}, split clauses {report.split_clauses}, over limit {report.over_limit})")
    print(f"tokens min/median/max: {tokens[0]}/{tokens[len(tokens) // 2]}/{tokens[-1]} (limit {settings.chunking.max_tokens}); kinds {report.kinds}")
    print(f"chunker fingerprint {chunker.fingerprint} ({chunker.counter.name})")
    shown = chunks if args.limit == 0 else chunks[: args.limit]
    for c in shown:
        pages = "-" if c.page_start is None else f"{c.page_start}-{c.page_end}"
        print(f"[{c.chunk_index:>3}] {c.chunk_type:<12} {c.token_count:>3} tok  chars {c.char_start}-{c.char_end}  pages {pages}")
        print(f"      path: {c.heading_path or '(none)'}")
        print("      " + (c.index_text.replace("\n", "\n      ") if args.full else f"\"{_preview(c.text, settings.output.preview_chars)}\""))
    if len(shown) < len(chunks):
        print(f"… {len(chunks) - len(shown)} more chunks (use --limit 0 for all)")
    return 0


def _after_ingest(args, settings: Settings, store) -> None:
    if not args.no_embed:
        from contract_review.ingestion.pipeline import embed_pending
        from contract_review.retrieval.embedder import Embedder

        report = embed_pending(store, Embedder(settings.embedding), settings.dense)
        print(f"embedded {report.embedded} chunks on {report.device} in {report.seconds:.1f}s "
              f"({report.chunks_per_second:.0f}/s); HNSW index {'rebuilt' if report.index_rebuilt else 'ready'} in {report.index_seconds:.1f}s")
    if not args.no_bm25:
        from contract_review.retrieval.bm25 import build_and_save

        manifest = build_and_save(store, settings.bm25, settings.paths.bm25_index_dir).manifest
        print(f"BM25 index: {manifest['num_chunks']} chunks, {manifest['vocabulary_size']} terms, built in {manifest['build_seconds']}s "
              f"-> {settings.paths.bm25_index_dir.relative_to(settings.root)}")


def cmd_ingest(args, settings: Settings) -> int:
    from contract_review.ingestion.pipeline import ingest

    if args.source == "cuad":
        from contract_review.ingestion.cuad import cuad_document, select_cuad_entries

        entries = select_cuad_entries(settings.paths.cuad_json, args.limit, args.title)
        sources = [(f"CUAD:{e['title']}", partial(cuad_document, e, settings.paths.cuad_json)) for e in entries]
    else:
        from contract_review.ingestion.loaders import load_document

        sources = [(str(p), partial(load_document, Path(p))) for p in args.paths]
    store = _store(settings)
    try:
        report = ingest(sources, store, _chunker(settings), force=args.force)
        print(f"ingest: {report.seen} seen, {report.ingested} ingested, {report.unchanged} unchanged, {len(report.failed)} failed, "
              f"{report.chunks_written} chunks written in {report.seconds:.1f}s; kinds {report.chunk_kinds}")
        for failure in report.failed:
            print(f"  FAILED {failure['source']}: {failure['reason']} ({failure['detail']})")
        _after_ingest(args, settings, store)
    finally:
        store.close()
    return 1 if report.failed and not report.ingested and not report.unchanged else 0


def cmd_embed(args, settings: Settings) -> int:
    from contract_review.ingestion.pipeline import embed_pending
    from contract_review.retrieval.embedder import Embedder

    store = _store(settings)
    try:
        report = embed_pending(store, Embedder(settings.embedding), settings.dense, reembed_all=args.all)
        print(f"embedded {report.embedded} chunks on {report.device} in {report.seconds:.1f}s; HNSW index ready in {report.index_seconds:.1f}s")
    finally:
        store.close()
    return 0


def cmd_index(args, settings: Settings) -> int:
    from contract_review.retrieval.bm25 import build_and_save

    store = _store(settings)
    try:
        manifest = build_and_save(store, settings.bm25, settings.paths.bm25_index_dir).manifest
    finally:
        store.close()
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_docs(args, settings: Settings) -> int:
    store = _store(settings)
    try:
        rows = store.list_documents(args.limit)
    finally:
        store.close()
    for r in rows:
        print(f"{r['document_id']:<70} {r['source_format']:<9} {r['num_chars']:>7} chars  {r['chunks']:>4} chunks  {r['embedded']:>4} embedded")
    print(f"({len(rows)} shown)")
    return 0


def cmd_chunks(args, settings: Settings) -> int:
    store = _store(settings)
    try:
        rows = store.document_chunks(store.resolve_document(args.doc), args.limit or None)
    finally:
        store.close()
    for r in rows:
        print(f"[{r['chunk_index']:>3}] {r['chunk_id']}  {r['chunk_type']}  {r['token_count']} tok  chars {r['char_start']}-{r['char_end']}")
        print(f"      path: {r['heading_path'] or '(none)'}")
        print("      " + (r["index_text"].replace("\n", "\n      ") if args.full else f"\"{_preview(r['text'], settings.output.preview_chars)}\""))
    return 0


def _print_trace(result, args) -> None:
    trace = result.trace
    n = args.trace_n
    if "query_terms" in trace:
        print(f"BM25 query terms after analysis: {trace['query_terms']}")
    hybrid = trace.get("hybrid")
    if hybrid is None:
        return
    print(f"--- stage 1a: BM25, {len(hybrid.bm25_hits)} hits (showing {min(n, len(hybrid.bm25_hits))}) in {hybrid.seconds['bm25'] * 1000:.0f} ms")
    for h in hybrid.bm25_hits[:n]:
        print(f"   #{h.bm25_rank:<3} {h.bm25_score:8.3f}  {h.chunk_id}")
    print(f"--- stage 1b: dense, {len(hybrid.dense_hits)} hits (showing {min(n, len(hybrid.dense_hits))}) in {hybrid.seconds['dense'] * 1000:.0f} ms")
    for h in hybrid.dense_hits[:n]:
        print(f"   #{h.dense_rank:<3} cos {h.dense_score:.4f}  {h.chunk_id}")
    print(f"--- stage 2: RRF (k={args.settings.hybrid.rrf_k}) over {hybrid.fused_candidates} unique chunks: "
          f"{hybrid.found_by_both} found by both, {hybrid.bm25_only} BM25 only, {hybrid.dense_only} dense only")
    if result.method == "rerank":
        pool = trace["candidates"]
        print(f"--- stage 3: cross-encoder re-scored {len(pool)} fused candidates in {trace['rerank_seconds'] * 1000:.0f} ms "
              f"({trace['truncated_pairs']} pairs truncated)")
        for h in result.hits:
            print(f"   rerank #{h.rerank_rank:<3} logit {h.rerank_score:+7.3f}   (was rrf #{h.rrf_rank})  {h.chunk_id}")


def cmd_search(args, settings: Settings) -> int:
    from contract_review.retrieval.service import RetrievalService

    service = RetrievalService(settings)
    try:
        document_ids = _resolve_docs(service.store, args.doc)
        if args.show_sql and args.method == "dense":
            print(service.store.vector_search_sql(document_ids))
        if args.explain:
            if args.method != "dense":
                print("--explain applies to dense search only", file=sys.stderr)
                return 2
            print(service.dense.explain(args.query, args.top_k or settings.output.top_k, document_ids))
            return 0
        result = service.search(args.method, args.query, args.top_k, document_ids, args.candidates)
        if args.json:
            payload = {
                "method": result.method, "query": result.query, "seconds": result.seconds,
                "load_seconds": service.load_seconds, "document_ids": document_ids,
                "hits": [h.to_dict(include_text=args.full) for h in result.hits],
            }
            hybrid = result.trace.get("hybrid")
            if hybrid is not None:
                payload["trace"] = {
                    "bm25": _compact(hybrid.bm25_hits, "bm25"), "dense": _compact(hybrid.dense_hits, "dense"),
                    "found_by_both": hybrid.found_by_both, "bm25_only": hybrid.bm25_only, "dense_only": hybrid.dense_only,
                    "stage_seconds": hybrid.seconds,
                }
            if "query_terms" in result.trace:
                payload["query_terms"] = result.trace["query_terms"]
            print(json.dumps(payload, indent=2))
            return 0
        scope = f" in {document_ids}" if document_ids else " across all documents"
        loads = ", ".join(f"{k} {v:.1f}s" for k, v in service.load_seconds.items()) or "nothing"
        print(f"{result.method} search{scope}: {len(result.hits)} hits in {result.seconds * 1000:.0f} ms (loaded: {loads})")
        if args.verbose:
            args.settings = settings
            _print_trace(result, args)
            print("--- final results")
        _print_hits(result.hits, settings, args.full, show_missing=result.method in ("hybrid", "rerank"))
    finally:
        service.close()
    return 0


def cmd_rerank(args, settings: Settings) -> int:
    from contract_review.retrieval.reranker import CrossEncoderReranker
    from contract_review.storage.database import hit_from_row

    store = _store(settings)
    try:
        rows = store.get_chunks(args.chunk_ids)
    finally:
        store.close()
    missing = [cid for cid in args.chunk_ids if cid not in rows]
    if missing:
        print(f"unknown chunk ids: {missing}", file=sys.stderr)
        return 2
    hits = [hit_from_row(rows[cid]) for cid in args.chunk_ids]
    reranker = CrossEncoderReranker(settings.rerank)
    ranked = reranker.rerank(args.query, hits, args.top_k or len(hits))
    print(f"cross-encoder scored {len(hits)} chunks in {reranker.last_seconds * 1000:.0f} ms ({reranker.last_truncated} truncated)")
    _print_hits(ranked, settings, args.full)
    return 0


def cmd_fuse(args, settings: Settings) -> int:
    from contract_review.retrieval.fusion import reciprocal_rank_fusion

    lists = {}
    for spec in args.lists:
        name, _, ids = spec.partition("=")
        if not name or not ids:
            print(f"expected NAME=id1,id2,..., got {spec!r}", file=sys.stderr)
            return 2
        lists[name] = [i for i in ids.split(",") if i]
    weights = {}
    for spec in args.weight or []:
        name, _, value = spec.partition("=")
        weights[name] = float(value)
    fused = reciprocal_rank_fusion(lists, k=args.k, weights=weights)
    print(f"RRF with k={args.k}, weights {weights or 'all 1.0'}")
    for item in fused:
        terms = " + ".join(f"{weights.get(name, 1.0):g}/({args.k}+{rank})" for name, (rank, _) in item.contributions.items())
        detail = ", ".join(f"{name} #{rank}" for name, (rank, _) in item.contributions.items())
        print(f"  #{item.rank:<3} {item.item_id:<12} {item.score:.5f} = {terms}   [{detail}]")
    return 0


# ---------------------------------------------------------------------- argument parsing
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cra", description="Contract Review Agent: retrieval (Phase 1.1), retrieval evaluation (Phase 1.2), generator (Phase 1.3)")
    parser.add_argument("--config", type=Path, help="path to retrieval.toml (default: config/retrieval.toml)")
    parser.add_argument("--debug", action="store_true", help="debug logging (still never logs contract text)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("db", help="create, inspect or drop the database schema")
    p.add_argument("action", choices=["init", "status", "reset"])
    p.add_argument("--yes", action="store_true", help="confirm `reset`")
    p.set_defaults(func=cmd_db)

    p = sub.add_parser("extract", help="run the document processor on one file")
    p.add_argument("path")
    p.add_argument("--pages", type=int, default=10, help="how many page spans to list")
    p.add_argument("--show-text", type=int, default=0, metavar="N", help="print the first N extracted characters")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("chunk", help="run the chunker on one file or CUAD contract (no database)")
    p.add_argument("path", nargs="?")
    p.add_argument("--cuad", metavar="TITLE", help="substring of a CUAD contract title")
    p.add_argument("--limit", type=int, default=20, help="chunks to print (0 = all)")
    p.add_argument("--full", action="store_true", help="print the full index text of each chunk")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_chunk)

    p = sub.add_parser("ingest", help="load, chunk, store, embed and index documents")
    isub = p.add_subparsers(dest="source", required=True)
    for name in ("cuad", "files"):
        q = isub.add_parser(name)
        if name == "cuad":
            q.add_argument("--limit", type=int, help="first N contracts (sorted by title)")
            q.add_argument("--title", help="only contracts whose title contains this text")
        else:
            q.add_argument("paths", nargs="+")
        q.add_argument("--force", action="store_true", help="re-chunk even if unchanged")
        q.add_argument("--no-embed", action="store_true", help="skip embedding")
        q.add_argument("--no-bm25", action="store_true", help="skip rebuilding the BM25 index")
        q.set_defaults(func=cmd_ingest)

    p = sub.add_parser("embed", help="embed chunks that have no vector yet")
    p.add_argument("--all", action="store_true", help="clear and re-embed every chunk")
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("index", help="rebuild an index")
    p.add_argument("kind", choices=["bm25"])
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("docs", help="list stored documents")
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(func=cmd_docs)

    p = sub.add_parser("chunks", help="list the stored chunks of one document")
    p.add_argument("doc", help="document id or a unique part of its id/title")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_chunks)

    p = sub.add_parser("search", help="retrieve chunks for a query")
    p.add_argument("method", choices=["bm25", "dense", "hybrid", "rerank"])
    p.add_argument("query")
    p.add_argument("--doc", action="append", help="restrict to a document (repeatable)")
    p.add_argument("--top-k", type=int, help="results to return (default: output.top_k, or rerank.top_k for rerank)")
    p.add_argument("--candidates", type=int, help="rerank only: fused candidates the cross-encoder re-scores")
    p.add_argument("-v", "--verbose", action="store_true", help="show every stage: BM25 list, dense list, fusion, rerank")
    p.add_argument("--trace-n", type=int, default=10, help="rows per stage in the -v trace")
    p.add_argument("--full", action="store_true", help="print full chunk text")
    p.add_argument("--json", action="store_true")
    p.add_argument("--explain", action="store_true", help="dense only: print PostgreSQL's EXPLAIN ANALYZE")
    p.add_argument("--show-sql", action="store_true", help="dense only: print the vector-search SQL")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("rerank", help="cross-encoder only: score chosen chunks against a query")
    p.add_argument("query")
    p.add_argument("--chunk-ids", nargs="+", required=True)
    p.add_argument("--top-k", type=int)
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_rerank)

    p = sub.add_parser("fuse", help="Reciprocal Rank Fusion of ranked id lists (no database)")
    p.add_argument("lists", nargs="+", metavar="NAME=id1,id2,...")
    p.add_argument("--k", type=int, default=60)
    p.add_argument("--weight", action="append", metavar="NAME=W")
    p.set_defaults(func=cmd_fuse)

    from contract_review.evaluation.cli import register as register_eval  # Phase 1.2: `cra eval ...`

    register_eval(sub)

    from contract_review.evaluation.generation.cli import register as register_gen  # Phase 1.3: `cra gen ...`

    register_gen(sub)

    from contract_review.agent.cli import register as register_agent  # Stage 2/3: `cra agent ...`

    register_agent(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # silence the fork warning from HF tokenizers
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    logging.getLogger("contract_review").setLevel(logging.DEBUG if args.debug else logging.INFO)
    # bm25s sets its own logger to DEBUG when imported, so filter at the handler instead.
    logging.getLogger().handlers[0].setLevel(logging.DEBUG if args.debug else logging.INFO)
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()  # "Loading weights" bars on every model load
    except ImportError:
        pass

    import psycopg

    from contract_review.ingestion.errors import DocumentError
    from contract_review.retrieval.bm25 import StaleIndexError
    from contract_review.retrieval.embedder import EmbeddingConfigMismatch
    from contract_review.storage.database import DatabaseError

    try:
        settings = load_settings(args.config)
        return args.func(args, settings)
    except (DatabaseError, StaleIndexError, EmbeddingConfigMismatch, DocumentError, LookupError, FileNotFoundError,
            FileExistsError, ValueError, RuntimeError, psycopg.Error) as exc:
        if args.debug:
            raise  # full traceback when debugging
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
