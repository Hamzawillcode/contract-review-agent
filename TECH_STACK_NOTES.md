# Tech Stack Notes

For every important technology the project introduces, this file records its name, purpose, installation method, version, where it is used, important APIs, related dependencies and official documentation links (master instructions §8).

_Last updated: 2026-12-17 (Phase 1.2)_

## Technologies the project uses

All Python packages live in the project's own virtual environment, `.venv/` (CPython 3.13.18, managed by uv).
Exact versions of every package, including indirect ones, are pinned in `uv.lock`.
Check what is installed with `uv pip list`, and reproduce the environment on another machine with `uv sync --all-groups`.

### Environment and infrastructure

#### uv (Python package and environment manager)

| Field | Value |
|---|---|
| Purpose | Creates the isolated `.venv`, installs packages and pins every version in `uv.lock`, so the environment can be rebuilt exactly. Replaces pip, venv and pip-tools. |
| Installation method | `brew install uv` (Homebrew); then `uv python install 3.13` downloaded a uv-managed CPython |
| Version | uv 0.13.15. Check with `uv --version`. |
| Python | CPython 3.13.18 at `~/.local/share/uv/python/cpython-3.13.18-macos-aarch64-none`. uv also created the shim `~/.local/bin/python3.13`. |
| Where it is used | `pyproject.toml` (dependencies, `[tool.uv] python-preference = "only-managed"`), `uv.lock`, `.python-version` |
| Important commands | `uv sync --all-groups` (create or refresh `.venv` from the lock file), `uv add <pkg>` (add a dependency and lock it), `uv run <cmd>` (run inside `.venv`), `uv pip list` |
| Gotcha | With conda's `base` active, uv first chose conda's Python. `python-preference = "only-managed"` stops this, so the project never touches conda. |
| Verify installation | `uv run python -c "import sys; print(sys.version, sys.prefix)"` should print 3.13.18 and `.../contract-review-agent/.venv` |
| Official documentation | https://docs.astral.sh/uv/ |

#### PostgreSQL 17 + pgvector 0.8.1 (Docker Compose)

| Field | Value |
|---|---|
| Purpose | Stores documents, chunks and their 768-d embeddings, and answers nearest-neighbour queries with an HNSW index (the dense retriever) |
| Installation method | `docker compose up -d`, using `docker-compose.yml`. It starts image `pgvector/pgvector:0.8.1-pg17` (digest `sha256:3e8b3adf…`), which was already in the local Docker cache. |
| Version | PostgreSQL 17.8, pgvector extension 0.8.1. Check with `uv run cra db status`. |
| Container | `contract-review-postgres`, bound only to `127.0.0.1:5434`, data in the named volume `contract-review-agent_contract_review_pgdata`, health check with `pg_isready` |
| Shared memory | `shm_size: 1gb`. Docker's default 64 MB `/dev/shm` made the parallel HNSW build fail (`could not resize shared memory segment`), because that build places `maintenance_work_mem` (512 MB) in shared memory. |
| Credentials | `.env` (git-ignored, chmod 600): `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `POSTGRES_HOST`, `POSTGRES_PORT` |
| Where it is used | `src/contract_review/storage/schema.sql`, `storage/database.py` |
| Important SQL | `CREATE EXTENSION vector`; column type `vector(768)`; `embedding <=> $q` (cosine distance); `CREATE INDEX … USING hnsw (embedding vector_cosine_ops) WITH (m, ef_construction)`; `SET LOCAL hnsw.ef_search`; `SET LOCAL hnsw.iterative_scan = relaxed_order`; `EXPLAIN (ANALYZE, BUFFERS)` |
| Verify installation | `docker ps --filter name=contract-review-postgres` (status "healthy") and `uv run cra db status` |
| Official documentation | https://github.com/pgvector/pgvector, https://www.postgresql.org/docs/17/ |

### Python packages (main dependencies, installed with `uv add`)

| Package | Version | Purpose | Where it is used | Important APIs we call |
|---|---|---|---|---|
| `psycopg[binary]` | 3.3.10 | PostgreSQL driver. Sends parameters separately from the SQL text, so values are never pasted into the SQL. | `storage/database.py`, `config.py` | `psycopg.connect`, `conn.transaction()`, `cur.execute`, `cur.executemany`, `psycopg.sql.SQL/Identifier/Literal`, `rows.dict_row`, `conninfo.make_conninfo` |
| `pgvector` (Python) | 0.5.1 | Converts numpy arrays to and from PostgreSQL's `vector` type | `storage/database.py` | `pgvector.psycopg.register_vector(conn)` |
| `bm25s` | 0.3.17 | BM25 keyword index. Pre-computes every term-chunk score into a sparse matrix (scipy), so queries are fast. | `retrieval/bm25.py` | `bm25s.BM25(k1, b, method="lucene")`, `.index(corpus_tokens)`, `.get_scores(tokens, weight_mask)`, `.save(dir)`, `BM25.load(dir)`, `bm25s.stopwords.STOPWORDS_EN` |
| `PyStemmer` | 3.2.1 | Snowball English stemmer (C implementation) for the BM25 analyzer | `retrieval/bm25.py` | `Stemmer.Stemmer("english").stemWords(tokens)` |
| `sentence-transformers` | 6.3.0 | Loads and runs the embedding model (bi-encoder) and the cross-encoder | `retrieval/embedder.py`, `retrieval/reranker.py` | `SentenceTransformer(name, revision, device)`, `.encode(texts, prompt, batch_size, normalize_embeddings)`, `.get_embedding_dimension()`; `CrossEncoder(name, revision, max_length, device, activation_fn)`, `.predict(pairs, batch_size)` |
| `torch` | 2.15.0 | Neural-network runtime under sentence-transformers. Runs on the Apple GPU through MPS. | indirect; `config.resolve_device` | `torch.backends.mps.is_available()`, `torch.nn.Identity()` |
| `transformers` / `tokenizers` | 5.27.1 / 0.23.3 | Model architectures (BERT, MiniLM) and the fast WordPiece tokenizer | indirect; `chunking/tokens.py` | `AutoTokenizer.from_pretrained(name, revision)` (token counting for chunk sizes) |
| `huggingface-hub` | 2.7.0 | Downloads models and caches them in `~/.cache/huggingface/hub` | indirect | We pin `revision=` to a 40-character commit hash, so huggingface_hub skips the "which commit is latest?" lookup and reuses the cached files. `HF_HUB_OFFLINE=1` guarantees no network access. |
| `pypdf` | 7.4.0 | Extracts PDF text page by page, with explicit error classes | `ingestion/loaders.py` | `PdfReader(path)`, `.is_encrypted`, `.decrypt("")`, `page.extract_text()`, `pypdf.errors.PyPdfError/EmptyFileError/FileNotDecryptedError` |
| `numpy` | 2.5.5 | Vector arrays and BM25 filter masks | everywhere | `np.isin`, `np.flatnonzero`, `np.argsort(kind="stable")` |
| `python-dotenv` | 1.2.4 | Loads the git-ignored `.env` into the environment | `config.py` | `load_dotenv(path, override=False)` |

**Install command used:**
```
uv add bm25s numpy pgvector "psycopg[binary]" pypdf pystemmer python-dotenv sentence-transformers
```

Other important packages pulled in indirectly: scipy 1.18.1 (bm25s sparse matrices), scikit-learn 1.10.0 and safetensors 0.8.0 (sentence-transformers).

### Development and documentation tools (dependency groups)

| Package | Version | Group | Install | Purpose |
|---|---|---|---|---|
| `pytest` | 9.2.0 | `dev` | `uv add --dev pytest` | Functional tests (`uv run pytest`). The markers `db` and `models` select tests that need the container or the models. |
| `markdown` | 3.11.4 | `docs` | `uv add --group docs markdown latex2mathml` | Converts the learning notes from Markdown to HTML |
| `latex2mathml` | 3.81.1 | `docs` | (same) | Turns LaTeX formulas into MathML, so the PDF needs no JavaScript math library |
| `Pygments` | 2.21.0 | (already present, needed by pytest) | none | Syntax highlighting for code blocks in the PDF |
| Mermaid (JavaScript) | 11.17.2 | not a Python package | downloaded by `scripts/build_docs.py` from jsDelivr into the git-ignored `docs/build/vendor/`; SHA-256 `581ed7d7…0eb8` is checked | Draws the architecture and sequence diagrams inside headless Chrome |
| Google Chrome (headless) | 159.0.8154.59 | already installed | none | `--headless=new --print-to-pdf` turns the HTML into the PDF. It runs with a throw-away profile, so your own Chrome profile is never touched. |
| `matplotlib` | 3.11.2 | `docs` | `uv add --group docs matplotlib` (Phase 1.2) | Draws the evaluation charts as SVG for the PDFs (`scripts/eval_report.py` only). Brought in contourpy 1.4.0, cycler 0.12.1, fonttools 4.69.1, kiwisolver 1.5.1, pillow 13.0.0, pyparsing 3.3.4, python-dateutil 4.0.0. Verify: `uv run --group docs python -c "import matplotlib; print(matplotlib.__version__)"`. Docs: https://matplotlib.org/stable/ |

**PDF build command:** `uv run --group docs python scripts/build_docs.py docs/learning/02_Retriever_Development.md`

**Phase 1.2 documents:** `uv run --group docs python scripts/eval_report.py` (tables, figures and `report.json` from the saved runs), then `uv run --group docs python scripts/build_docs.py docs/learning/03_Retriever_Evaluation_and_Optimization.md` and `... docs/evaluation/01_Retriever_Evaluation_Report.md`. The build script now supports `{{include path}}` lines (generated tables are pasted in, never retyped) and relative image paths.

### Phase 1.3 packages: the generator (installed 2026-12-17)

| Package | Version | What it is and why we need it | Where it is used | Important APIs we call |
|---|---|---|---|---|
| `google-genai` | 3.11.1 | Google's official Python SDK for the Gemini API (replaces the older `google-generativeai`). It sends HTTPS requests to `generativelanguage.googleapis.com` and returns typed response objects. We need it to call the generator and judge models. | `generation/llm.py` (the only module that imports it) | `genai.Client(api_key=..., http_options=types.HttpOptions(timeout=ms, retry_options=types.HttpRetryOptions(attempts=1)))`; `client.models.generate_content(model, contents, config=types.GenerateContentConfig(system_instruction, temperature, max_output_tokens, seed, response_mime_type, response_schema, thinking_config=types.ThinkingConfig(thinking_budget=... or thinking_level=...)))`; `client.models.list()`; response fields `.text`, `.usage_metadata`, `.candidates[0].finish_reason`, `.model_version`; `errors.APIError` (`.code`, `.details`) |
| `pydantic` | 2.14.4 (pydantic-core 2.50.5) | Data validation from type hints. It defines the answer schema once: Gemini receives it as a JSON schema (`response_schema`), and our parser validates every reply against the same class. | `generation/schemas.py`, `evaluation/generation/judge.py` | `BaseModel`, `Field(description=...)`, `@model_validator(mode="after")`, `Model.model_validate(dict)`, `.model_dump(mode="json")`, `Model.model_json_schema()` |

**Install command used:** `uv add google-genai "pydantic>=2.14"` (uv `.venv`, CPython 3.13.18, installed into
`.venv/lib/python3.13/site-packages/`). **Verify:** `uv run python -c "import google.genai, pydantic; print(pydantic.VERSION)"`
and `uv run cra gen key`, which reports whether a key is set without printing it.
**Pulled in by google-genai:** google-auth 2.63.7, httpx2 2.18.1 (HTTP client), requests 2.34.2, tenacity 9.1.4,
websockets 17.4, anyio 4.16.0, plus distro, sniffio, cryptography, cffi, charset-normalizer, pyasn1 and urllib3.
We turn the SDK's own retries off (`attempts=1`) and retry in `GeminiClient`, so every retry and wait is recorded.
**Docs:** https://googleapis.github.io/python-genai/ , https://ai.google.dev/gemini-api/docs , https://docs.pydantic.dev/

**API key.** `GEMINI_API_KEY` in the git-ignored `.env` (the code also accepts `GOOGLE_API_KEY`). It is passed
to `genai.Client` explicitly and never printed or logged. `cra gen key` reports only whether it is set.

### Gemini models on this API key (free tier, checked 2026-12-17)

| Requested model name | What happened | Model that actually served it (`response.model_version`) |
|---|---|---|
| `gemini-2.5-flash` (**generator and judge**) | Works, 2–13 s per call | **`gemini-3.5-flash-lite`** in all 370 cached replies (generation and judge) |
| `gemini-3.5-flash` | Works, 30–68 s per call | `gemini-3.6-flash` (one probe) |
| `gemini-4-hydrogen` | Works intermittently (503 errors); free tier limited to 20 requests per day | `gemini-4-hydrogen` |
| `gemini-2.5-flash-lite`, `gemini-2.5-pro`, `gemini-4-argon` | 404 "no longer available to new users" | n/a |
| `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` | 503 or 504 errors (one 3.8-flash call took 97 s) | n/a |
| `gemini-4-neon`, `gemini-4-carbon` | 429 "check plan and billing" (paid only) | n/a |

- **Model names are aliases on this account.** The name we request is not the model that answers. Every
  run therefore records the serving model per call: `Attempt.model_version` in `outputs.jsonl`,
  `served_model_versions` in `run.json` and in each `judge.jsonl` record.
- **Daily quota.** Requests for `gemini-2.5-flash` count against
  `GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit **500**, dimension `model: gemini-3.5-flash-lite`.
  The generator and the judge share that limit. It resets at midnight Pacific (13:30 IST). When it is used
  up, the API returns 429 with a `retryDelay`. `GeminiClient` raises `QuotaExhaustedError`, and the runs stop cleanly and resume later.
- **Prices** (https://aistudio.google.com/docs/pricing, read 2026-12-17, per 1M tokens; thinking tokens are
  billed as output): gemini-3.5-flash-lite $0.30 in / $2.50 out; gemini-3.6-flash $0.75 / $3.75 until
  2026-12-31; gemini-4-hydrogen $1.50 / $7.50; gemini-4-neon $3 / $15; gemini-4-carbon $4 / $20.
  `gemini-2.5-flash` is not on the page, so the price of our requested name is not published. The free tier costs nothing.

### Stage 2/3 packages: the agent (installed 2026-12-18)

Installed with `uv add langgraph langsmith langgraph-checkpoint-postgres psycopg-pool` into the project `.venv` (CPython 3.13.18).

| Package | Version | Purpose | Where used |
|---|---|---|---|
| `langgraph` | 1.3.4 | Agent graph: `StateGraph`, `add_node`, `add_edge`, `add_conditional_edges`, `Send` (fan-out of 41 clause extractions), `interrupt` / `Command(resume=...)` (lawyer approval), `compile(checkpointer=...)` | `src/contract_review/agent/graph.py` |
| `langgraph-checkpoint-postgres` | 3.3.0 | `PostgresSaver`: saves the graph state in this project's PostgreSQL (port 5434) so a review paused for approval can resume in a later process | `src/contract_review/agent/cli.py` |
| `langsmith` | 0.18.0 | Tracing: one trace per agent run, a child run per node, and each Gemini call as an `llm` run with token usage (`traceable`) | `src/contract_review/tracing.py` |
| `langchain-core` | 1.9.5 | Pulled in by LangGraph (runnables, callbacks that send LangGraph traces to LangSmith) | indirect |
| `psycopg-pool` | 3.3.4 | Connection pool used by the Postgres checkpointer | indirect |

- Tracing is on when `.env` has `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT=contract-review-agent`. Set `LANGSMITH_HIDE_INPUTS=true` / `LANGSMITH_HIDE_OUTPUTS=true` for confidential contracts.
- Verify: `uv run cra agent graph` prints the graph; `uv run pytest tests/test_agent.py`.
- Docs: https://langchain-ai.github.io/langgraph/ , https://docs.smith.langchain.com/

**Free-tier limits found 2026-12-18:** `gemini-3.5-flash` (served by `gemini-3.6-flash`) and `gemini-4-hydrogen` allow 20 requests per day and 5 per minute, so neither can judge whole runs; they are used only for a small judge-consistency sample.

### Optional second provider: OpenAI (installed 2026-12-18)

Installed with `uv add openai` into the project `.venv` (CPython 3.13). It was added so the runs scheduled for the Gemini quota reset could run on another provider; Gemini stays the default.

| Package | Version | Purpose | Where used |
|---|---|---|---|
| `openai` | 3.73.0 | `OpenAI(api_key, timeout, max_retries=0)`, `chat.completions.create(model, messages, max_completion_tokens, temperature, seed, reasoning_effort, response_format)`. Strict JSON-schema output uses the SDK's `openai.lib._pydantic.to_strict_json_schema` | `OpenAIClient` in `src/contract_review/generation/llm.py` |
| `httpx2`, `jiter` | (pulled in) | HTTP transport and fast JSON parsing for the SDK | indirect |

- Selected with `--provider openai --model M` on `cra agent eval`, `cra agent review` and `cra agent judge`, or `[llm] provider = "openai"` in `config/generation.toml`. The key is read from `.env`: `OPENAI_API_KEY`, else `OPEN_AI_API_KEY`.
- Mapping: `thinking_level` becomes `reasoning_effort` (reasoning models; no temperature or seed is sent then). `thinking_budget` is ignored. Reasoning tokens are recorded as thinking tokens, so they are billed as output.
- Errors: rate-limit 429s, 408, 409 and 5xx are retried, using `retry-after` when sent. A 429 with `type: insufficient_quota` / `code: credit_balance_exhausted` (no credit) raises `QuotaExhaustedError` and is not retried.
- Prices (Standard tier, developers.openai.com/api/docs/pricing, read 2026-12-18), per million input / output tokens: gpt-4.1-mini $0.40 / $1.60; gpt-4.1 $2.00 / $8.00; gpt-5.4-mini $0.75 / $4.50. Recorded in `config/agent.toml` `[pricing.models]`. The model pages mark gpt-4.1 and gpt-4.1-mini as deprecated (still served on 2026-12-18).
- Verify: `uv run pytest tests/test_openai_client.py` (no network).
- Docs: https://developers.openai.com/api/docs

### Models (downloaded by sentence-transformers into `~/.cache/huggingface/hub`)

| Model | Pinned revision | Size on disk | Facts we checked | Where it is used |
|---|---|---|---|---|
| `BAAI/bge-base-en-v1.5` | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` | 438 MB weights (`model.safetensors`) | BERT-base, 768-d output, max 512 tokens. Modules: Transformer → CLS pooling → Normalize, so outputs are already unit length. Similarity: cosine. Its config has no built-in prompts, so we pass the query instruction ourselves. | `retrieval/embedder.py`, `chunking/tokens.py` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | about 91 MB | 6-layer MiniLM, `num_labels = 1`, max 512 tokens. Trained on MS MARCO passage ranking. We load it with an Identity activation, so scores are raw logits. | `retrieval/reranker.py` |

Model cards: https://huggingface.co/BAAI/bge-base-en-v1.5, https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2

### Dataset: CUAD v1

| Field | Value |
|---|---|
| What | Contract Understanding Atticus Dataset: 510 commercial contracts with 13,823 expert-labelled answer spans across 41 clause categories, in SQuAD 2.0 format. License CC BY 4.0. |
| Source | Zenodo record 4595826, `CUAD_v1.zip`, 105.9 MB, MD5 `c38f490a984420b8a62600db401fafd5` |
| Download | `python3 -I scripts/download_cuad.py --dest data/raw` (standard library only; checks the MD5 while streaming; extracts safely). Writes `data/raw/CUAD_v1.provenance.json`. |
| Location | `data/raw/cuad_v1/CUAD_v1/` (git-ignored): `CUAD_v1.json`, `full_contract_txt/`, `full_contract_pdf/`, `master_clauses.csv`, `label_group_xlsx/` |
| Used as | `CUAD_v1.json` `context` strings are the document text, because the label offsets (`answer_start`) refer to them. Labels are not copied into the index. |
| Official documentation | https://www.atticusprojectai.org/cuad, https://github.com/TheAtticusProject/cuad, paper: Hendrycks et al., 2021, arXiv:2103.06268 |

**CUAD official split (Phase 1.2).** `data.zip` from the CUAD GitHub repository (`https://raw.githubusercontent.com/The-Atticus-Project/cuad/main/data.zip`, repository commit `67faa0e6…`, SHA-256 `f8161d18…`), in `data/raw/cuad_official_split/` (git-ignored) with `provenance.json`. Contains `CUADv1.json` (byte-identical to the Zenodo copy), `test.json` (102 contracts) and `train_separate_questions.json` (408). Used only for the list of official test titles.

### Phase 1.2 evaluation tooling (no new runtime dependency)

| Item | What | Where |
|---|---|---|
| `cra eval` commands | `split`, `dataset`, `run`, `summary`, `table`, `compare`, `show`, `ann` | `src/contract_review/evaluation/cli.py` |
| numpy (existing dependency) | `default_rng(seed).multinomial` for bootstrap weights, `bincount`, `quantile` | `evaluation/metrics.py` |
| Python standard library | `random.Random(seed)` (split), `hashlib` (fingerprints), `gzip`/`json`/`csv` (run files), `tomllib` (experiment files), `time.perf_counter` (latency) | `evaluation/*.py` |
| PostgreSQL / pgvector session settings | `SET LOCAL hnsw.ef_search`, `hnsw.iterative_scan`, `enable_indexscan = off` (exact search); `EXPLAIN (ANALYZE, BUFFERS)` to see which plan ran | `storage/database.py`, `evaluation/ann.py` |
| Configuration change | `rerank.candidates` 30 → 20 (`config/retrieval.toml`, `config.py`), from experiment E40 | |

## Tools already on this machine (Phase 0 audit, 2026-12-15)

The audit found these tools. Except git, the project **does not use any of them yet**. Nothing was installed or upgraded.

| Tool | Version found | Location | Role in this project |
|---|---|---|---|
| Python (default `python3`) | 3.14.2 | `/Library/Frameworks/Python.framework/Versions/3.14` | Not used. Too new to rely on for ML libraries. |
| Python (Anaconda base) | 3.13.5 | `/opt/anaconda3` | Not used. Never install into conda base. |
| Python 3.15 | 3.15.0a2 (pre-release) | `/Library/Frameworks/Python.framework/Versions/3.15` | Not used. Pre-release. |
| Python (Apple system) | 3.9.6 | `/usr/bin/python3` | Not used. Too old. |
| conda | 25.5.1 | `/opt/anaconda3` | Not used |
| uv / pyenv / poetry | Not installed | n/a | uv is the recommended environment manager, to be decided in the environment phase |
| PostgreSQL (Homebrew) | 16.15 | `/opt/homebrew`, service on `127.0.0.1:5432` | Not used. It has no pgvector and serves another project. |
| Docker Desktop | 29.6.2 | `/usr/local/bin/docker` | Recommended for running PostgreSQL with pgvector |
| Docker image `pgvector/pgvector` | `0.8.1-pg17` (PostgreSQL 17 + pgvector 0.8.1) | Local Docker image cache | Recommended base image. Port `5433` is taken by another project's container; `5434` was free. |
| pandoc | 2.12 (2021) | `/opt/anaconda3/bin/pandoc` | Not used. Old, and no LaTeX engine is installed. |
| Google Chrome | Installed | `/Applications/Google Chrome.app` | Recommended for printing HTML to PDF (headless) |
| Node.js / npm | 26.4.0 / 11.17.0 | `/opt/homebrew/bin` | May be used to render Mermaid diagrams |
| git | 2.54.0 | `/usr/bin/git` | **Used.** Repository initialized on branch `main` on 2026-12-15. |

Hardware: Apple M4 (10 cores), 16 GB RAM, about 219 GB free disk. A local cross-encoder model can run on the Apple GPU (MPS).

For reference only (the project will not use conda base): Anaconda base already contains langchain 1.4.0, langgraph 1.2.11, langsmith 0.12.2, google-genai 2.22.0 and torch 2.14.0.

## Development tool: Claude Code

| Field | Value |
|---|---|
| Purpose | AI coding assistant that builds the project phase by phase under the master instructions |
| Versions | VS Code extension 2.1.347; CLI 2.1.325 |
| Project instructions | `CLAUDE.md`, loaded automatically at the start of every session |
| Setting changed | `"cleanupPeriodDays": 365` in `~/.claude/settings.json`, which keeps chat transcripts for 1 year instead of 30 days |
| Resuming a chat | VS Code: Claude Code sidebar, then **Session History**. Terminal: `claude -c` (most recent chat in this folder) or `claude -r` (pick from a list). |
