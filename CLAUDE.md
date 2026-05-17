# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**IMPORTANT: Keep code and documentation in sync.** Any structural change to the pipeline, extension points, config, or fragile behaviors must be reflected here before the PR is merged.

## Documentation

- **[Architecture](docs/architecture.md)** — System design, component details, phase evolution, diagrams

## Project Status

**Build phase: complete.** The engineering portion of the portfolio piece
landed: production RAG pipeline + four-architecture LangGraph agent comparison
study, calibrated against an n=30 LLM-judge benchmark on the Apollo 11
corpus, documented end-to-end. Next steps are portfolio activities (Loom
recordings, LinkedIn write-up, GitHub repo polish) — not build work.
See `docs/SPRINT.md` for the day-by-day execution record;
`docs/AGENTS.md` for the comparison study writeup + leaderboard.

### Completed Phases

| Phase | Description | Notable artifacts |
|------:|-------------|-------------------|
| 0 | Core pipeline (FastAPI, LocalQueue, OpenSearch) | `src/rag_pipeline/{app,pipeline,vector_store}.py` |
| 1 | Content expansion (7 loaders / 21 file extensions, 5 chunkers, 3 embedding providers) | `loaders/`, `chunkers/`, `embedding_providers/` |
| 2 | RAG query layer (3 LLM providers, `/query`, `/query/stream`, source attribution; retrieval flows through `retrievers/` — Dense or Hybrid via `Settings.retrieval_mode`) | `rag.py`, `retrievers/`, `llm_providers/`, `app.py:/query` |
| 2.1 | Hardening: factories, encapsulation fixes, typed exceptions, async unblocking, integration tests | All providers reachable; 335 unit tests + 5 integration tests |
| 3 (Day 7 AM) | Multi-stage Dockerfile + extended docker-compose stack | `Dockerfile`, `docker-compose.yml` |
| Eval framework | Calibrated LLM judges + Apollo 11 multimodal corpus + Tier 1/2 metrics + Phoenix tracing; 371 unit tests total (was 335) | `tests/evals/`, `docs/EVAL.md`, `docs/EVAL_BASELINE.md` |
| Agents (4 architectures) | Multi-architecture comparison study, all production-grade. ReAct: prebuilt `create_agent` + thought→act→observe. Plan-and-Execute: planner→executor→replanner with `with_structured_output(Plan)`. Multi-Agent: Researcher→Critic→Synthesizer with critic-driven revision loop. Hierarchical: Manager classifies and dispatches to shallow/broad/deep workers. All call `/query` over HTTP, attribute end-to-end cost, and route via `/agent/query?architecture=...`. | `agents/react.py`, `agents/plan_and_execute.py`, `agents/multi_agent.py`, `agents/hierarchical.py`, `app.py:/agent/query` |
| **Agent eval harness (n=30 study)** | Statistical comparison study run via `pytest tests/evals/test_agent_comparison.py -m eval_tier2`. Subprocess `uvicorn` fixture for real-HTTP agent dispatch, parametrized across 4 architectures × 30 human Q&A, judged with answer_relevance + task_success. Hierarchical wins ROI at $0.0169/correct (1.5× cheaper than next). 462 unit+integration tests total. | `tests/evals/test_agent_comparison.py`, `tests/evals/conftest.py:agent_uvicorn`, `tools/agent_comparison_report.py`, `docs/AGENTS.md` "Eval Suite Results (n=30)" |
| Src/ layout refactor | All production code moved under `src/rag_pipeline/`. `queue_.py`→`queue.py`, `cost_estimation.py`→`embedding_costs.py`. Dockerfile + pyproject.toml updated; `from rag_pipeline.X` imports throughout. | `src/rag_pipeline/`, `pyproject.toml`, `Dockerfile` |
| Documentation | `docs/AGENTS.md` (study writeup), `docs/EVAL.md` (methodology), `docs/EVAL_BASELINE.md` (frozen v1.0 baseline), `docs/EVAL_EXPERIMENTS.md` (running log of post-baseline experiments), `docs/ONBOARDING.md` (regenerated from knowledge graph), `docs/architecture.md` (component diagrams), `docs/SPRINT.md` (historical). Knowledge graph + domain graph in `.understand-anything/`. | `docs/*.md`, `.understand-anything/*.json`, `README.md` |

### Explicit Deferrals (documented as "not now", not "in progress")

- **Faithfulness judge on agent answers** — `/agent/query` response would need to retain retrieved chunk text. Documented in `docs/AGENTS.md` Methodology section. ~2-3h + ~$3 re-run when ready.
- **Bedrock chat models for agents** — `app.py:_build_chat_model` raises `NotImplementedError` for `cfg.llm_provider == "bedrock"` with the migration path inline. Needs `langchain-aws` dep + a `ChatBedrock` branch. ~30 min.
- **Per-role model selection** — Hierarchical's manager and Multi-Agent's critic could use cheaper models (e.g. Haiku) while the synthesizer stays on Sonnet. Docstrings on those agents call this out as the natural extension. ~2-3h.
- **Cloud deployment** — App Runner / Fly.io + OpenSearch Serverless + AWS SigV4 auth. Listed in `docs/SPRINT.md` Day 8 as deferred. ~1 day.
- **Streamlit demo UI** — useful for screen recording, not for code quality. ~4-8h.
- **Phase 4** — Async workers, SQS, DynamoDB. Theory only; see `docs/PHASE-4-DESIGN.md`. Revisit when scaling beyond 100s of docs/day.

## Commands

```bash
# Install dependencies (including dev tools)
pip install -e ".[dev]"                              # core + dev tooling (CI baseline)
pip install -e ".[dev,tracing]"                      # add Phoenix OTel tracing for local uvicorn
pip install -e ".[dev,evals,tracing,notebook]"       # everything (eval suite + Jupyter)

# Required for SentenceChunker
python -m spacy download en_core_web_sm

# Run all tests
pytest tests/ -v

# Run a single test file
pytest tests/test_pipeline.py -v

# Run a single test
pytest tests/test_pipeline.py::test_name -v

# Lint
ruff check .

# Start local services (OpenSearch + LocalStack/SQS)
docker-compose up -d

# Run the API
uvicorn rag_pipeline.app:app --reload

# Call the ReAct agent (server must be running)
curl -sX POST http://localhost:8000/agent/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What happened during the Apollo 11 lunar landing?"}' | jq

# Pin/upgrade dependencies (source of truth is pyproject.toml, not requirements.in)
pip-compile requirements.in --output-file requirements.txt
pip-compile --upgrade requirements.in --output-file requirements.txt

# Eval suite — requires docker compose up first; see docs/EVAL.md
pip install -e ".[dev,evals,tracing]"               # eval framework + Phoenix tracing
python -m tests.evals.scripts.fetch_corpus          # download + verify Apollo 11 corpus
python -m tests.evals.scripts.ingest_corpus         # ingest into evals-apollo11-{git_sha}
python -m tests.evals.scripts.calibrate_judges      # validates judge agreement ≥0.90 (hard gate)
pytest tests/evals/ -v -m eval_smoke                # ~30s; CI gate
pytest tests/evals/ -v -m eval_tier1                # ~2min; deterministic retrieval metrics
pytest tests/evals/ -v -m eval_tier2                # ~5min; LLM-judge metrics, ~$1.50
python tools/compare_eval_runs.py a.json b.json     # markdown delta between two reports
```

## Build & Validation

Before marking any task complete:

```bash
pytest tests/ -v          # all tests must pass
ruff check .              # no lint errors
```

For Phase 1 loaders specifically:
- `ImageLoader` requires Tesseract installed (`brew install tesseract` / `apt install tesseract-ocr`)
- `AudioLoader` (API mode) requires `OPENAI_API_KEY` set
- `AudioLoader` (local mode) requires `pip install openai-whisper` and model download on first use

### CI-vs-local gap check (run before pushing changes that add imports OR call new providers)

CI installs `[dev]` only — no `[evals]` extras, no `.env`, no API keys. Local environments accumulate transitive deps and ambient secrets that mask real bugs. Two real failures from this in PR #3 alone:

1. **Missing direct dep**: `from langchain.agents import create_agent` worked locally because `ragas` (in `[evals]`) transitively installed `langchain`. CI had no `langchain` → `ModuleNotFoundError`.
2. **API-key-requiring construction outside the mock boundary**: `_build_chat_model(cfg)` in a route handler before the mocked `_run_agent` runs → `ChatAnthropic(api_key=None)` raises locally only when `.env` is absent. CI hit it, local didn't.

Two cheap local checks to catch these before they reach CI:

```bash
# (a) Fresh-resolve check: confirm pyproject.toml deps are actually sufficient.
# Force pip to redo resolution from pyproject without touching site-packages
# state. If you added an import, it must be a declared dep (not a transitive).
pip install -e ".[dev]" --force-reinstall --no-deps --quiet

# (b) Secret-free check: run tests with API keys unset, to mimic CI auth state.
# Catches anything that calls a real provider before tests can mock it.
env -u ANTHROPIC_API_KEY -u OPENAI_API_KEY -u AWS_ACCESS_KEY_ID pytest tests/ -q
```

If you changed `pyproject.toml`, `Dockerfile`, or any code path that constructs LLM/embedding providers, **run both** before pushing.

**Documentation sync rule**: if you add/change a loader, chunker, embedding provider, or config field, update the matching section in this file in the same commit.

## Architecture Overview

The pipeline follows a strict linear flow: **load → chunk → embed → store**

**Source layout:** All production code lives under `src/rag_pipeline/`. Tests live in `tests/`. One-off dev scripts live in `scripts/`. The package is installed in editable mode via `pip install -e .` and imports use the `rag_pipeline.*` prefix (e.g., `from rag_pipeline.rag import RAGOrchestrator`).

**Core modules** (all under `src/rag_pipeline/`): `app.py` (FastAPI), `pipeline.py` (orchestration), `loaders/` (7 loaders covering 21 file extensions), `chunkers/` (5 strategies), `embedding_providers/` (3 providers), `vector_store.py` (OpenSearch — exposes `search` for dense kNN, `search_bm25` for keyword search), `retrievers/` (`Retriever` ABC + `DenseRetriever` + `HybridRetriever` with RRF fusion), `config.py` (settings), `agents/` (4 LangGraph agent architectures), `embedding_costs.py` (pre-flight cost estimation for embeddings; distinct from `agents/cost.py` which handles LLM token cost accounting).

For detailed architecture, component diagrams, and design decisions, see [docs/architecture.md](docs/architecture.md).

### Extension Points

**Adding a loader**: subclass `BaseLoader` in `loaders/`, implement `load(bytes, str) -> str` and the `supported_extensions` and `loader_name` properties. Register extensions in `LOADER_REGISTRY` in `loaders/__init__.py`. If the loader needs config (like `AudioLoader`/`ImageLoader`), update the injection block in `get_loader_for_file()` and add the config fields to `Settings` in `config.py`.

**Adding a chunker**: subclass `BaseChunker` in `chunkers/`, implement `chunk(text) -> list[str]`. Override `achunk()` only if the strategy requires async I/O (like `SemanticChunker`). Register the new key in `ChunkerType` in `config.py`.

**Adding an embedding provider**: subclass `EmbeddingProvider` in `embedding_providers/`, implement `embed()`, `provider_name`, and `dimensions`. Add the model name(s) and dimension counts to `MODEL_DIMENSIONS` in `config.py`. Add a dispatch branch to `EmbeddingProviderFactory.create()` in `embedding_providers/__init__.py`.

**Adding an LLM provider**: subclass `BaseLLMProvider` in `llm_providers/`, implement sync `generate(prompt, max_tokens) -> str`, async `stream(prompt, max_tokens) -> AsyncIterator[str]`, sync `generate_with_usage(prompt, max_tokens) -> tuple[str, LLMUsage]` (used by `/query` to surface token costs to agents), and the `provider_name`/`model` properties. Add a dispatch branch to `LLMProviderFactory.create()` in `llm_providers/__init__.py`. Catch the SDK's typed connection/API exceptions — never string-match on exception messages. Add a `Literal` value to `Settings.llm_provider` in `config.py`. Also add the model + per-1M-token pricing to `agents/cost.py:PRICING` so the comparison study can attribute costs accurately.

**Adding an agent architecture**: create `agents/<name>.py` exposing a class with `async run(question: str) -> <name>Result`. The Result must expose `answer`, `iterations`, `rag_calls`, `agent_usage`, `cost_usd`, and `latency_seconds` (see `ReActResult` for the shape). Wire it into the `_run_agent` dispatch in `app.py` and add the name to the `AgentArchitecture` Literal. Reuse `build_rag_tool` from `agents/tools/rag_tool.py` for HTTP calls into `/query` — never bypass the service boundary by importing `RAGOrchestrator` directly. Use the tool-aware scripted fake LLM (see `tests/test_agents/test_react.py`) to write deterministic tests.

**Adding a retriever**: subclass `Retriever` in `retrievers/`, implement `async search(query: str, k: int) -> list[SearchResult]` — encapsulating both the query embedding step (if any) and the index search. Add a `Literal` value to `RetrievalMode` in `config.py` and a dispatch branch to `build_retriever()` in `retrievers/__init__.py`. Compose `VectorStore.search` (dense kNN) and `VectorStore.search_bm25` (BM25) as primitives; if fusion is needed, see `HybridRetriever._rrf_fuse` for the Reciprocal Rank Fusion pattern. Tests go in `tests/test_retrievers.py` (mocks) + `tests/test_integration.py` (real OpenSearch).

### Key design constraints

- **One provider per deployment** — switching providers requires full re-ingestion (vector spaces are model-specific, and the index name encodes dimensions).
- **`SemanticChunker` is async-only** — call via `await chunker.achunk(text)`, never `chunk()`. Calling `chunk()` raises `NotImplementedError`.
- **`embed()` and LLM `generate()`/`generate_with_usage()` are synchronous** — async callers must wrap them in `asyncio.to_thread` (see `pipeline.py` and `rag.py` for the pattern). Calling sync functions directly from async code blocks the event loop.
- **`AudioLoader`/`ImageLoader` require Settings injection** — `get_loader_for_file()` must receive `settings` or these loaders fall back to defaults (no API key, no tesseract path).
- **Agents call `/query` over HTTP, never import `RAGOrchestrator` directly** — this is the production service boundary (matches LangGraph Cloud / Bedrock Agents / OpenAI Assistants). Configured via `Settings.agent_rag_url`. The `/query` response carries token usage so agents can attribute costs end-to-end without bypassing the boundary.

## Fragile Areas — Handle With Care

### Loaders
- `ImageLoader` shells out to Tesseract — if Tesseract is not installed, OCR silently returns empty text via pytesseract's fallback
- `AudioLoader` in API mode requires `OPENAI_API_KEY` — missing key raises at runtime, not at startup
- `AudioLoader` in local mode downloads the Whisper model on first call — cold start can take minutes
- `AudioLoader` files >24 MB are chunked via pydub before transcription (Whisper API has a 25 MB cap) — requires `pydub` + system `ffmpeg`; if either is missing, files >24 MB hard-fail with a clear message
- Unknown file extensions fall back to `TextLoader` — binary files will produce garbage text with no error
- HTML loader requires `trafilatura` — not pinned as a runtime dep yet; missing package raises at first HTML ingest

### Chunker
- `SentenceChunker` breaks on scanned PDFs — text extraction produces garbled sentences with no whitespace boundaries
- Always check input source type before chunking; add `source_type` validation at the top of the chunking step
- `SemanticChunker` is async-only — NEVER call `.chunk()` directly, always use `await .achunk()`. Calling `chunk()` raises `NotImplementedError`.

### Embedder
- Rate limits are not handled beyond tenacity retry — if the provider 429s repeatedly, the pipeline silently drops documents
- Always verify retry exhaustion behavior when changing embedding providers
- `embed()` is synchronous — never call from async context without `asyncio.to_thread`
- **OpenAI 2048-input ceiling**: `OpenAIProvider.embed` transparently batches at `_OPENAI_EMBED_BATCH_LIMIT = 2048` (module constant). `SemanticChunker.achunk` further pre-batches sentences at `_SENTENCE_EMBED_BATCH = 1000`. If a future provider raises or lowers its limit, tune the constants — they exist precisely so the ceiling lives in one place per layer.

### Vector Store / Upsert
- Dedup key is SHA-256 of document content — if upstream changes how content is extracted, existing documents won't be re-ingested even if content changed
- Index name encodes model name and dimensions (`embeddings-{model}-{dims}`) — switching models requires full re-ingestion and index migration
- `bulk_upsert` raises `RuntimeError` on any item-level failure — the successful items are still committed; only the error is surfaced
- **50 MB coordinating-bytes ceiling**: `bulk_upsert` batches at `_BULK_UPSERT_BATCH = 500` chunks per request to stay well under OpenSearch's default coordinating-bytes limit (a 1536-dim float32 vector ≈ 15 KB of JSON; 500 × 15 KB ≈ 7.5 MB)
- `search` (dense kNN) and `search_bm25` (keyword) are primitives only — fusion logic lives in `HybridRetriever` under `retrievers/`. Both accept an optional `filter: dict | None` for metadata constraints (kept symmetric so hybrid retrieval doesn't silently filter only one side).

### Retrievers (`retrievers/`)
- `Retriever` ABC's contract is `async search(query: str, k: int) -> list[SearchResult]` — encapsulates query embedding + index search. `RAGOrchestrator` depends on this abstraction, not on `VectorStore` or `EmbeddingProvider` directly.
- `HybridRetriever` uses equal-weight Reciprocal Rank Fusion (RRF, `k_const=60`). Do not change the weighting without re-running evals — `docs/EVAL_EXPERIMENTS.md` records what's been measured.
- `HybridRetriever.search` oversamples candidates: `candidate_size = max(2 * k, 20)`. The floor prevents starvation at small `k`; the linear growth preserves the fusion's asymptotic property.

### Config
- `opensearch_index` is derived from model name + dimensions when not set — a startup warning fires if you override it explicitly, bypassing the safety naming
- `MODEL_DIMENSIONS` in config.py is the single source of truth — new models must be registered here or dimension derivation silently uses wrong values
- `Settings.retrieval_mode: RetrievalMode = "dense"` controls which retriever `app.py` constructs. Set `RETRIEVAL_MODE=hybrid` to opt in to BM25 + dense fusion. The recommended-corpus-scale tradeoff lives in `docs/EVAL_EXPERIMENTS.md`.

### Agents (`agents/`)
- **Agents call `/query` via HTTP — never `RAGOrchestrator` directly.** This is the production service boundary; bypassing it would also bypass the token-usage tracking that flows through the `usage` field in the `/query` response. `Settings.agent_rag_url` configures the URL (defaults to `http://localhost:8000`).
- **Cost is summed from two sources**: the agent's own LLM calls (extracted from `AIMessage.usage_metadata` in the message trace) AND each `/query` invocation's `usage` field (accumulated in `UsageTracker`). Missing either side silently undercounts in the comparison study.
- **`agents/cost.py:PRICING` is the single source of truth for model prices.** `compute_cost()` raises `KeyError` on unknown models — that's intentional. Silent zero-cost rows would corrupt the leaderboard.
- **Test pattern for tool-calling agents (ReAct)**: `FakeChatWithTools` in `tests/test_agents/test_react.py` subclasses LangChain's `FakeMessagesListChatModel` to make `bind_tools()` a no-op. Preprogram `AIMessage(tool_calls=...)` + `AIMessage(content=...)` sequences.
- **Test pattern for structured-output agents (Plan-and-Execute)**: `ScriptedStructuredLLM` in `tests/test_agents/test_plan_and_execute.py` mimics the shape returned by `llm.with_structured_output(Schema, include_raw=True)`. Tests override `agent._planner_llm` / `agent._replanner_llm` directly with this fake. Reuse this pattern for any agent using `with_structured_output`.
- **State accumulation in raw StateGraphs**: when nodes contribute to a list field across multiple invocations (e.g., `agent_messages` in Plan-and-Execute), the field MUST be `Annotated[list[T], operator.add]` — the default reducer is "replace" and you'll silently lose data. Conditional-edge functions also cannot mutate state; safety fallbacks like cap-enforcement must live in nodes.
- **`/agent/query` recursively calls `/query` on the same process** when running standalone (`uvicorn rag_pipeline.app:app`). This works but is suboptimal in real production — split into two services with `agent_rag_url` pointing at the RAG host.

### Eval suite (`tests/evals/`)
- **Judge calibration is non-negotiable**: `calibrate_judges.py` hard-fails if any judge < 0.90 agreement with humans. Don't lower the threshold — re-prompt the judge or relabel ambiguous calibration examples instead.
- **Eval index is namespaced by git SHA**: `evals-apollo11-{sha}`. Stale indexes from old commits accumulate in OpenSearch; clean periodically with `curl -X DELETE "localhost:9200/evals-apollo11-*"` or use `--sha <pinned>` to reuse one.
- **`EVAL_INDEX_SHA` env var** lets `conftest.py` decouple from `git rev-parse HEAD` — used in CI to point at the freshly-ingested CI index.
- **Agent comparison harness** (`test_agent_comparison.py`) needs the `agent_uvicorn` subprocess fixture — agents make real HTTP calls (not in-process TestClient) because they use `httpx.AsyncClient`. The fixture binds port 8765 (not 8000, to avoid colliding with developer's local server) and refuses to start if the port is busy. Env-injects `OPENSEARCH_INDEX` + `AGENT_RAG_URL`. Both env vars together let the route handler build agents whose tools loop back to the same subprocess.
- **`AGENT_COMPARISON_LIMIT=N`** lets smoke runs target a small prefix (e.g. `AGENT_COMPARISON_LIMIT=3 pytest tests/evals/test_agent_comparison.py -k react`). **`AGENT_COMPARISON_ALL=1`** switches from the 30 human-curated pairs to the full 200-pair set (still mostly Ragas-synthetic).
- **Faithfulness judge is intentionally not applied to agent answers** — `/agent/query` returns `rag_calls` summaries (counts only), not the retrieved chunk text. Re-enabling needs the `AgentRAGCall` + `RAGCallRecord` schemas to retain source chunks, which is a separate piece of work documented in `docs/AGENTS.md`.
- **Pipeline short-circuits on empty extracted text**: photos with no OCR text, silent audio, image-only PDFs return `chunk_count=0` instead of raising. Document is NOT recorded in OpenSearch (`document_exists` returns False on rerun) — re-OCR/re-transcribe happens on next ingest. Costly for Whisper but cheap for Tesseract.
- **v1 reports without thresholds**: Tier 1 tests pass even with bad numbers. After baseline is captured in `docs/EVAL_BASELINE.md`, thresholds will be added in a follow-up PR at `baseline × 0.95`.
- **Phoenix is OBSERVABILITY ONLY**: if Phoenix is unreachable, evals still run (soft fail). Don't depend on traces for correctness checks.
- **Phoenix is wired in production too**, not just evals: `app.py` calls `register(auto_instrument=True)` + `FastAPIInstrumentor.instrument_app(app)` + `HTTPXClientInstrumentor().instrument()` at *construction time* (not lifespan — middleware insertion is too late by then). Requires the `[tracing]` extra to be installed; the lifespan soft-fail catches `ModuleNotFoundError` so missing `[tracing]` silently disables tracing rather than crashing the app. Watch the startup log for `🔭 OpenTelemetry Tracing Details 🔭` to confirm it's active.
- **CI skips the 87 MB audio** via `--skip-audio` flag on `ingest_corpus.py` — saves ~$0.37 Whisper per run × 30 nightly runs/month. Local dev still ingests audio; chunked Whisper transcription is exercised by unit tests in `tests/test_loaders/test_audio_loader.py`.

## Slash Commands

- `/review-pr` — Reviews current git diff for logic errors, missing error handling, test coverage gaps, and performance concerns. Outputs structured review with severity levels.
- `/debug-ingestion` — Diagnoses ingestion pipeline failures. Checks chunker input, embedder rate limits, and upsert dedup key collisions.
- `/gen-tests` — Generates pytest tests for the current file or function. Uses existing test patterns from `tests/` as reference.

## Team Context

- Flag anything that could cause silent data loss in the vector store
- Be explicit about WHY a change is needed, not just what
- All new loaders must subclass `BaseLoader` — no standalone functions
- All new chunkers must subclass `BaseChunker` — no standalone functions
- All new embedding providers must register dimensions in `MODEL_DIMENSIONS`
- Never read env vars directly — always go through `config.py`
- PR reviews should flag missing retry logic on any external API call
- **Keep this file in sync with the code** — stale CLAUDE.md is a defect
- **Clean up agent worktrees after applying their changes** — `git worktree remove .claude/worktrees/<id>` then `git branch -d <branch>`; worktrees are temporary workspaces, not long-lived branches

### Coding discipline — invoke the Karpathy guidelines

Before any non-trivial coding work (writing new features, reviewing diffs,
refactoring), invoke the `andrej-karpathy-skills:karpathy-guidelines` skill.
It enforces four rules that have repeatedly caught LLM coding pitfalls in
this repo:

1. **Think before coding** — state assumptions, surface tradeoffs, ask
   when uncertain. Don't pick interpretations silently.
2. **Simplicity first** — minimum code that solves the stated problem. No
   speculative abstractions. If 200 lines could be 50, rewrite.
3. **Surgical changes** — touch only what's required. Don't "improve"
   adjacent code, comments, or formatting. Match existing style.
4. **Goal-driven execution** — define verifiable success criteria up
   front. Run them. Loop until they pass.

The retrospective on the eval-framework session: scope ballooned (24 tasks
where ~12 would have served) and a few decisions were drafted without
verification (broken NASA URLs caught by a subagent). Both are failures
the Karpathy rules catch when applied prospectively. Invoke first, draft
second.

### Push policy

**Commit frequently. Push sparingly.** Frequent pushes burn CI minutes,
clutter the remote history, and (in this repo) accidentally force-sync
`main` from `develop`.

Push to origin only when one of these is true:
- The user explicitly says "push" / "ship" / equivalent
- End of a work session (genuine wrap-up checkpoint)
- About to open a PR
- CI is broken on origin and a fix is ready
- Stepping away from the work for a while

Do NOT push because:
- A single commit just landed and tests pass — that's a commit signal, not a push signal
- A doc cleanup or small refactor feels "done" — batch it with the next real push
- `main` and `develop` have drifted by one commit — let them drift; sync at session boundaries

Sync `main` from `develop` is a separate, deliberate action — not paired with every push.
A PreToolUse hook (`.claude/hooks/check-git-push.sh`) blocks `git push` commands
as a belt-and-suspenders guard; if it fires, confirm with the user before retrying.

## Testing Notes

- Mock queue and store are injected via `create_app()` factory in tests
- Never use real OpenSearch or SQS in unit tests
- Scanned PDF test fixtures live in `tests/fixtures/` — use these to reproduce chunker edge cases
- For loader tests, use `tests/fixtures/` files; do not make real Whisper API calls or Tesseract calls in unit tests — mock the underlying library
