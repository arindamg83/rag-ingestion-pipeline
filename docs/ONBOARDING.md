# Onboarding Guide

Generated from the [Understand-Anything](https://github.com/Lum1104/Understand-Anything) knowledge graph at `.understand-anything/knowledge-graph.json`. Regenerate with `/understand-anything:understand-onboard` after material changes.

> **Snapshot:** 298 nodes / 459 edges, commit `db1101a`, 134 files analyzed, 10 architectural layers. Graph contents reflect the src/ layout refactor, the four-architecture LangGraph agent comparison study, and the evaluation framework.

---

## Project Overview

**rag-ingestion-pipeline** — Production-grade RAG document ingestion pipeline with multi-provider embeddings (local, OpenAI, Bedrock), an OpenSearch HNSW vector store, and a query/streaming API; extended with a four-architecture LangGraph agent layer (ReAct, plan-and-execute, multi-agent, hierarchical) that calls `/query` as a tool for side-by-side comparison.

| | |
|---|---|
| Languages | Python, Markdown, TOML, YAML, Shell, JSON, HTML, Dockerfile, config |
| Frameworks (28 detected) | FastAPI, Pydantic, Uvicorn, Starlette, **LangGraph, LangChain (Anthropic + OpenAI)**, Anthropic SDK, OpenAI SDK, AWS SDK (boto3), OpenSearch, Sentence Transformers, spaCy, BeautifulSoup, Tenacity, pypdf, pydub, OpenAI Whisper, httpx, respx, aiohttp, pytest, **DeepEval, Ragas, Arize Phoenix**, Docker, Docker Compose, GitHub Actions |
| Graph snapshot | 298 nodes, 459 edges, commit `db1101a` |
| Layout | `src/` package (`src/rag_pipeline/`), tests at `tests/`, dev scripts at `scripts/`, docs at `docs/` |

---

## Architecture Layers

10 layers identified. The first six are the production code path; the rest are supporting.

### 1. API & Orchestration (4 files)
FastAPI HTTP surface (`app.py`) plus the orchestration modules that coordinate ingestion (`pipeline.py`), RAG query/streaming (`rag.py`), and the in-process job queue (`queue.py`). Endpoints: `/ingest`, `/query`, `/query/stream`, `/agent/query`, `/health`.
- **`src/rag_pipeline/app.py`** [complex] — application factory, all endpoints, lifespan-scoped provider construction, `_run_agent` dispatch, `_build_chat_model` factory for agents
- **`src/rag_pipeline/pipeline.py`** [moderate] — linear `load → chunk → embed → store` orchestration with SHA-256 dedup and tenacity retry
- **`src/rag_pipeline/rag.py`** [complex] — query orchestration: embed query, retrieve, format context, LLM synthesize, stream; returns `usage` for downstream agent cost tracking
- **`src/rag_pipeline/queue.py`** [moderate] — in-process async job queue (`asyncio.create_task` per job)

### 2. Agent Architectures (9 files) — NEW since previous graph
LangGraph-based agent layer with four production patterns plus shared cost/latency/tools utilities. Each agent calls `/query` over HTTP as a tool and tracks tokens end-to-end.
- **`src/rag_pipeline/agents/react.py`** [complex] — ReAct loop on `langgraph.prebuilt.create_react_agent`; iterates until LLM produces a non-tool-calling message
- **`src/rag_pipeline/agents/plan_and_execute.py`** [complex] — planner → executor → replanner StateGraph with `with_structured_output(Plan)`
- **`src/rag_pipeline/agents/multi_agent.py`** [complex] — Researcher → Critic → Synthesizer with critic-driven revision loop
- **`src/rag_pipeline/agents/hierarchical.py`** [complex] — Manager classifies (shallow/broad/deep) and dispatches to specialist workers
- `agents/tools/rag_tool.py` — LangChain `StructuredTool` wrapping `/query` over HTTP; the service boundary that all four architectures share
- `agents/cost.py` — pricing table + `compute_cost`; single source of truth for agent token cost attribution
- `agents/latency.py` — p50/p95/p99 helpers for per-architecture latency summaries

### 3. Document Loaders (9 files)
Seven concrete loaders covering 21 file extensions plus base ABC and factory dispatch via `LOADER_REGISTRY`.
- `loaders/base.py` — `BaseLoader` ABC
- `loaders/__init__.py` — registry + `get_loader_for_file(filename, settings)`
- Concrete loaders: `pdf.py`, `text.py`, `json_loader.py`, `markdown.py`, `web.py` (HTML via trafilatura), `image.py` (Tesseract OCR), `audio.py` (Whisper, chunked path for files > 24 MB)

### 4. Chunking Strategies (7 files)
Five interchangeable strategies behind `BaseChunker`. Sync `chunk()` is primary; only `SemanticChunker` is **async-only** (its sync `chunk()` raises `NotImplementedError`).
- `chunkers/base.py` — ABC
- `fixed.py`, `recursive.py` (default), `sentence.py` (spaCy), `structured.py` (Markdown/HTML aware), `semantic.py` (async-only)

### 5. Embedding Providers (5 files)
Pluggable backends behind `EmbeddingProvider`. Construction via `EmbeddingProviderFactory.create(settings)`. **One per deployment** (vector spaces are model-specific; the OpenSearch index name encodes model+dimensions).
- `embedding_providers/__init__.py` — factory
- `base.py` — ABC
- Concrete: `local_provider.py` (Sentence Transformers), `openai_provider.py`, `bedrock_provider.py` (Titan/Cohere via Bedrock)

### 6. LLM Providers (5 files)
Three LLM backends behind `BaseLLMProvider`. Each implements sync `generate()`, async `stream()`, **and** sync `generate_with_usage(prompt, max_tokens) → (str, LLMUsage)`. The latter is what surfaces token counts to the `/query` response so agents can compute end-to-end cost.
- `llm_providers/__init__.py` — `LLMProviderFactory.create(settings)`
- `base.py` — ABC + `LLMUsage` dataclass
- Concrete: `anthropic.py`, `openai.py`, `bedrock.py`

### 7. Persistence, Config & Utilities (6 files)
- **`src/rag_pipeline/vector_store.py`** [complex] — async OpenSearch HNSW wrapper. Index name encodes embedding model + dimensions (`embeddings-{model}-{dims}`); switching models requires full re-ingestion
- `config.py` — Pydantic `Settings`, the sole source of truth for env-driven configuration; `MODEL_DIMENSIONS` registry
- `embedding_costs.py` — pre-flight embedding cost estimation (distinct from `agents/cost.py` which handles per-call LLM cost accounting)
- `pyproject.toml`, `.env.example`, package `__init__.py`

### 8. Test Suite (39 files, 446 collected tests)
Pytest unit + integration tests for every loader, chunker, embedding/LLM provider, agent architecture, and the FastAPI endpoints. Most use `unittest.mock`; agent tests use `respx` for HTTP mocking and dependency-inject fake `BaseChatModel` instances.
- 24 main test files (`tests/test_*.py`) — production-mirror tests
- 7 agent tests (`tests/test_agents/`) — per-architecture coverage
- 8 loader tests (`tests/test_loaders/`) — per-loader coverage including audio chunking edge cases

### 9. Evaluation Framework (22 files)
Calibrated LLM judges (faithfulness, answer relevance, task success — gpt-4o-mini, hard-gated at ≥0.90 agreement with humans), Apollo 11 multimodal corpus, Tier 1 (deterministic retrieval) + Tier 2 (LLM-judge) metrics.
- `tests/evals/_metrics.py` — Tier 1 metrics (hit_rate@k, recall@k, MRR, context_precision)
- `tests/evals/judges/` — `BaseJudge` ABC + 3 concrete judges + `calibration_report.json`
- `tests/evals/golden/` — JSONL Q&A schema + golden set methodology
- `tests/evals/scripts/` — `fetch_corpus`, `ingest_corpus` (namespaces by git SHA), `calibrate_judges`, `generate_synthetic`
- `tests/evals/corpus/` — Apollo 11 PDF + transcripts + manifest with SHA-256 verification
- **`tests/evals/test_agent_comparison.py`** — Tier 2 comparison harness: 4 architectures × 30 human Q&A. Spins up a uvicorn subprocess (`agent_uvicorn` fixture, port 8765) so agent HTTP tool calls work in-process. Reports land in `tests/evals/reports/agent-{arch}-{timestamp}.json`.
- **`tools/agent_comparison_report.py`** — CLI that renders the 4 per-architecture JSONs as a markdown leaderboard. See `docs/AGENTS.md` for the n=30 results.

To run the agent comparison locally:
```bash
pip install -e ".[dev,evals]"
docker-compose up -d opensearch
python -m tests.evals.scripts.ingest_corpus   # only if eval index is empty
pytest tests/evals/test_agent_comparison.py -m eval_tier2 -v   # 4 arch × 30 Q&A, ~$2, ~40 min
python tools/agent_comparison_report.py tests/evals/reports/agent-*.json
# Smoke run on a 3-pair subset: AGENT_COMPARISON_LIMIT=3 pytest ... -k "react"
# Full 200-pair run: AGENT_COMPARISON_ALL=1 pytest ...
```

### 10. Documentation, Infrastructure & CI (27 files)
- **Docs**: `README.md`, `CLAUDE.md`, `docs/AGENTS.md` (agent comparison study, n=5 preliminary results), `docs/architecture.md`, `docs/EVAL.md`, `docs/EVAL_BASELINE.md`, `docs/TESTING.md`, `docs/SPRINT.md`, `docs/PHASE-4-DESIGN.md`, `docs/ONBOARDING.md` (this file)
- **Infra**: `Dockerfile` (multi-stage), `docker-compose.yml` (api + opensearch + phoenix)
- **CI**: `.github/workflows/tests.yml` (PR gate), `.github/workflows/evals-nightly.yml` (manual/labeled Tier 2 with OpenSearch service), `.github/workflows/claude-pr-review.yml`
- **Dev tooling**: `tools/compare_eval_runs.py` (diff two eval reports), `tools/agent_comparison_report.py` (render n=30 leaderboard)
- **Tooling**: `.claude/hooks/check-git-push.sh` (PreToolUse hook), `.claude/settings.json`

---

## Key Concepts

### The sacred flows

Both pipelines are strictly linear:
- **Ingestion**: `load → chunk → embed → store`
- **Query**: `embed_query → k-NN search → format_context → LLM generate`

The agent layer wraps `/query` as a tool but never bypasses it — the HTTP boundary is intentional.

### HTTP service boundary for agents

Every agent calls `/query` over HTTP (`agent_rag_url` setting), not via direct `RAGOrchestrator` import. This matches the production pattern used by LangGraph Cloud / AWS Bedrock Agents / OpenAI Assistants and lets agents track token cost via the `usage` field in the `/query` response. Bypassing the boundary would silently break cost attribution.

### Dual-source cost accounting

Each agent run sums two cost streams:
1. **Agent LLM tokens** — extracted from `AIMessage.usage_metadata` across every step of the LangGraph trace
2. **Tool LLM tokens** — each `/query` invocation's `usage` field, accumulated in a `UsageTracker`

Missing either side under-counts the architecture's true cost. The pricing table (`agents/cost.py:PRICING`) raises `KeyError` on unknown models — intentional, since silent zero-cost rows would corrupt the comparison study leaderboard.

### Async/sync boundary

Provider `embed()` and LLM `generate()` are **synchronous** (the SDKs are blocking). Async callers wrap them in `asyncio.to_thread` to keep the FastAPI event loop free. This pattern lives in `pipeline.py` and `rag.py`. **If you add a new async caller of a sync provider, follow the same pattern** or you will block all concurrent requests.

### Idempotency via SHA-256

Document ID = SHA-256 of raw file bytes. Re-uploading the same file is a no-op. **If you change how text is extracted from bytes, identical-content files will not re-ingest** — they're already in the index.

### Factory pattern, not direct construction

Never `AnthropicProvider(...)` directly outside tests. Use `LLMProviderFactory.create(settings)` and `EmbeddingProviderFactory.create(settings)`. Same applies to agents: `_run_agent(architecture, llm, ...)` injects a pre-built `BaseChatModel` rather than letting each agent construct its own — provider-agnostic, auth wired in one place (`_build_chat_model`).

### One embedding model per deployment

Vector spaces are model-specific. The OpenSearch index name encodes the model + dimensions (`embeddings-{model}-{dims}`). Switching embedding providers requires a full re-ingestion behind an alias flip. Switching LLM providers is free (no re-ingestion).

### `SemanticChunker` is async-only

`chunkers/semantic.py` raises `NotImplementedError` from sync `chunk()`. Always call `await chunker.achunk(text)` for that chunker, never `.chunk()`. Documented fragile area.

### Eval judge calibration is a hard gate

`calibrate_judges.py` hard-fails if any judge falls below 0.90 agreement with humans. The threshold is not negotiable — re-prompt the judge or relabel ambiguous calibration examples instead of lowering the bar.

---

## Guided Tour

Recommended reading order for a new contributor. The dashboard at `/understand-anything:understand-dashboard` walks through these steps interactively; this is the same path, prose form.

1. **Project Overview** — `README.md` + `CLAUDE.md`: what this is, how Claude Code interacts with it, project status and fragile areas
2. **FastAPI Entry Point and Config** — `src/rag_pipeline/app.py` + `config.py`: the `create_app()` factory, the four endpoints (`/ingest`, `/query`, `/query/stream`, `/agent/query`), Pydantic `Settings` as single source of truth
3. **Ingestion Pipeline and Work Queue** — `pipeline.py` + `queue.py`: the linear `load → chunk → embed → store` flow with SHA-256 dedup, tenacity retry, and in-process async job dispatch
4. **Document Loaders** — `loaders/base.py` + `loaders/__init__.py` + a representative loader (`text.py` for simple, `pdf.py` for digital text, `audio.py` for the complex Whisper chunking case)
5. **Chunking Strategies** — `chunkers/base.py` + `__init__.py` + `recursive.py` (default) + `semantic.py` (the async-only case to internalise the gotcha)
6. **Embedding and LLM Providers** — both factories and both ABCs side-by-side: `embedding_providers/{base,__init__}.py` + `llm_providers/{base,__init__}.py`. Note `LLMUsage` on the LLM side — that's the dataclass that surfaces token cost to agents
7. **Vector Store** — `vector_store.py`: OpenSearch HNSW wrapper, the index-naming invariant, dedup mechanics, and the search interface that `rag.py` consumes
8. **RAG Query Orchestrator** — `rag.py`: the read side; embed → search → format prompt → generate; how `usage` flows out to agents via the response
9. **Agent Tool Boundary** — `docs/AGENTS.md` + `agents/tools/rag_tool.py` + `agents/cost.py`: the thesis of the four-architecture study, the LangChain `StructuredTool` boundary, and the dual-source cost-accounting model
10. **Agent Architectures (ReAct + the Other Three)** — `agents/__init__.py` + `react.py` (simplest) + `plan_and_execute.py` + `multi_agent.py` + `hierarchical.py`. Read in order: ReAct first to see the prebuilt pattern, then the three custom StateGraph implementations to see how routing, structured outputs, and parallel fan-out differ
11. **Tests and Integration Coverage** — `tests/test_integration.py` (the only place real OpenSearch + real embeddings are exercised; LLM still mocked) + `tests/test_app.py` for the typical mocked-DI pattern. Then peek at `tests/test_agents/test_react.py` to see the scripted fake LLM pattern used for deterministic agent tests
12. **Evaluation Framework and CI** — `docs/EVAL.md` + `tests/evals/conftest.py` + `.github/workflows/evals-nightly.yml`: the methodology, the fixtures that namespace by git SHA, and the CI that runs Tier 2 nightly with real corpus + real judges

---

## Complexity Hotspots

Files marked `complex` in the graph — approach these carefully. They concentrate the system's load-bearing logic and most subtle invariants.

### Production code
| File | Why it's complex |
|---|---|
| `src/rag_pipeline/app.py` | FastAPI factory + lifespan-scoped wiring of every provider; `_run_agent` dispatch over four architectures; `_build_chat_model` factory that has to support multiple providers |
| `src/rag_pipeline/rag.py` | Streaming + sync/async crossover + prompt construction + source attribution + usage propagation. Bridge between RAG and agent layers |
| `src/rag_pipeline/vector_store.py` | HNSW index lifecycle (ensure_index, model-derived naming), dedup mechanics, bulk_upsert error surfacing, dimension-mismatch guards |
| `src/rag_pipeline/agents/{react,plan_and_execute,multi_agent,hierarchical}.py` | Each implements a distinct LangGraph topology. All four interact with the same `RAGTool` and the same cost accounting but have very different routing logic |
| `src/rag_pipeline/llm_providers/{anthropic,openai,bedrock}.py` | Sync `generate`, async `stream`, AND `generate_with_usage` — three execution modes per provider plus SDK-specific error mapping |
| `src/rag_pipeline/loaders/audio.py` | Whisper API path + local Whisper path + chunked-Whisper path for files >24 MB (requires pydub + ffmpeg). Multiple failure modes |
| `src/rag_pipeline/chunkers/semantic.py` | Async-only chunker that embeds sentences and merges by cosine similarity. Sync `.chunk()` raises — easy to misuse |
| `src/rag_pipeline/chunkers/structured.py` | Routes Markdown / HTML / plain text to different splitters; recursive fallback for oversized sections |

### Tests worth understanding before changing
| File | Why |
|---|---|
| `tests/test_integration.py` | The only test that hits real OpenSearch. Required to keep green before any vector-store change |
| `tests/test_rag.py` + `tests/test_app_query.py` + `tests/test_app_agent.py` | The endpoint-level contract tests; document the response shapes (including `usage`) that agents depend on |
| `tests/test_agents/test_*.py` | The scripted-fake-LLM pattern for deterministic agent tests. Studying one (e.g. `test_react.py`) before adding a new agent saves time |
| `tests/test_loaders/test_audio_loader.py` | The chunked-Whisper edge cases (>24 MB, missing pydub, missing ffmpeg) |
| `tests/test_llm_providers.py` | Every provider × every mode. Add a new LLM provider here first |

### Docs to read before changing the architecture
| File | Why |
|---|---|
| `CLAUDE.md` | Project status, fragile areas, extension points, conventions (push policy, doc-sync rule). **Read first if you're new.** |
| `docs/AGENTS.md` | The agent comparison study writeup with n=5 preliminary results. Required context before adding a fifth architecture |
| `docs/architecture.md` | Authoritative system-design reference with component diagrams |
| `docs/EVAL.md` | Methodology for the eval framework — judges, calibration, Tier 1/2 separation |
| `docs/PHASE-4-DESIGN.md` | Deferred future-state design for SQS workers and DynamoDB job tracking. Theory only, but anchors the production roadmap |

---

## Quick References

- **First contribution path**: README → CLAUDE.md → ONBOARDING (this file) → docs/architecture.md → pick a layer
- **Adding a loader**: subclass `BaseLoader`, register extensions in `LOADER_REGISTRY` (`loaders/__init__.py`), update `get_loader_for_file()` if it needs config, add a `tests/test_loaders/test_<name>.py`
- **Adding a chunker**: subclass `BaseChunker`, register the key in `ChunkerType` in `config.py`, override `achunk()` only if async I/O is needed
- **Adding an embedding provider**: subclass `EmbeddingProvider`, add the model to `MODEL_DIMENSIONS` in `config.py`, add a branch to `EmbeddingProviderFactory.create()`
- **Adding an LLM provider**: subclass `BaseLLMProvider` (implement all three of `generate` / `stream` / `generate_with_usage`), add to `LLMProviderFactory.create()`, register pricing in `agents/cost.py:PRICING`
- **Adding an agent architecture**: create `agents/<name>.py` exposing a class with `async run(question: str) → <Name>Result`. Result must expose `answer`, `iterations`, `rag_calls`, `agent_usage`, `cost_usd`, `latency_seconds`. Wire into `_run_agent` in `app.py` and the `AgentArchitecture` Literal. Use scripted fake LLM in tests (see `tests/test_agents/test_react.py` for the pattern)

---

For automated graph regeneration after material changes:
```
/understand-anything:understand --full       # rebuilds knowledge-graph.json
/understand-anything:understand-domain        # rebuilds domain-graph.json
/understand-anything:understand-onboard       # regenerates this file
```
