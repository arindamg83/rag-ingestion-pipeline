# Onboarding — rag-ingestion-pipeline

> Generated from `.understand-anything/knowledge-graph.json` (commit `c8ee3b6`).
> **343 nodes / 677 edges** across **155 file-level artifacts** in **10 architectural layers**.

A production-grade Retrieval Augmented Generation pipeline with multimodal corpus support, a pluggable Retriever abstraction (Dense + Hybrid BM25/RRF), four LangGraph agent architectures, and a calibrated eval framework with A/B/C/D retrieval diagnostics.

**Languages:** Python (primary), Markdown, YAML, Dockerfile, TOML, JSON, HTML, Shell.
**Frameworks (highlights):** FastAPI, Pydantic, Uvicorn, LangChain, LangGraph, OpenAI SDK, Anthropic SDK, OpenSearch, Sentence Transformers, Ragas, DeepEval, Arize Phoenix, Pytest, Docker.

---

## How to use this guide

- **First read:** the [Architecture Layers](#architecture-layers) section — gives you the 10-layer mental model. Skim, don't memorize.
- **Then:** walk the [Guided Tour](#guided-tour) (12 steps from FastAPI entry point through the eval framework). This is the fastest path from "I have the repo cloned" to "I can change something safely."
- **When stuck:** check [Complexity Hotspots](#complexity-hotspots) — these are the files that warrant slow, careful reading.
- **When extending:** see [Extension Points](#extension-points) for the pluggable abstractions (loader, chunker, embedding provider, LLM provider, retriever, agent).

---

## Architecture Layers

The codebase decomposes into 10 layers, organized from data ingestion at one end to developer ergonomics at the other.

### 1. Ingestion Pipeline (21 files)

Pluggable load → chunk → embed components: 7 file loaders covering 21 extensions, 5 chunking strategies, and 3 embedding providers that feed documents into the vector store.

- **`src/rag_pipeline/loaders/`** — 7 loaders subclass `BaseLoader`: audio (Whisper API + local), image (Tesseract OCR), PDF, HTML (trafilatura + BeautifulSoup fallback), JSON/JSONL, Markdown, plain text. Dispatched by extension via `get_loader_for_file()`.
- **`src/rag_pipeline/chunkers/`** — 5 strategies subclass `BaseChunker`: `FixedSizeChunker`, `RecursiveChunker` (default), `SentenceChunker` (spaCy), `StructuredChunker` (Markdown/HTML heading-aware), `SemanticChunker` (async-only, embedding-similarity boundaries with batch size 1000).
- **`src/rag_pipeline/embedding_providers/`** — 3 providers subclass `EmbeddingProvider`: `OpenAIProvider` (transparent batching at 2048-input ceiling), `BedrockProvider`, `LocalProvider` (sentence-transformers, no API key).

### 2. Retrieval Layer (4 files)

Pluggable retriever abstraction that mediates between the RAG orchestrator and OpenSearch for query-time chunk retrieval.

- **`retrievers/base.py`** — `Retriever` ABC: `async search(query: str, k: int) -> list[SearchResult]`.
- **`retrievers/dense.py`** — `DenseRetriever`: embeds the query and calls `VectorStore.search` (HNSW kNN).
- **`retrievers/hybrid.py`** — `HybridRetriever`: fans out to dense kNN AND BM25 in parallel via `asyncio.gather`, fuses with equal-weight Reciprocal Rank Fusion (`_RRF_K = 60`). Oversamples at `candidate_size = max(2*k, 20)`.
- **`retrievers/__init__.py`** — `build_retriever()` factory dispatched on `Settings.retrieval_mode`.

### 3. RAG Service & API (13 files)

FastAPI service surface, RAG query orchestrator, ingestion orchestration, LocalQueue, OpenSearch vector store, configuration, embedding cost estimation, and the 3 LLM providers powering `/query` and `/query/stream`.

- **`app.py`** — FastAPI application factory wiring `/ingest`, `/query`, `/query/stream`, `/agent/query`, `/health`. Builds a `Retriever` via `build_retriever()` and injects it into `RAGOrchestrator`. Registers Phoenix OpenTelemetry instrumentation at construction time.
- **`rag.py`** — `RAGOrchestrator(retriever, llm_provider)` — depends on the `Retriever` abstraction; no direct dependency on `VectorStore` or `EmbeddingProvider`.
- **`pipeline.py`** — load → chunk → embed → store. Dedups by SHA-256 of content; embeds with tenacity retry; bulk-upserts `ChunkVector`s to `VectorStore`.
- **`vector_store.py`** — OpenSearch wrapper exposing `search` (dense kNN), `search_bm25` (BM25 lexical), `bulk_upsert` (batched at 500 chunks per request), `document_exists`. Single-strategy primitives only — fusion lives in `HybridRetriever`.
- **`llm_providers/`** — Anthropic, OpenAI, Bedrock subclasses of `BaseLLMProvider`. Each exposes sync `generate()`, async `stream()`, and `generate_with_usage()` so `/query` can surface token cost to agents.
- **`config.py`** — Pydantic `Settings` with all env-var defaults: provider names, model names, chunker type, OpenSearch URL, `retrieval_mode` (`"dense"` | `"hybrid"`), Phoenix endpoint.
- **`embedding_costs.py`** — Pre-flight ingestion cost estimator (token counts × per-1M pricing).
- **`queue.py`** — In-process `LocalQueue` for async `/ingest` jobs. Phase-4 swap target: SQS.

### 4. Agent Orchestration (9 files)

Four LangGraph agent architectures plus shared cost/latency tracking and the HTTP-based `rag_tool` that calls `/query` over the service boundary.

- **`agents/react.py`** — ReAct: prebuilt `create_agent` + thought→act→observe loop.
- **`agents/plan_and_execute.py`** — Planner → executor → replanner, with `with_structured_output(Plan, include_raw=True)`.
- **`agents/multi_agent.py`** — Researcher → Critic → Synthesizer with critic-driven revision loop on a raw LangGraph `StateGraph`.
- **`agents/hierarchical.py`** — Manager classifies intent and dispatches to shallow / broad / deep workers.
- **`agents/tools/rag_tool.py`** — LangChain `@tool` wrapping `/query` over HTTP. The production service boundary; agents never import `RAGOrchestrator` directly.
- **`agents/cost.py`** — Single source of truth for LLM pricing; `compute_cost()` raises `KeyError` on unknown models (intentional — silent zero-cost rows would corrupt the leaderboard).
- **`agents/latency.py`** — p50/p95/p99 helpers used by the n=30 comparison harness.

### 5. Unit & Integration Tests (43 files)

Pytest suite covering loaders, chunkers, embedding providers, retrievers, LLM providers, RAG orchestrator, vector store, queue, API routes, and agent architectures. **462 tests pass on a clean run; 6 integration tests auto-skip if OpenSearch is unreachable** rather than failing.

- Highest-density tests: `test_app_query.py`, `test_app_agent.py`, `test_vector_store.py`, `test_pipeline.py`, `test_rag.py`, and the four `test_agents/test_*` per architecture.
- `test_retrievers.py` covers `DenseRetriever`, `HybridRetriever`, and the RRF math via mocked vector stores.
- `test_integration.py` exercises the full Retriever → VectorStore → LLM path against real OpenSearch (auto-skip).
- `test_eval_judges.py` covers the parser's first-word-verdict preference.

### 6. Evaluation Framework (32 files)

Self-contained eval harness: Apollo 11 corpus, golden Q&A set with calibration data, LLM judges, Tier 1/2 retrieval and generation tests, agent-comparison harness.

- **Corpus (`tests/evals/corpus/`):** Apollo 11 multimodal assets (PDFs, audio, images, transcripts) with SHA-256 hashes in `MANIFEST.md`.
- **Golden set (`tests/evals/golden/`):** 200 Q&A pairs (30 human-curated with `gold_chunk_ids` + 170 synthetic). Plus 50 calibration examples for judges. Schema in `_schema.py`.
- **Judges (`tests/evals/judges/`):** `BaseJudge` + `AnswerRelevanceJudge` + `FaithfulnessJudge` (and inline `TaskSuccessJudge` in `test_end_to_end.py`). The `parse_binary_response` parser prefers first-word verdict to avoid false positives from keywords like "relevant" appearing in reason text.
- **Scripts (`tests/evals/scripts/`):**
  - `fetch_corpus.py` — download + SHA verify
  - `ingest_corpus.py` — ingest into git-SHA-namespaced index (`evals-apollo11-{sha}`)
  - `calibrate_judges.py` — non-negotiable gate at ≥ 0.90 human agreement
  - `generate_synthetic.py` — Ragas-style synthetic Q&A
  - `relabel_gold.py` — cross-chunker `gold_chunk_ids` remapper using word-aligned sliding-window phrase matching
  - `diagnose_retrieval.py` — per-question A/B/C/D bucketing (A: gold retrieved + correct; B: gold retrieved + wrong; C: gold missed but correct; D: real failure). The C bucket measures how narrow gold labels really are.
- **Tier 1 / Tier 2 tests:** `test_retrieval.py`, `test_generation.py`, `test_end_to_end.py`, `test_smoke.py`. Plus `test_agent_comparison.py` for the n=30 agent study (subprocess uvicorn fixture, real HTTP).

### 7. Developer Tooling (7 files)

- **`tools/agent_comparison_report.py`** — Markdown leaderboard renderer for agent comparison runs.
- **`tools/compare_eval_runs.py`** — Signed-delta markdown diff between two eval-report JSONs.
- **`notebooks/`** — `pipeline_walkthrough.ipynb` (load→chunk→embed→store + RAG query) + `agents_walkthrough.ipynb` (four architectures side-by-side).
- **`.claude/`** — Project Claude Code settings + the `check-git-push.sh` hook that guards against unintended pushes.

### 8. Infrastructure & CI/CD (5 files)

- **`Dockerfile`** — Multi-stage Python 3.12 slim image, non-root, preloaded spaCy model, uvicorn healthcheck on `:8000`.
- **`docker-compose.yml`** — RAG API + OpenSearch + LocalStack (for SQS) + Phoenix.
- **`.github/workflows/tests.yml`** — Unit suite + ruff on every push/PR.
- **`.github/workflows/evals-nightly.yml`** — Nightly Tier 1/Tier 2 eval against the current commit; skips audio to save Whisper budget.
- **`.github/workflows/claude-pr-review.yml`** — Automated PR review.

### 9. Project Configuration (10 files)

`pyproject.toml`, `requirements.in` / `requirements.txt`, `.env.example`, `.dockerignore`, plus the `.understand-anything/` metadata (knowledge graph, domain graph, fingerprints) consumed by this onboarding pipeline.

### 10. Documentation (11 files)

- **`README.md`** — Public-facing overview, quickstart, project structure, API reference.
- **`CLAUDE.md`** — Project guide for AI agents working on this repo: extension points, fragile areas, commands, conventions.
- **`docs/architecture.md`** — Component descriptions, request flows, class diagrams, module dependency graphs.
- **`docs/AGENTS.md`** — Four-architecture LangGraph comparison study writeup with the n=30 leaderboard.
- **`docs/EVAL.md`** — Methodology guide: calibrated judges, Tier 1/2 metrics, A/B/C/D diagnostic, retrieval modes.
- **`docs/EVAL_BASELINE.md`** — Frozen v1.0 baseline numbers (Tier 1/2 + agent comparison).
- **`docs/EVAL_EXPERIMENTS.md`** — Running log of post-baseline experiments + verdicts.
- **`docs/PHASE-4-DESIGN.md`** — Design doc for the deferred async-workers upgrade.
- **`docs/TESTING.md`** — How to run unit / integration / eval tests.
- **`docs/SPRINT.md`** — Historical sprint calendar (kept for reference).
- **`docs/ONBOARDING.md`** — This file.

---

## Guided Tour

A 12-step walk from entry point through eval framework. Each step names the files to read.

1. **Project Overview** — `README.md`, `CLAUDE.md`. Understand the goal and conventions before reading code.
2. **FastAPI Entry Point** — `src/rag_pipeline/app.py`. See how every route is wired and how the dependency factories assemble at startup.
3. **Configuration & The Settings Hub** — `src/rag_pipeline/config.py`. Single source of truth for env vars; defines `ChunkerType`, `EmbeddingProviderType`, `RetrievalMode`, `MODEL_DIMENSIONS`.
4. **Ingestion Pipeline: load → chunk → embed → store** — `src/rag_pipeline/pipeline.py`, `loaders/__init__.py`, `chunkers/base.py`, one concrete chunker (`recursive.py`).
5. **Embedding & LLM Providers** — `embedding_providers/__init__.py`, `embedding_providers/openai_provider.py`, `llm_providers/__init__.py`, `llm_providers/anthropic.py`. Factory pattern; sync embed wrapped in `asyncio.to_thread` from async callers.
6. **Vector Store: Dense kNN + BM25 Primitives** — `src/rag_pipeline/vector_store.py`. Single-strategy methods only (`search`, `search_bm25`); fusion is upstream.
7. **Retriever Abstraction: Dense, Hybrid, and RRF** — `retrievers/base.py`, `dense.py`, `hybrid.py`, `__init__.py`. The pluggability seam.
8. **RAG Orchestrator: `/query` and `/query/stream`** — `src/rag_pipeline/rag.py`. Depends only on `Retriever` + `BaseLLMProvider`.
9. **Agent Layer: Four LangGraph Architectures** — `agents/react.py`, `agents/plan_and_execute.py`, `agents/multi_agent.py`, `agents/hierarchical.py`. Read in order; complexity grows.
10. **Cost Attribution & The RAG Tool Boundary** — `agents/cost.py`, `agents/tools/rag_tool.py`, `agents/latency.py`. All agents call `/query` over HTTP — never import `RAGOrchestrator`.
11. **Eval Framework: Golden Set, Judges, n=30 Comparison** — `tests/evals/conftest.py`, `tests/evals/judges/base.py`, `tests/evals/test_retrieval.py`, `tests/evals/test_agent_comparison.py`. End with `tests/evals/scripts/diagnose_retrieval.py` for the A/B/C/D diagnostic.
12. **Containerization & CI/CD** — `Dockerfile`, `docker-compose.yml`, `.github/workflows/*.yml`.

---

## Complexity Hotspots

The files below carry the most logic per byte. Approach with care — most also have dedicated test files.

| File | Why it's complex |
|---|---|
| `agents/hierarchical.py` | Manager classifies + dispatches to 3 worker types + synthesizer; LangGraph `StateGraph` with conditional edges |
| `agents/multi_agent.py` | 3-role state machine with critic-driven revision loop + annotated `list[BaseMessage]` reducer |
| `agents/plan_and_execute.py` | Planner → executor → replanner with `with_structured_output(include_raw=True)` shape handling |
| `agents/react.py` | Tool-aware loop on prebuilt `create_agent`; cost attribution across iterations |
| `app.py` | All HTTP routes + dependency factories + Phoenix instrumentation + agent dispatch |
| `rag.py` | `query` + `stream` paths, retriever delegation, prompt assembly, usage propagation |
| `vector_store.py` | HNSW kNN, BM25 lexical, bulk upsert (batched at 500), index management |
| `loaders/audio.py` | Whisper API + local + pydub-chunked >24 MB files; multiple failure modes |
| `llm_providers/bedrock.py` | Boto3 invoke_model + invoke_model_with_response_stream; typed `ClientError` translation |
| `tests/evals/conftest.py` | Phoenix tracer + Settings + ingestion verification + subprocess uvicorn fixture |
| `tests/test_app_agent.py` | Full route coverage of `/agent/query` across all 4 architectures + error paths |

---

## Extension Points

Each extension follows the same shape: subclass the ABC, register in a factory/registry. The full spec lives in [`CLAUDE.md`](../CLAUDE.md) "Extension Points"; quick reference:

| Adding a... | Subclass | Register in |
|---|---|---|
| **Loader** | `BaseLoader` (`loaders/base.py`) | `LOADER_REGISTRY` in `loaders/__init__.py` |
| **Chunker** | `BaseChunker` (`chunkers/base.py`) | `ChunkerType` literal in `config.py` |
| **Embedding provider** | `EmbeddingProvider` (`embedding_providers/base.py`) | `MODEL_DIMENSIONS` in `config.py` + dispatch in `embedding_providers/__init__.py` |
| **LLM provider** | `BaseLLMProvider` (`llm_providers/base.py`) | `Literal` value in `Settings.llm_provider` + dispatch in `llm_providers/__init__.py` + `agents/cost.py:PRICING` |
| **Retriever** | `Retriever` (`retrievers/base.py`) | `RetrievalMode` literal in `config.py` + dispatch in `retrievers/__init__.py:build_retriever` |
| **Agent architecture** | (no ABC — duck-typed) | `_run_agent` dispatch in `app.py` + `AgentArchitecture` literal |

---

## Key Concepts

- **One embedding model per deployment** — the OpenSearch index name encodes the model + its dimensions, so switching providers requires re-ingestion. Enforced via `MODEL_DIMENSIONS` and the `derive_opensearch_index` validator.
- **HTTP is the agent ↔ RAG boundary** — agents call `/query` over `httpx.AsyncClient`. This matches the production pattern (LangGraph Cloud, Bedrock Agents, OpenAI Assistants) and lets the orchestrator surface token cost via the response's `usage` field rather than out-of-band side channels.
- **Sync embed + async pipeline** — embedding providers expose synchronous `embed()`. Async callers wrap in `asyncio.to_thread` (see `pipeline.py`, `retrievers/dense.py`, `retrievers/hybrid.py`).
- **`SemanticChunker` is async-only** — calling `chunk()` raises `NotImplementedError`; use `await chunker.achunk(text)`.
- **Single-strategy primitives, composition upstream** — `VectorStore` exposes `search` (dense) and `search_bm25` (lexical) but does NOT fuse. Fusion (RRF) lives in `HybridRetriever`. New retrieval strategies subclass `Retriever`, not `VectorStore`.
- **Judges are calibrated, not benchmarked** — `calibrate_judges.py` hard-fails if any LLM judge falls below 0.90 agreement with humans. Re-prompt or re-label calibration examples rather than lowering the threshold.
- **Index is namespaced by git SHA** — `evals-apollo11-{sha}` so each commit gets a reproducible eval index. Override via `EVAL_INDEX_SHA` env var (used by both `conftest.py` and `diagnose_retrieval.py`).
- **Cost lives in two places, summed** — agent LLM tokens (from `AIMessage.usage_metadata`) AND each `/query` invocation's `usage` field (accumulated via `UsageTracker` in `agents/tools/rag_tool.py`). Missing either side silently undercounts.

---

## Where to start

- **"I want to add a new chunker"** → Extension Points table → `chunkers/recursive.py` as the reference implementation → write tests next to `tests/test_recursive_chunker.py`.
- **"I want to understand how retrieval works end-to-end"** → Tour steps 6–8.
- **"I want to add a new agent architecture"** → Tour step 9 → existing agent files (start with `react.py` — simplest) → `app.py:_run_agent` for dispatch wiring → `tests/test_agents/test_react.py` as test pattern reference.
- **"I want to debug a Tier 2 regression"** → `docs/EVAL.md` (methodology) → `tests/evals/scripts/diagnose_retrieval.py` (A/B/C/D buckets) → the specific failing question's gold chunks vs. retrieved chunks.
- **"I want to enable hybrid retrieval"** → `RETRIEVAL_MODE=hybrid` in env → see `docs/EVAL_EXPERIMENTS.md` for the corpus-scale tradeoff.

For deep-dive on any single component, the file summaries in the knowledge graph (`.understand-anything/knowledge-graph.json`) are the authoritative reference.

---

_Regenerate this guide after material structural changes with `/understand` followed by `/understand-onboard`._
