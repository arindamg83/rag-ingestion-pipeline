# Onboarding Guide

Generated from the [Understand-Anything](https://github.com/Lum1104/Understand-Anything) knowledge graph at `.understand-anything/knowledge-graph.json`. Re-generate with `/understand-anything:understand-onboard` after material changes.

> **Note (2026-05-11):** Test counts and the eval framework section below
> have been hand-updated, but the underlying graph snapshot (188 nodes /
> 369 edges, commit `375e20a`) predates the eval framework + Apollo 11
> corpus + chunked Whisper transcription work. The architecture layers and
> concepts described here are still accurate; node/edge counts and the
> file inventory are stale until someone runs
> `/understand-anything:understand --full`. See `docs/EVAL.md` and
> `docs/EVAL_BASELINE.md` for what's new since the graph snapshot.

---

## Project Overview

**rag-ingestion-pipeline** — A production-grade RAG (Retrieval Augmented Generation) system. Ingests documents (PDF, text, JSON, Markdown, HTML, images, audio), chunks them, generates embeddings, stores them in OpenSearch, and serves LLM-powered synthesis from retrieved context.

| | |
|---|---|
| Languages | Python, Markdown, TOML, YAML, Shell, JSON |
| Frameworks | FastAPI, Pydantic, OpenSearch, aiohttp, Uvicorn, pytest, Docker Compose, GitHub Actions |
| Graph snapshot | 188 nodes, 369 edges, commit `375e20a` |

---

## Architecture Layers

The codebase is organized into 10 layers. The first six are the production code path; the rest are supporting.

### 1. API Layer
FastAPI app exposing ingestion and RAG query endpoints (`/ingest`, `/query`, `/query/stream`, `/health`) with dependency-injected pipeline, RAG service, and queue.
- **`app.py`** [complex] — application factory, all endpoints, lifespan-scoped provider construction

### 2. Orchestration Layer
Coordinates `load → chunk → embed → store` (ingestion) and `embed_query → k-NN search → LLM synthesize` (query).
- **`pipeline.py`** [moderate] — ingestion orchestration with SHA-256 dedup and tenacity retry
- **`rag.py`** [complex] — query orchestration: embed query, retrieve, format context, LLM synthesize, stream
- **`queue_.py`** [moderate] — in-process async job queue (`asyncio.create_task` per job)

### 3. Document Loaders
Pluggable `BaseLoader` implementations dispatched via `LOADER_REGISTRY` (file extension → loader class).
- **`loaders/base.py`** — `BaseLoader` ABC
- **`loaders/__init__.py`** — registry + `get_loader_for_file(filename, settings)`
- 7 concrete loaders: `pdf.py`, `text.py`, `json_loader.py`, `markdown.py`, `web.py` (HTML), `image.py` (Tesseract OCR), `audio.py` (Whisper)

### 4. Chunking Strategies
`BaseChunker` subclasses with sync `chunk()` and async `achunk()`. **`SemanticChunker` is async-only** — its sync `chunk()` raises `NotImplementedError`.
- `fixed.py`, `recursive.py` (default), `sentence.py`, `structured.py`, `semantic.py`

### 5. Embedding & LLM Providers
Two parallel provider trees with factory dispatch.
- **Embedding** — `EmbeddingProviderFactory.create(settings)` → Local / OpenAI / Bedrock. **One per deployment** (vector-space-incompatible).
- **LLM** — `LLMProviderFactory.create(settings)` → Anthropic / OpenAI / Bedrock. Swappable per deployment without re-ingestion.
- All providers raise typed exceptions (e.g., `anthropic.APIConnectionError`) — never string-match on messages.

### 6. Persistence
- **`vector_store.py`** [complex] — async OpenSearch wrapper. Index name encodes embedding model + dimensions (`embeddings-{model}-{dims}`); switching models requires full re-ingestion.

### 7. Configuration & Utilities
- **`config.py`** — pydantic-settings, single source of truth. `MODEL_DIMENSIONS` registry.
- `cost_estimation.py` — token cost logging per provider/model
- `scripts/embedding_comparison.py`, `scripts/smoke_test_day1.py`, `scripts/test_phase2.sh` — demo / sanity scripts
- Project manifests: `pyproject.toml`, `.env.example`, `requirements.in/.txt`

### 8. Test Suite
As of 2026-05-11: ~30 pytest files: 371 unit tests + 5 integration tests + 6 eval-marker tests (Tier 1/Tier 2/smoke). Integration tests use real OpenSearch + real local embeddings (LLM mocked). Markers `@pytest.mark.integration`, `eval_smoke`, `eval_tier1`, `eval_tier2` are all **skipped by default** via `addopts` in `pyproject.toml`.

### 9. Documentation
- `README.md` (you started here)
- `CLAUDE.md` — project status, fragile areas, extension points (also primes Claude Code)
- `docs/TESTING.md` — test running guide
- `docs/architecture.md` — full design reference
- `docs/SPRINT.md` — day-by-day execution log
- `docs/PHASE-4-DESIGN.md` — future-state production architecture (theory only)

### 10. Infrastructure & CI
- `docker-compose.yml` — local OpenSearch on `:9200`
- `.github/workflows/tests.yml` — pytest + ruff on push/PR
- `.github/workflows/claude-pr-review.yml` — automated PR review
- `.claude/settings.json` — project Claude Code config

---

## Key Concepts

### The sacred flow
Both pipelines are strictly linear:
- **Ingestion**: `load → chunk → embed → store`
- **Query**: `embed_query → k-NN search → format_context → LLM generate`

### Async/sync boundary
Provider `embed()` and LLM `generate()` are **synchronous** (the SDKs are blocking). Async callers wrap them in `asyncio.to_thread` to keep the FastAPI event loop free. This pattern is in `pipeline.py` and `rag.py`. **If you add a new async caller of a sync provider, follow the same pattern** or you will block all concurrent requests.

### Idempotency via SHA-256
Document ID = SHA-256 of raw file bytes. Re-uploading the same file is a no-op. **If you change how text is extracted from bytes, identical-content files will not re-ingest** — they're already in the index.

### Factory pattern, not direct construction
Never `AnthropicProvider(...)` directly outside tests. Use `LLMProviderFactory.create(settings)` and `EmbeddingProviderFactory.create(settings)`. The factories are the only place the `LLM_PROVIDER`/`EMBEDDING_PROVIDER` env var is honored.

### One embedding model per deployment
Vector spaces are model-specific. The index name encodes the model + dimensions. Switching providers requires a full re-ingestion behind an alias flip. Switching LLMs is free (no re-ingestion).

---

## Guided Tour

The interactive dashboard at `/understand-anything:understand-dashboard` walks through these steps. Recommended reading order for a new contributor:

1. **Project Overview** — `README.md` + `CLAUDE.md`: what this is and how Claude Code interacts with it
2. **Architecture Deep Dive** — `docs/architecture.md`: component-by-component design + Phase 0 / Phase 4 evolution
3. **FastAPI Entry Point** — `app.py`: HTTP surface + `create_app()` factory + dependency injection
4. **Configuration** — `config.py`: every tunable, derived index naming, `MODEL_DIMENSIONS`
5. **Ingestion Pipeline** — `pipeline.py` + `queue_.py`: linear flow + background jobs
6. **Loaders** — `BaseLoader` + a representative concrete loader (try `loaders/pdf.py` for simple, `loaders/audio.py` for complex)
7. **Chunkers** — `BaseChunker` + the 5 strategies (`recursive.py` is the default; `semantic.py` shows async-only)
8. **Embedding Providers + Factory** — `embedding_providers/__init__.py` (factory) + `base.py` (ABC) + a concrete impl
9. **Vector Store** — `vector_store.py`: OpenSearch HNSW, dedup, k-NN, index naming convention
10. **RAG Orchestrator + LLM Providers** — `rag.py` + `llm_providers/__init__.py`: query path, streaming
11. **Tests** — start with `tests/test_pipeline.py` and `tests/test_integration.py` to learn the mocking patterns
12. **Infrastructure** — `docker-compose.yml` + `.github/workflows/`: how it runs locally and in CI

---

## Complexity Hotspots

Approach these files carefully — they have the most logic and are most likely to surprise you. Distribution across the **76 file-level nodes**: 22 simple, 34 moderate, 20 complex.

### Code (where bugs hide)
| File | Why it's hard |
|---|---|
| `app.py` | Lifespan-scoped wiring of every provider; touches all layers |
| `rag.py` | Streaming + sync/async crossover + prompt construction + source attribution |
| `vector_store.py` | OpenSearch HNSW config, bulk indexing semantics, dedup keys |
| `loaders/audio.py` | Two backends (Whisper API + local model); cold-start downloads |
| `chunkers/semantic.py` | Async-only; double-embeds text; cost estimation |
| `chunkers/sentence.py` | spaCy boundary detection; breaks on garbled text |
| `chunkers/structured.py` | Auto-detects Markdown vs HTML vs plain text, dispatches |
| `llm_providers/bedrock.py` | AWS streaming via `invoke_model_with_response_stream`; SigV4 auth |

### Tests (high signal for understanding contracts)
| File | What it teaches |
|---|---|
| `tests/test_app_query.py` | Source attribution, validation, streaming |
| `tests/test_integration.py` | Real-component patterns (only file with live OpenSearch) |
| `tests/test_llm_providers.py` | Parametrized contract tests across all 3 LLM providers |
| `tests/test_rag.py` | Public-API contract testing (no private method access) |
| `tests/test_pipeline.py` | Mock injection + retry semantics |
| `tests/test_vector_store.py` | k-NN ranking + metadata filtering |

### Docs that are dense (read slowly)
| File | Why |
|---|---|
| `docs/architecture.md` | Mermaid diagrams, design decisions, Phase 4 future-state |
| `docs/PHASE-4-DESIGN.md` | Theoretical only — do not implement until scale demands |

---

## File Map (Quick Lookup)

```
app.py                         # All HTTP endpoints
pipeline.py                    # Ingestion orchestration
rag.py                         # Query orchestration + streaming
queue_.py                      # In-memory job queue
config.py                      # Settings (single source of truth for env)
vector_store.py                # OpenSearch async client
cost_estimation.py             # Token cost logging
loaders/                       # 7 concrete + BaseLoader
chunkers/                      # 5 concrete + BaseChunker
embedding_providers/           # 3 concrete + BaseProvider + Factory
llm_providers/                 # 3 concrete + BaseLLMProvider + Factory
tests/                         # Mirror module layout; 1 integration file
docs/                          # architecture / SPRINT / PHASE-4-DESIGN
docker-compose.yml             # Local OpenSearch
.github/workflows/             # CI: tests + Claude PR review
```

---

## What to Do Next

1. **Skim `CLAUDE.md`** — it lists fragile areas and extension points the graph alone doesn't reveal.
2. **Run the test suite** — `pytest tests/ -v` (371 tests, ~30s). It passes cleanly on `develop`.
3. **Launch the dashboard** — `/understand-anything:understand-dashboard` — to explore relationships visually.
4. **Pick one extension point** — adding a loader / chunker / provider is well-documented in CLAUDE.md and is the fastest way to internalize the architecture.
