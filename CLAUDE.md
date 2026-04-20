# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**IMPORTANT: Keep code and documentation in sync.** Any structural change to the pipeline, extension points, config, or fragile behaviors must be reflected here before the PR is merged.

## Commands

```bash
# Install dependencies (including dev tools)
pip install -e ".[dev]"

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
uvicorn app:app --reload

# Pin/upgrade dependencies (source of truth is pyproject.toml, not requirements.in)
pip-compile requirements.in --output-file requirements.txt
pip-compile --upgrade requirements.in --output-file requirements.txt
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

**Documentation sync rule**: if you add/change a loader, chunker, embedding provider, or config field, update the matching section in this file in the same commit.

## Architecture

The pipeline follows a strict linear flow: **load → chunk → embed → store**.

- **`app.py`** — FastAPI entry point. Uses `create_app()` factory for dependency injection (queue, store, settings). In production, `create_app()` is called with no args and builds from env config. In tests, mock queue/store instances are injected.
- **`pipeline.py`** — Core `ingest()` function. `load_document()` dispatches to the correct loader via `get_loader_for_file()`. Handles idempotency via SHA-256 document_id checked against OpenSearch before doing any work. Embedding runs in a thread pool (`asyncio.to_thread`) with tenacity retry/backoff.
- **`loaders/`** — Registry-based loader pattern. `LOADER_REGISTRY` maps file extensions to loader classes. `get_loader_for_file()` returns the right loader instance, injecting `Settings` for `AudioLoader` and `ImageLoader`. Supports: PDF, TXT, CSV, JSON, Markdown, HTML, images (PNG/JPG/TIFF/BMP/GIF), audio (MP3/WAV/M4A/FLAC/OGG/WMA).
- **`queue_.py`** — `LocalQueue` wraps pipeline.ingest as asyncio background tasks. For production, swap with an `SQSQueue` implementing the same `enqueue`/`get_status` interface.
- **`config.py`** — Single source of truth for all env vars via pydantic-settings. No other module reads env vars directly. `opensearch_index` is derived from model dimensions (`embeddings-{dims}`) when not explicitly set. Add new models to `MODEL_DIMENSIONS` here.
- **`vector_store.py`** — Async OpenSearch client; manages index creation (HNSW k-NN) and bulk upserts.

### Extension points

**Adding a loader**: subclass `BaseLoader` in `loaders/`, implement `load(bytes, str) -> str` and the `supported_extensions` and `loader_name` properties. Register extensions in `LOADER_REGISTRY` in `loaders/__init__.py`. If the loader needs config (like `AudioLoader`/`ImageLoader`), update the injection block in `get_loader_for_file()` and add the config fields to `Settings` in `config.py`.

**Adding a chunker**: subclass `BaseChunker` in `chunkers/`, implement `chunk(text) -> list[str]`. Override `achunk()` only if the strategy requires async I/O (like `SemanticChunker`). Register the new key in `ChunkerType` in `config.py`.

**Adding an embedding provider**: subclass `EmbeddingProvider` in `embedding_providers/`, implement `embed()`, `provider_name`, and `dimensions`. Add the model name(s) and dimension counts to `MODEL_DIMENSIONS` in `config.py`.

### Key design constraints

- **One provider per deployment** — switching providers requires full re-ingestion (vector spaces are model-specific, and the index name encodes dimensions).
- **`SemanticChunker` is async-only** — call via `await chunker.achunk(text)`, never `chunk()`. Calling `chunk()` raises `NotImplementedError`.
- **`embed()` is synchronous** — all providers implement sync `embed()`; async embedding is handled by `asyncio.to_thread` in `pipeline.py`.
- **`AudioLoader`/`ImageLoader` require Settings injection** — `get_loader_for_file()` must receive `settings` or these loaders fall back to defaults (no API key, no tesseract path).
- **Lambda vs Fargate split** — Lambda handles HTTP ingestion (lightweight); Fargate handles embedding (local models exceed Lambda's 250MB package limit).

## Fragile Areas — Handle With Care

### Loaders
- `ImageLoader` shells out to Tesseract — if Tesseract is not installed, OCR silently returns empty text via pytesseract's fallback
- `AudioLoader` in API mode requires `OPENAI_API_KEY` — missing key raises at runtime, not at startup
- `AudioLoader` in local mode downloads the Whisper model on first call — cold start can take minutes
- Unknown file extensions fall back to `TextLoader` — binary files will produce garbage text with no error

### Chunker
- `SentenceChunker` breaks on scanned PDFs — text extraction produces garbled sentences with no whitespace boundaries
- Always check input source type before chunking; add `source_type` validation at the top of the chunking step
- `SemanticChunker` is async-only — NEVER call `.chunk()` directly, always use `await .achunk()`. Calling `chunk()` raises `NotImplementedError`.

### Embedder
- Rate limits are not handled beyond tenacity retry — if the provider 429s repeatedly, the pipeline silently drops documents
- Always verify retry exhaustion behavior when changing embedding providers
- `embed()` is synchronous — never call from async context without `asyncio.to_thread`

### Vector Store / Upsert
- Dedup key is SHA-256 of document content — if upstream changes how content is extracted, existing documents won't be re-ingested even if content changed
- Index name encodes model dimensions (`embeddings-{dims}`) — switching models requires full re-ingestion and index migration
- `bulk_upsert` raises `RuntimeError` on any item-level failure — the successful items are still committed; only the error is surfaced

### Config
- `opensearch_index` is derived from model dimensions when not set — easy to accidentally write to the wrong index when testing with a different model
- `MODEL_DIMENSIONS` in config.py is the single source of truth — new models must be registered here or dimension derivation silently uses wrong values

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

## Testing Notes

- Mock queue and store are injected via `create_app()` factory in tests
- Never use real OpenSearch or SQS in unit tests
- Scanned PDF test fixtures live in `tests/fixtures/` — use these to reproduce chunker edge cases
- For loader tests, use `tests/fixtures/` files; do not make real Whisper API calls or Tesseract calls in unit tests — mock the underlying library
