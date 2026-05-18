# Architecture

## Overview

The RAG Ingestion Pipeline transforms unstructured documents into searchable vector embeddings following a strict linear flow:

```
load → chunk → embed → store
```

The system also serves RAG queries (`/query`, `/query/stream`, `/agent/query`), evaluates retrieval and generation quality via a calibrated LLM-judge framework (Apollo 11 multimodal corpus, 200 Q&A pairs, faithfulness + answer_relevance + task_success judges), and emits OpenTelemetry traces via Phoenix so every request renders as a single nested trace tree.

For project status and active extension points, see [`CLAUDE.md`](../CLAUDE.md). For the day-by-day sprint history, see [`SPRINT.md`](SPRINT.md). For the deferred production-scale architecture (SQS workers, S3 storage, multi-AZ OpenSearch), see [`PHASE-4-DESIGN.md`](PHASE-4-DESIGN.md). Eval methodology lives in [`EVAL.md`](EVAL.md); the four-architecture agent comparison study lives in [`AGENTS.md`](AGENTS.md).

---

## Core Components

### FastAPI Server (`app.py`)
- **Entry point**: `create_app()` factory pattern
- **Endpoints**:
  - `POST /ingest` — Upload document, returns job_id
  - `GET /ingest/{job_id}` — Check ingestion status
  - `POST /query` — RAG query with JSON request/response
  - `GET /query/stream` — Streaming RAG query via SSE
  - `POST /agent/query` — LangGraph agent dispatch (`?architecture=react|plan-and-execute|multi-agent|hierarchical`)
  - `GET /health` — OpenSearch reachability check
- **Dependencies injected**: `LocalQueue`, `VectorStore`, `RAGOrchestrator`, `Settings`
- **Phoenix OTel** wired at construction time (not in lifespan — FastAPI middleware insertion must happen before the stack finalizes) via `register(auto_instrument=True)` + `FastAPIInstrumentor.instrument_app(app)` + `HTTPXClientInstrumentor().instrument()`. A single `/agent/query` request renders as one nested trace tree with the agent → `/query` HTTP hop and all SDK calls underneath the root span. Instrumentation deps live in the `[tracing]` extra.

### Pipeline (`pipeline.py`)
- **Core function**: `async def ingest(...) -> IngestionResult`
- **Flow**:
  1. Compute SHA-256 document_id
  2. Check OpenSearch for duplicate (early return if exists)
  3. Load document (extract text from bytes)
  4. Chunk text (5 strategies available)
  5. Log pre-flight cost estimate via `embedding_costs.py` (before any API spend, so a misconfigured run is caught in the logs not the bill)
  6. Embed chunks (retry with tenacity on rate limits)
  7. Bulk upsert to OpenSearch
- **Idempotency**: Content-addressed via SHA-256 hash

### Chunkers (`chunkers/`)
Five strategies for splitting text:

| Strategy | Description | Use Case | Tradeoff |
|----------|-------------|----------|----------|
| **Fixed** | Character-based splits with overlap | Predictable token counts | May split mid-sentence |
| **Recursive** (default) | Smart boundary detection (paragraphs → sentences → words) | General purpose | Not topic-aware |
| **Sentence** | spaCy NLP sentence boundaries | Legal docs, academic papers | Slower, breaks on garbled text |
| **Semantic** | Topic-based with cosine similarity | Research papers | 2-3x more expensive (double-embeds) |
| **Structured** | Markdown/HTML aware | Documentation, wikis | Slight parsing overhead |

### Embedding Providers (`embedding_providers/`)
Three provider types with automatic dimension detection:

| Provider | Models | Dimensions | Cost | Notes |
|----------|--------|------------|------|-------|
| **OpenAI** | text-embedding-3-small/large | 1536/3072 | Pay-per-token | Transparent batching at 2048-input ceiling (see `_OPENAI_EMBED_BATCH_LIMIT`) |
| **Bedrock** | Titan, Cohere | 1024 | Pay-per-token | No batch API — N sequential HTTP calls per `embed()` |
| **Local** | MiniLM, MPNet, BGE | 384/768/1024 | Free | Runs in-process via sentence-transformers; lazy model download on first call |

**Key**: `embed()` is synchronous on every provider. Async callers (`pipeline.py`, `rag.py`) wrap it in `asyncio.to_thread` so the FastAPI event loop is never blocked.

**Construction**: `EmbeddingProviderFactory.create(settings)` dispatches on `settings.embedding_provider`. Use the factory; do not instantiate concrete providers directly outside tests.

### LLM Providers (`llm_providers/`)
Three cloud provider types for text generation in the RAG query layer:

| Provider | Models | Use Case | Features |
|----------|--------|----------|----------|
| **Anthropic** | Claude Sonnet 4.5 / 4.6, Opus 4.7, Haiku 4.5 | Default for RAG | Sync `generate()`, async `stream()` |
| **OpenAI** | GPT-4, GPT-4 Turbo, GPT-4o, GPT-4o-mini, GPT-3.5 Turbo | Alternative provider | Sync `generate()`, async `stream()` |
| **Bedrock** | Claude 3 Sonnet / Opus / Haiku (via AWS) | Enterprise AWS deployments | Reuses AWS auth from embeddings |

Pricing source of truth: `src/rag_pipeline/agents/cost.py:PRICING`. `compute_cost()` raises `KeyError` on unknown models — intentional, to prevent silent zero-cost rows in the agent comparison study.

**Architecture**: `BaseLLMProvider` ABC with `generate(prompt, max_tokens) -> str` and `stream(prompt, max_tokens) -> AsyncIterator[str]`. All providers raise:
- `ValueError` for empty prompt or non-positive `max_tokens`
- `ConnectionError` for typed network failures (Anthropic `APIConnectionError`, OpenAI `APIConnectionError`, Bedrock `NetworkingError`/`EndpointConnectionError`)
- `RuntimeError` for empty responses or other API errors

**Construction**: `LLMProviderFactory.create(settings)` dispatches on `settings.llm_provider`. Mirrors `EmbeddingProviderFactory`. Used in `app.py`'s lifespan to wire the orchestrator.

> **Tracing wiring is NOT in the lifespan**: Phoenix OTel + FastAPI/HTTPX instrumentation runs at `create_app()` construction time (right after the `FastAPI(...)` call), before any request handling. Lifespan startup is too late for FastAPI middleware insertion. The LLM/embedding factories above still run in lifespan because they don't need to hook the middleware stack.

**Key difference from embeddings**: LLM provider can be swapped per deployment via `LLM_PROVIDER` without re-ingesting the corpus. Embedding provider is fixed per deployment (vector-space constraint).

### RAG Orchestrator (`rag.py`)
Coordinates the end-to-end RAG query flow: retrieve via the configured `Retriever` → synthesize via the LLM provider.

**Core class**: `RAGOrchestrator(retriever, llm_provider)`

**Public API:**
- `async query(query, k, max_tokens) -> RAGResponse` — returns answer + sources synchronously after generation completes.
- `async stream(query, k, max_tokens) -> AsyncIterator[RAGStreamPrelude | str]` — yields exactly one `RAGStreamPrelude(sources, model)` then zero or more `str` content chunks. Powers `/query/stream`; transport (SSE/websocket) is the caller's concern.

**Query flow**:
```python
async def query(self, query, k=10, max_tokens=1024) -> RAGResponse:
    self._validate(query, k)
    sources = await self._retriever.search(query, k=k)  # encapsulates embedding + index search
    if not sources:
        return RAGResponse(answer=NO_RESULTS_MESSAGE, sources=[], ...)
    prompt = self._build_prompt(query, self._format_context(sources))
    # Sync generate_with_usage() runs in a worker thread so it never blocks the event loop.
    answer, usage = await asyncio.to_thread(
        self._llm_provider.generate_with_usage, prompt, max_tokens
    )
    return RAGResponse(query=query, answer=answer, sources=sources, usage=usage, model=...)
```

**Empty-result short-circuit**: If retrieval returns nothing, the orchestrator skips the LLM call entirely — saves cost, avoids hallucination, and yields a fixed `NO_RESULTS_MESSAGE`.

**Source attribution**: All responses (and the streaming prelude) include retrieved chunks with scores and metadata, enabling citation verification and retrieval-quality debugging.

### Agents (`agents/`)
Four LangGraph agent architectures that orchestrate multiple `/query` calls to answer multi-step questions. Each exposes the same `async run(question: str) -> <Name>Result` contract so the comparison harness can swap them transparently.

**Public surface:**
- `ReActAgent` (`react.py`) — LangChain prebuilt `create_agent`; thought → action → observation loop. Lowest p50 latency.
- `PlanAndExecuteAgent` (`plan_and_execute.py`) — raw `StateGraph` (planner → executor → replanner) using `llm.with_structured_output(Plan)`. High tail latency.
- `MultiAgent` (`multi_agent.py`) — Researcher → Critic → Synthesizer subgraph chain with a critic-driven revision loop.
- `HierarchicalAgent` (`hierarchical.py`) — Manager classifies the question and dispatches to a shallow / broad / deep worker. Best ROI per correct answer.

**Service boundary**: agents call `/query` over HTTP via `build_rag_tool` (`agents/tools/rag_tool.py`), never `RAGOrchestrator` directly. HTTP base set by `Settings.agent_rag_url`. This matches LangGraph Cloud / Bedrock Agents / OpenAI Assistants topology, and the `/query` response carries `usage` so cost can be attributed end-to-end.

**Result contract**: every `<Name>Result` exposes `answer`, `iterations`, `rag_calls`, `agent_usage`, `cost_usd`, `latency_seconds`. Cost is summed from the agent's own LLM calls AND each `/query` invocation's `usage` field via `UsageTracker` — bypassing the HTTP boundary would silently undercount.

**State-accumulation invariant** (raw StateGraphs only): list fields contributed to across nodes (e.g. `agent_messages` in Plan-and-Execute) MUST be `Annotated[list[T], operator.add]`. The default reducer is "replace" and silently loses data.

Dispatch lives in `app.py:_run_agent` keyed on the `architecture` query parameter of `/agent/query`. Leaderboard, methodology, and the architecture-decision framework live in [`AGENTS.md`](AGENTS.md).

### Retrievers (`retrievers/`)
Encapsulates *how* relevant chunks are found for a query. The orchestrator depends on the `Retriever` abstraction, so swapping strategies (dense, hybrid, future rerank) does not touch orchestration or generation code.

**Public surface:**
- `Retriever` ABC — `async search(query: str, k: int) -> list[SearchResult]`
- `DenseRetriever(embedding_provider, vector_store)` — embeds the query, calls `vector_store.search` (HNSW kNN).
- `HybridRetriever(embedding_provider, vector_store)` — fans out to `vector_store.search` (dense, top-`2k`) AND `vector_store.search_bm25` (BM25, top-`2k`) in parallel via `asyncio.gather`, fuses with equal-weight Reciprocal Rank Fusion (`k_const=60`). Returns top-`k`.
- `build_retriever(mode, embedding_provider, vector_store)` — factory dispatched on `Settings.retrieval_mode` (`"dense"` | `"hybrid"`).

Hybrid is opt-in (default is dense). See `docs/EVAL_EXPERIMENTS.md` for the empirical tradeoff against corpus scale.

### Vector Store (`vector_store.py`)
- **OpenSearch client**: Async aiohttp-based
- **Index management**: Auto-creates index with HNSW settings
- **Index naming**: `embeddings-{model}-{dimensions}` (derived from embedding model)
- **Operations**:
  - `document_exists()` — Check if SHA-256 exists (ingestion)
  - `bulk_upsert()` — Insert chunk vectors with metadata (ingestion). Batches at `_BULK_UPSERT_BATCH=500` to stay under OpenSearch's coordinating-bytes ceiling.
  - `search(query_embedding, k, filter=None)` — k-NN similarity search (dense). Optional metadata filter.
  - `search_bm25(query_text, k, filter=None)` — BM25 keyword search on the analyzed `text` field. Mirror of `search`'s filter argument so `HybridRetriever`'s two legs stay consistent.
- **Data types**:
  - `ChunkVector` — Document chunk with embedding (for ingestion)
  - `SearchResult` — Query result with score + metadata
- **Note**: Fusion logic for hybrid retrieval lives in `retrievers/hybrid.py`, NOT in `VectorStore`. The store exposes single-strategy primitives only.

### Config (`config.py`)
- **Pydantic Settings**: Type-safe env var management
- **Single source of truth**: No other module reads env vars directly
- **Model dimensions registry**: `MODEL_DIMENSIONS` dict
- **Derived settings**: `opensearch_index` auto-derived if not set
- **Query-layer settings**:
  - `llm_provider`: anthropic | openai | bedrock (default: anthropic)
  - `llm_model`: Model identifier (default: claude-sonnet-4-5)
  - `retrieval_mode`: `RetrievalMode` literal (`"dense"` | `"hybrid"`, default: `"dense"`)
  - `agent_rag_url`: HTTP base for the agents' `/query` tool (default: `http://localhost:8000`)
  - `anthropic_api_key`, `openai_api_key`: Provider credentials

---

## Design Decisions

### Embedding Model Strategy
**One model per deployment.** All documents and all queries use the same model.

The embedding model is set at the deployment level via `EMBEDDING_PROVIDER` env var. Every document ingested into a deployment is embedded with that model, and every query is vectorized with the same model before searching. This is a hard requirement — vector spaces are model-specific and incompatible across providers.

```
Dev deployment:   EMBEDDING_PROVIDER=local   → all docs use MiniLM (384d), free, no API calls
Prod deployment:  EMBEDDING_PROVIDER=openai  → all docs use text-embedding-3-small (1536d)
```

**Switching models requires re-ingesting the entire corpus.** Use index aliases so the cutover is atomic: build the new index in the background, validate retrieval quality, then flip the alias.

The multi-provider abstraction exists for:
- **Dev/prod parity without cost** — use a local model in dev, cloud provider in prod, same interface
- **A/B evaluation** — run the same corpus through two providers into separate indices, compare retrieval quality
- **Future migration** — swap providers without rewriting pipeline code

It does **not** mean documents can be mixed across providers in a single searchable corpus.

### Key Decisions

| Decision | Choice | Alternative Rejected | Reason |
|---|---|---|---|
| Embedding model scope | One model per deployment | Per-request provider selection | Mixed providers fragment the corpus — queries can only search documents indexed with the same model |
| Async ingestion | Queue + job polling | Synchronous HTTP | Large files cannot block HTTP; enables retry without client reconnect |
| Vector store client | Raw `opensearch-py` | LangChain `OpenSearchVectorSearch` | Full control over HNSW settings, bulk indexing, and error handling |
| Idempotency | SHA-256 content hash | UUID per upload | Re-uploading the same document must not duplicate vectors |
| Index naming | Encodes model + dimensions | Fixed `embeddings` index | Mixing models in one index gives a wrong vector space; the name surfaces this constraint |
| Service boundary for agents | HTTP via `agent_rag_url` | Direct `RAGOrchestrator` import | Matches LangGraph Cloud / Bedrock Agents / OpenAI Assistants; `/query` response also carries `usage` for cost attribution |
| Observability | OpenTelemetry via Phoenix | Single-vendor LLM-only tracing | OTel is the production standard for infra traces; Phoenix renders nested agent→RAG trees on top |

---

## System Diagrams

### Architecture

```mermaid
graph TB
    subgraph Client
        CL[HTTP Client]
    end

    subgraph "Local/Docker Development"
        subgraph FastAPI_Server["FastAPI Server (uvicorn)"]
            API[app.py - create_app factory]
            QUEUE[LocalQueue - in-memory tasks]
            API --> QUEUE
        end

        subgraph Pipeline["Pipeline (pipeline.py)"]
            LD[load_document<br/>PDF/text/CSV]
            CT[chunker.achunk<br/>5 strategies]
            EC[provider.embed<br/>3 providers]
            SV[store.bulk_upsert<br/>OpenSearch]
            LD --> CT --> EC --> SV
        end

        QUEUE --> Pipeline

        subgraph VectorStore["OpenSearch (Docker)"]
            IDX["embeddings-{dims}<br/>HNSW k-NN index"]
        end

        Pipeline --> IDX
    end

    subgraph "Embedding Providers"
        OAI[OpenAI API<br/>text-embedding-3-small/large<br/>1536/3072 dims]
        BED[Bedrock API<br/>Titan/Cohere<br/>1024 dims]
        LOC[Local Models<br/>sentence-transformers<br/>384/768/1024 dims]
    end

    CL -->|POST /ingest| API
    CL -->|GET /status/:job_id| API
    CL -->|GET /health| API

    API -->|202 + job_id| CL

    EC -.->|async, tenacity retry| OAI
    EC -.->|async, tenacity retry| BED
    EC -.->|sync, no API calls| LOC

    style FastAPI_Server fill:#e1f5ff
    style Pipeline fill:#fff4e1
    style VectorStore fill:#e8f5e9
```

### Request Flow

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI as FastAPI (app.py)
    participant Queue as LocalQueue (queue.py)
    participant Pipeline as pipeline.ingest()
    participant Store as VectorStore
    participant Chunker as Chunker (achunk)
    participant Provider as EmbeddingProvider (embed)
    participant OS as OpenSearch

    Client->>FastAPI: POST /ingest (multipart file)
    FastAPI->>FastAPI: file.read() returns bytes
    FastAPI->>Queue: enqueue(content, filename)
    Queue->>Queue: uuid4() returns job_id, status = QUEUED
    Queue-->>FastAPI: job_id
    FastAPI-->>Client: 202 Accepted with job_id

    Note over Queue,Pipeline: background asyncio task

    Queue->>Pipeline: ingest(content, filename, store, provider, chunker)
    Queue->>Queue: status = PROCESSING

    Pipeline->>Pipeline: SHA-256(bytes) returns document_id
    Pipeline->>Store: document_exists(document_id)
    Store->>OS: term query on document_id
    OS-->>Store: hits.total
    alt Already indexed
        Store-->>Pipeline: True
        Pipeline-->>Queue: IngestionResult already_existed=True
    else New document
        Store-->>Pipeline: False
        Pipeline->>Pipeline: load_document(content, filename)
        Note right of Pipeline: PDF uses pypdf, else UTF-8 decode
        Pipeline->>Chunker: achunk(text)
        Chunker-->>Pipeline: list of chunk strings
        Pipeline->>Pipeline: log_cost_estimate(chunks, provider)
        Pipeline->>Provider: asyncio.to_thread(embed, chunks)
        Provider-->>Pipeline: list of float vectors
        Pipeline->>Pipeline: build ChunkVectors with doc_id and index
        Pipeline->>Store: bulk_upsert(chunk_vectors)
        Store->>OS: bulk index action+doc pairs
        OS-->>Store: response, check for errors
        Store-->>Pipeline: count
        Pipeline-->>Queue: IngestionResult(doc_id, chunk_count, provider)
    end

    Queue->>Queue: status = COMPLETE / FAILED

    Client->>FastAPI: GET /ingest/{job_id}
    FastAPI->>Queue: get_status(job_id)
    Queue-->>FastAPI: JobResult
    FastAPI-->>Client: { status, document_id, chunk_count, provider }
```

### Performance Characteristics

Ingestion latency is dominated by the embedding step — typically 70–90% of end-to-end time. SHA-256 hashing, the OpenSearch dedup check, chunking, and bulk upsert are all sub-second; the embedding step's cost scales with chunk count × per-call latency of the configured provider. OpenAI batches at 2048 inputs; Bedrock has no batch API (N sequential HTTP calls); local providers are CPU-bound and bypass network entirely.

The test suite (462 unit + integration tests; eval tests skipped by default) gates every change. The eval suite — Tier 1 deterministic retrieval metrics + Tier 2 calibrated LLM-judge metrics — runs nightly in CI on the Apollo 11 multimodal corpus (audio is skipped in CI to keep nightly Whisper spend off the bill; local dev still ingests it).

---

## Deferred Capabilities

The current deployment runs as a single FastAPI process with an in-memory `LocalQueue`. The following production-scale capabilities are designed but not yet built:

- **SQS-backed durable queue + Fargate workers** — survives restarts, scales horizontally
- **S3 document store** — files no longer held in request memory
- **DynamoDB job state** — replaces the in-process dict
- **Multi-AZ OpenSearch** + DLQ + per-provider circuit breakers — fault tolerance under load
- **API auth + rate limiting** — currently open

Full architecture diagrams, request flow, and trigger criteria live in [`PHASE-4-DESIGN.md`](PHASE-4-DESIGN.md). The migration kicks off when ingestion volume scales beyond ~100s of docs/day.

---

## Reference Diagrams

### Class Hierarchy

```mermaid
classDiagram
    class BaseChunker {
        <<abstract>>
        +chunk(text: str) list[str]*
        +achunk(text: str) list[str]
    }
    class FixedSizeChunker {
        +chunk_size: int = 500
        +overlap: int = 50
        +chunk(text) list[str]
    }
    class RecursiveChunker {
        +separators: list[str]
        +chunk_size: int = 1000
        +chunk(text) list[str]
    }
    class SentenceChunker {
        +max_chunk_size: int = 1000
        +overlap: int = 1
        -nlp: spacy.Language (lazy)
        +chunk(text) list[str]
    }
    class StructuredChunker {
        +max_chunk_size: int = 1000
        +chunk(text) list[str]
        -_chunk_markdown(text) list[str]
        -_chunk_html(text) list[str]
    }
    class SemanticChunker {
        +threshold: float = 0.8
        +max_chunk_size: int = 1000
        +chunk(text) NotImplementedError
        +achunk(text) list[str]
    }

    BaseChunker <|-- FixedSizeChunker
    BaseChunker <|-- RecursiveChunker
    BaseChunker <|-- SentenceChunker
    BaseChunker <|-- StructuredChunker
    BaseChunker <|-- SemanticChunker
    StructuredChunker --> RecursiveChunker : fallback

    class EmbeddingProvider {
        <<abstract>>
        +provider_name: str*
        +dimensions: int*
        +embed(texts: list[str]) list[list[float]]*
    }
    class LocalProvider {
        +model_name: str
        +provider_name = "local"
        +dimensions: int
        +embed(texts) list[list[float]]
    }
    class OpenAIProvider {
        +model: str
        +provider_name = "openai"
        +dimensions: int
        +embed(texts) list[list[float]]
    }
    class BedrockProvider {
        +model_id: str
        +provider_name = "bedrock"
        +dimensions: int
        +embed(texts) list[list[float]]
        note: N sequential HTTP calls (no batch)
    }

    EmbeddingProvider <|-- LocalProvider
    EmbeddingProvider <|-- OpenAIProvider
    EmbeddingProvider <|-- BedrockProvider

    class VectorStore {
        -client: AsyncOpenSearch
        -index_name: str
        -dims: int
        +ensure_index()
        +document_exists(doc_id) bool
        +bulk_upsert(chunks) int
        +search(embedding, k, filter) list[SearchResult]
        +search_bm25(query_text, k, filter) list[SearchResult]
        +health() bool
    }

    class ChunkVector {
        +chunk_id: str
        +document_id: str
        +text: str
        +vector: list[float]
        +metadata: dict
    }

    VectorStore --> ChunkVector : stores

    class Retriever {
        <<abstract>>
        +search(query: str, k: int) list[SearchResult]*
    }
    class DenseRetriever {
        -embedding_provider: EmbeddingProvider
        -vector_store: VectorStore
        +search(query, k) list[SearchResult]
    }
    class HybridRetriever {
        -embedding_provider: EmbeddingProvider
        -vector_store: VectorStore
        +search(query, k) list[SearchResult]
        note: dense + BM25 in parallel, fused via RRF
    }

    Retriever <|-- DenseRetriever
    Retriever <|-- HybridRetriever
    DenseRetriever --> EmbeddingProvider : embeds query
    DenseRetriever --> VectorStore : search
    HybridRetriever --> EmbeddingProvider : embeds query
    HybridRetriever --> VectorStore : search + search_bm25

    class LocalQueue {
        -_jobs: dict[str, JobResult]
        +enqueue(content, filename) str
        +get_status(job_id) JobResult|None
        -_process(job_id, ...) coro
    }
    class JobResult {
        +status: JobStatus
        +document_id: str?
        +chunk_count: int?
        +provider: str?
        +error: str?
    }
    class JobStatus {
        <<enumeration>>
        queued
        processing
        complete
        failed
    }

    LocalQueue --> JobResult : manages
    JobResult --> JobStatus : has
```

### Module Dependencies

```mermaid
graph LR
    app["app.py\nFastAPI entry"] --> queue["queue.py"]
    app --> config["config.py\nSettings"]
    app --> vector_store["vector_store.py"]
    app --> rag["rag.py\nRAGOrchestrator"]
    app --> retrievers["retrievers/\nDense + Hybrid"]
    app --> agents["agents/\n4 LangGraph architectures"]

    queue --> pipeline["pipeline.py"]

    pipeline --> vector_store
    pipeline --> embedding_costs["embedding_costs.py"]
    pipeline --> chunkers_base["chunkers/base.py"]
    pipeline --> providers_base["embedding_providers/base.py"]

    rag --> retrievers
    retrievers --> vector_store
    retrievers --> providers_base

    chunkers_fixed["chunkers/fixed.py"] --> chunkers_base
    chunkers_recursive["chunkers/recursive.py"] --> chunkers_base
    chunkers_sentence["chunkers/sentence.py"] --> chunkers_base
    chunkers_structured["chunkers/structured.py"] --> chunkers_base
    chunkers_structured --> chunkers_recursive
    chunkers_semantic["chunkers/semantic.py"] --> chunkers_base
    chunkers_semantic --> chunkers_recursive
    chunkers_semantic --> embedding_costs

    providers_local["embedding_providers/local_provider.py"] --> providers_base
    providers_openai["embedding_providers/openai_provider.py"] --> providers_base
    providers_bedrock["embedding_providers/bedrock_provider.py"] --> providers_base

    config -.->|MODEL_DIMENSIONS| vector_store
    config -.->|retrieval_mode| retrievers
    config -.->|settings singleton| app

    style chunkers_recursive fill:#d4edda,stroke:#28a745
    style config fill:#fff3cd,stroke:#ffc107
    style pipeline fill:#cce5ff,stroke:#004085
    style retrievers fill:#e8f0ff,stroke:#0066cc
```

> **Legend:** Green = default strategy, Yellow = single source of truth for config, Blue = core orchestrator

### OpenSearch Index Schema

```mermaid
erDiagram
    OPENSEARCH_INDEX {
        keyword chunk_id PK "format: {sha256}-{i}"
        keyword document_id FK "SHA-256 of raw file bytes"
        text text "chunk plain text"
        knn_vector vector "float32[dims] — HNSW cosinesimil"
        keyword filename "original upload filename"
        integer chunk_index "position within document"
    }
```

**Index settings:**
- Engine: `nmslib`, space type: `cosinesimil`
- `ef_construction: 128`, `m: 16`
- 1 shard, 2 replicas
- Index name auto-derived: `embeddings-{dims}` (e.g. `embeddings-384`, `embeddings-1536`)

### Chunker Strategy Decision Tree

```mermaid
flowchart TD
    START([Document text]) --> Q1{Content type?}

    Q1 -->|Plain prose / unknown| RC[RecursiveChunker\n✓ default\nLangChain RCTS cascades separators]
    Q1 -->|Markdown or HTML| STR[StructuredChunker\nauto-detects via regex\nsplits on headers/block elements]
    Q1 -->|Fixed byte budget needed| FX[FixedSizeChunker\npure character slicing\nno NLP awareness]
    Q1 -->|Sentence integrity critical| SC[SentenceChunker\nspaCy en_core_web_sm\nno mid-sentence cuts]
    Q1 -->|Semantic coherence critical\nhigher cost OK| SEM[SemanticChunker\ncosine-sim between adjacent sentences\nembeds text TWICE per document\nasync only]

    STR -->|plain text fallback| RC
    SEM -->|oversized chunk| RC

    style RC fill:#d4edda,stroke:#28a745
    style SEM fill:#fff3cd,stroke:#ffc107
```

---

## Technology Stack

- **Python**: 3.12+
- **Web framework**: FastAPI + uvicorn
- **Async runtime**: asyncio
- **Vector store**: OpenSearch 2.11+ (HNSW k-NN, BM25)
- **Config**: pydantic-settings
- **Embedding**: sentence-transformers, openai, boto3
- **Chunking**: spaCy (sentence), custom implementations
- **Agents**: LangGraph (ReAct, Plan-and-Execute, Multi-Agent, Hierarchical)
- **Testing**: pytest, pytest-asyncio — 462 unit + integration tests; eval suite gated by markers
- **Observability**: structlog + OpenTelemetry via Phoenix (registered at construction time, exports to local Phoenix sidecar by default)
