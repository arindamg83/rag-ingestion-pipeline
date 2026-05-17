# Architecture

## Overview

The RAG Ingestion Pipeline transforms unstructured documents into searchable vector embeddings following a strict linear flow:

```
load → chunk → embed → store
```

This document describes the system as currently implemented. For project status
and the next phases of work, see [`CLAUDE.md`](../CLAUDE.md). For the
day-by-day sprint schedule, see [`SPRINT.md`](SPRINT.md).

### Evolution Path

```
Phase 0 (✓ Done)           Phase 1 (✓ Done)    Phase 2 (✓ Done)       Phase 2.1 (✓ Done)      Phase 3 (✓ Done)
────────────────           ────────────        ────────────           ──────────────         ─────────────
FastAPI + LocalQueue   →   + Multi-format   →  + LLM query        →  + Hardening        →  + Docker      →
OpenSearch                 loaders              /query endpoints       Factories              Compose stack
PDF/text only              DOCX/audio/OCR       3 LLM providers        Typed exceptions       Phoenix sidecar
Development-grade          Content expansion    Complete RAG           Async unblocking       Production OTel

                           Eval Framework (✓)   Agents Study (✓)     Cloud Deploy (Deferred)   Phase 4 (Deferred)
                           ──────────────       ─────────────         ─────────────             ─────────────
                        →  + Apollo 11      →  + 4 architectures →  + App Runner/Fly       →  + SQS/Workers
                           + Judge calib        + n=30 study          + OpenSearch Svls         DynamoDB
                           + Tier 1/2 metrics   + Phoenix nested      + AWS SigV4               S3 storage
                           Error analysis       traces production     Production infra          Async workers
```

**Note on Eval Framework (completed May 11, 2026):** Unplanned interrupt that became the strongest portfolio artifact. Apollo 11 multimodal corpus (~99 MB: PDF, audio, images, HTML), 200 Q&A pairs (30 gold + 170 synthetic), calibrated LLM judges (faithfulness=1.000, answer_relevance=0.920 vs humans), Tier 1/2 metrics with baseline numbers, Phoenix tracing. 371 tests at this phase (was 335 in Phase 2.1; reached 446 with the agent harness). See `docs/EVAL.md` for methodology and `docs/EVAL_BASELINE.md` for baseline numbers.

**Note on Phoenix tracing (production-wired May 14, 2026):** Phoenix OTel is also wired into the production FastAPI app (not just the eval suite) via `register(auto_instrument=True)` + `FastAPIInstrumentor.instrument_app(app)` + `HTTPXClientInstrumentor().instrument()` — all at construction time (not lifespan; middleware insertion needs to happen before the stack is finalized). Result: a single `/agent/query` request renders as one nested trace tree in Phoenix, with the agent → `/query` HTTP hop and all SDK calls underneath the root span. The instrumentation deps live in the `[tracing]` extra (separate from `[evals]`).

---

## Core Components

### FastAPI Server (`app.py`)
- **Entry point**: `create_app()` factory pattern
- **Endpoints**: 
  - `POST /ingest` - Upload document, returns job_id
  - `GET /ingest/{job_id}` - Check ingestion status
  - `POST /query` - RAG query with JSON request/response (Phase 2 ✓)
  - `GET /query/stream` - Streaming RAG query with SSE (Phase 2 ✓)
  - `GET /health` - Health check
- **Dependencies injected**: `LocalQueue`, `VectorStore`, `RAGOrchestrator`, `Settings`

### Pipeline (`pipeline.py`)
- **Core function**: `async def ingest(...) -> IngestionResult`
- **Flow**:
  1. Compute SHA-256 document_id
  2. Check OpenSearch for duplicate (early return if exists)
  3. Load document (extract text from bytes)
  4. Chunk text (5 strategies available)
  5. Embed chunks (retry with tenacity on rate limits)
  6. Bulk upsert to OpenSearch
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

| Provider | Models | Dimensions | Cost | Quality |
|----------|--------|------------|------|---------|
| **OpenAI** | text-embedding-3-small/large | 1536/3072 | $0.02/$0.13 per 1M tokens | Industry leading |
| **Bedrock** | Titan, Cohere | 1024 | $0.10 per 1M tokens | Enterprise-grade, no batching |
| **Local** | MiniLM, MPNet, BGE | 384/768/1024 | $0 | 85-95% of OpenAI quality |

**Key**: `embed()` is synchronous on every provider. Async callers (`pipeline.py`, `rag.py`) wrap it in `asyncio.to_thread` so the FastAPI event loop is never blocked.

**Construction**: `EmbeddingProviderFactory.create(settings)` dispatches on `settings.embedding_provider`. Use the factory; do not instantiate concrete providers directly outside tests.

### LLM Providers (`llm_providers/`)
Three cloud provider types for text generation in the RAG query layer:

| Provider | Models | Use Case | Features |
|----------|--------|----------|----------|
| **Anthropic** | Claude Sonnet 4.5, Opus 4.7 | Default for RAG | Sync `generate()`, async `stream()` |
| **OpenAI** | GPT-4, GPT-4 Turbo | Alternative provider | Sync `generate()`, async `stream()` |
| **Bedrock** | Claude (via AWS) | Enterprise AWS deployments | Reuses AWS auth from embeddings |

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
- **Phase 2 additions**:
  - `llm_provider`: anthropic | openai | bedrock (default: anthropic)
  - `llm_model`: Model identifier (default: claude-sonnet-4-5)
  - `retrieval_mode`: `RetrievalMode` literal (`"dense"` | `"hybrid"`, default: `"dense"`)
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
| Compute for embeddings | ECS Fargate | Lambda only | Local models exceed 250MB Lambda limit; cold starts hurt latency |
| Async ingestion | SQS + job polling | Synchronous HTTP | Large files cannot block HTTP; enables retry without client reconnect |
| Vector store client | Raw `opensearch-py` | LangChain `OpenSearchVectorSearch` | Full control over HNSW settings, bulk indexing, and error handling |
| Idempotency | SHA-256 content hash | UUID per upload | Re-uploading the same document must not duplicate vectors |
| Index switchover | Alias flip | In-place re-index | Zero-downtime model migration; instant rollback to previous index |
| Observability | OpenTelemetry + LangSmith | LangSmith only | OTel is the production standard for infra traces; LangSmith for LLM-specific evals |

---

## Phase 0–2.1 + Eval Framework (Current Implementation as of May 12, 2026)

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
            IDX[embeddings-{dims}<br/>HNSW k-NN index]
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

### Timing Breakdown

**Typical 100-page PDF ingestion:**

| Step | Time | % of Total | Notes |
|------|------|------------|-------|
| Upload + enqueue | 50ms | <1% | FastAPI accepts file |
| SHA-256 compute | 10ms | <1% | Hash raw bytes |
| OpenSearch check | 20ms | <1% | Query by document_id |
| PDF text extraction | 200ms | 2% | pypdf parsing |
| Chunking (Recursive) | 120ms | 1% | Regex splitting |
| **Embedding (OpenAI)** | **8s** | **80%** | 300 chunks, batched API |
| OpenSearch upsert | 500ms | 5% | Bulk index 300 docs |
| **Total** | **~10s** | 100% | **Embedding dominates** |

### Strengths

✅ **Simple architecture** - Easy to understand and debug  
✅ **Fast iteration** - No queue polling delay  
✅ **Type-safe config** - Pydantic validation  
✅ **Provider agnostic** - Swap embeddings via env var  
✅ **Idempotent** - SHA-256 dedup prevents re-processing  
✅ **Well-tested** - 146 passing tests  
✅ **Cost transparent** - Logs estimate before API calls

### Limitations

| Limitation | Impact | Fixed In |
|------------|--------|----------|
| In-memory queue | Jobs lost on restart | Phase 4 (SQSQueue) |
| Single server | No horizontal scaling | Phase 3 (ECS Fargate) |
| No S3 storage | Documents in request memory | Phase 4 (S3DocumentStore) |
| Sync blocking | Large embeddings block API | Phase 4 (Worker separation) |
| No API auth | Anyone can ingest | Phase 4 (API keys) |
| No rate limiting | DoS vulnerability | Phase 4 (slowapi) |
| Local only | Can't deploy to prod | Phase 3 (AWS infra) |

---

## Phase 4 (Production Target)

### Architecture

```mermaid
graph TB
    subgraph Client
        CL[HTTP Client]
    end

    subgraph AWS["AWS Cloud"]
        subgraph API_Layer["API Layer"]
            APIGW[API Gateway]
            LAMBDA[FastAPI Lambda]
        end

        subgraph Queue
            SQS[SQS Queue]
            DLQ[Dead Letter Queue]
        end

        S3[S3 Document Store]

        subgraph Worker["Worker — ECS Fargate"]
            LD[load_document]
            CT[chunk_text]
            EC[embed_chunks]
            SV[store_vectors]
            LD --> CT --> EC --> SV
        end

        subgraph VectorStore["OpenSearch — Multi-AZ"]
            IDX[embeddings index]
        end

        subgraph Observability
            OT[OpenTelemetry Collector]
            CW[CloudWatch]
        end
    end

    subgraph Providers["Embedding Providers"]
        OAI[OpenAI 1536d]
        BED[Bedrock 1024d]
        LOC[Local 384d]
    end

    LS[LangSmith]

    CL -->|POST /ingest| APIGW
    CL -->|GET /ingest/job_id| APIGW
    APIGW --> LAMBDA
    LAMBDA --> SQS
    LAMBDA --> S3
    LAMBDA -->|202 + job_id| CL

    SQS --> Worker
    SQS -->|after 3 failures| DLQ
    S3 --> LD

    EC -->|circuit breaker + retry| OAI
    EC -->|circuit breaker + retry| BED
    EC -->|circuit breaker + retry| LOC

    SV --> IDX

    LAMBDA --> OT
    Worker --> OT
    OT --> CW
    EC --> LS
```

### Request Flow

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI (Lambda)
    participant SQS as AWS SQS
    participant W as Worker (Fargate)
    participant E as Embedding Provider
    participant OS as OpenSearch

    C->>API: POST /ingest (file)
    API->>API: SHA-256 → check if already indexed
    alt already indexed
        API-->>C: 200 {status: "exists", document_id}
    else new document
        API->>S3: upload file
        API->>SQS: enqueue {document_id, s3_key}
        API-->>C: 202 {job_id}
    end

    C->>API: GET /ingest/{job_id}
    API-->>C: {status: "processing"}

    SQS->>W: dequeue job
    W->>W: load_document()
    W->>W: chunk_text() via configured chunking strategy
    W->>E: embed_chunks() — tenacity retry, fallback provider on failure
    E-->>W: vectors[]
    W->>OS: bulk upsert
    W->>SQS: ack (delete message)

    alt success
        C->>API: GET /ingest/{job_id}
        API-->>C: {status: "complete", chunks: N, provider, trace_url}
    else all retries exhausted
        SQS->>SQS: route to Dead Letter Queue
        C->>API: GET /ingest/{job_id}
        API-->>C: {status: "failed", reason}
    end
```

### Key Differences from Phase 0

| Aspect | Phase 0 | Phase 4 |
|--------|---------|---------|
| **Queue** | LocalQueue (in-memory) | SQS (durable) |
| **Job store** | Python dict | DynamoDB |
| **Document store** | Request memory | S3 |
| **Worker** | Same process as API | Separate Fargate service |
| **Scalability** | Single server | Horizontal (10+ workers) |
| **Fault tolerance** | Lost on restart | DLQ + retries |
| **Response time** | 50ms (enqueue) | 50ms (enqueue) |
| **Processing time** | 2-15s (background) | 2-15s (background) |

**Key insight**: Phase 0 works for development, but Phase 4 is required for production scale and reliability.

---

## Visual Diagrams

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
- **Vector store**: OpenSearch 2.11+ (HNSW k-NN)
- **Config**: pydantic-settings
- **Embedding**: sentence-transformers, openai, boto3
- **Chunking**: spaCy (sentence), custom implementations
- **Testing**: pytest
- **Observability**: structlog, OpenTelemetry (instrumented but not exported)
