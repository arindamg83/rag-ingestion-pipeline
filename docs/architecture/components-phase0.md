# Component Architecture - Phase 0 (Current)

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

    subgraph Config["config.py - Settings"]
        ENV[Environment Variables<br/>EMBEDDING_PROVIDER<br/>EMBEDDING_MODEL<br/>CHUNKER<br/>OPENSEARCH_HOST]
    end

    CL -->|POST /ingest| API
    CL -->|GET /status/:job_id| API
    CL -->|GET /health| API

    API -->|202 + job_id| CL
    API -->|job status| CL

    EC -.->|async, tenacity retry| OAI
    EC -.->|async, tenacity retry| BED
    EC -.->|sync, no API calls| LOC

    ENV -.->|configure at startup| API
    ENV -.->|configure at startup| Pipeline

    style FastAPI_Server fill:#e1f5ff
    style Pipeline fill:#fff4e1
    style VectorStore fill:#e8f5e9
    style Config fill:#f3e5f5
```

## Key Components

### **FastAPI Server** (`app.py`)
- **Entry point**: `create_app()` factory pattern
- **Endpoints**: 
  - `POST /ingest` - Upload document, returns job_id
  - `GET /status/{job_id}` - Check ingestion status
  - `GET /health` - Health check
- **Dependencies injected**: `LocalQueue`, `VectorStore`, `Settings`
- **Background processing**: `LocalQueue` wraps `asyncio.create_task()`

### **LocalQueue** (`queue_.py`)
- **In-memory job tracking**: `_jobs` dict (job_id → result)
- **Async background tasks**: Each ingestion runs as `asyncio.Task`
- **Status tracking**: `queued → processing → completed/failed`
- **⚠️ Limitation**: Jobs lost on server restart (no persistence)

### **Pipeline** (`pipeline.py`)
- **Core function**: `async def ingest(...) -> IngestionResult`
- **Flow**: 
  1. Compute SHA-256 document_id
  2. Check OpenSearch for duplicate (early return if exists)
  3. Load document (extract text from bytes)
  4. Chunk text (5 strategies available)
  5. Embed chunks (retry with tenacity on rate limits)
  6. Bulk upsert to OpenSearch
- **Idempotency**: Content-addressed via SHA-256 hash

### **Chunkers** (`chunkers/`)
- **BaseChunker** ABC with `chunk()` and `achunk()` methods
- **5 implementations**:
  - `FixedChunker` - Character-based splits with overlap
  - `RecursiveChunker` - Smart boundary detection (default)
  - `SentenceChunker` - spaCy sentence grouping (sync only)
  - `SemanticChunker` - Topic-based with embeddings (async only)
  - `StructuredChunker` - Markdown/HTML aware

### **Embedding Providers** (`embedding_providers/`)
- **BaseEmbeddingProvider** ABC with sync `embed()` method
- **3 implementations**:
  - `OpenAIProvider` - API calls with batching (up to 2048 texts)
  - `BedrockProvider` - AWS Bedrock (no batching, one call per text)
  - `LocalProvider` - sentence-transformers (CPU/GPU)
- **Async wrapper**: `asyncio.to_thread()` in pipeline for non-blocking

### **Vector Store** (`vector_store.py`)
- **OpenSearch client**: Async aiohttp-based
- **Index management**: Auto-creates index with HNSW settings
- **Index naming**: `embeddings-{dimensions}` (derived from model)
- **Operations**:
  - `document_exists()` - Check if SHA-256 exists
  - `bulk_upsert()` - Insert chunk vectors with metadata

### **Config** (`config.py`)
- **Pydantic Settings**: Type-safe env var management
- **Single source of truth**: No other module reads env vars directly
- **Model dimensions registry**: `MODEL_DIMENSIONS` dict
- **Derived settings**: `opensearch_index` auto-derived if not set

## Data Flow

**Synchronous path** (within same server process):
```
User → FastAPI → LocalQueue.enqueue() 
                     ↓
              asyncio.create_task(ingest())
                     ↓
              load → chunk → embed → store
                     ↓
              Update _jobs dict
                     ↓
User ← FastAPI ← GET /status/{job_id}
```

**No external queue** - All processing happens in FastAPI server memory

## Deployment Model

### **Local Development**
```bash
# Terminal 1: Start OpenSearch
docker-compose up -d

# Terminal 2: Start API
uvicorn app:app --reload
```

### **Docker Compose**
```yaml
services:
  opensearch:
    image: opensearchproject/opensearch:2.11.0
    ports: ["9200:9200"]
  
  # API NOT containerized yet (Phase 3)
```

## Current Limitations

| Limitation | Impact | Fixed In |
|------------|--------|----------|
| In-memory queue | Jobs lost on restart | Phase 4 (SQSQueue) |
| Single server | No horizontal scaling | Phase 3 (ECS Fargate) |
| No S3 storage | Documents in request memory | Phase 4 (S3DocumentStore) |
| Sync blocking | Large embeddings block API | Phase 4 (Worker separation) |
| No API auth | Anyone can ingest | Phase 4 (API keys) |
| No rate limiting | DoS vulnerability | Phase 4 (slowapi) |
| Local only | Can't deploy to prod | Phase 3 (AWS infra) |

## Strengths

✅ **Simple architecture** - Easy to understand and debug  
✅ **Fast iteration** - No queue polling delay  
✅ **Type-safe config** - Pydantic validation  
✅ **Provider agnostic** - Swap embeddings via env var  
✅ **Idempotent** - SHA-256 dedup prevents re-processing  
✅ **Well-tested** - 146 passing tests  
✅ **Cost transparent** - Logs estimate before API calls  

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

## Next Evolution → Phase 3/4

Phase 0 is **development-grade**. To reach production:
- **Phase 3**: Containerize (Dockerfile), deploy to AWS (Terraform)
- **Phase 4**: Replace LocalQueue with SQS, separate workers, persistent storage
