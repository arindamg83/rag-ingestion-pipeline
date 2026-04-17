# RAG Ingestion Pipeline — Visual Architecture Overview

## 1. High-Level Component Map

```mermaid
graph TB
    subgraph HTTP["HTTP Layer (app.py)"]
        A[POST /ingest] --> Q
        B[GET /ingest/job_id] --> Q
        C[GET /health] --> VS
    end

    subgraph Queue["Async Job Queue (queue_.py)"]
        Q[LocalQueue\nenqueue / get_status]
        Q --> P
    end

    subgraph Pipeline["Core Pipeline (pipeline.py)"]
        P[ingest\norchestrator]
        P --> SHA[compute_document_id\nSHA-256 of bytes]
        P --> LD[load_document\nPDF / plain text]
        P --> CE[log_cost_estimate\ncost_estimation.py]
        P --> ER[_embed_with_retry\ntenacity 3× backoff]
    end

    subgraph Chunkers["Chunkers (chunkers/)"]
        CH{achunk}
        CH --> FX[FixedSizeChunker\ncharacter windows]
        CH --> RC[RecursiveChunker\nLangChain RCTS ✓ default]
        CH --> SC[SentenceChunker\nspaCy boundaries]
        CH --> STR[StructuredChunker\nmarkdown / HTML]
        CH --> SEM[SemanticChunker\ncosine-sim boundaries]
    end

    subgraph Providers["Embedding Providers (embedding_providers/)"]
        EP{embed}
        EP --> LP[LocalProvider\nSentenceTransformer]
        EP --> OP[OpenAIProvider\ntext-embedding-3-*]
        EP --> BP[BedrockProvider\nTitan / Cohere]
    end

    subgraph Storage["Storage (vector_store.py)"]
        VS[VectorStore\nAsyncOpenSearch]
        VS --> OS[(OpenSearch\nHNSW index)]
    end

    subgraph Config["Config (config.py)"]
        CFG[Settings\npydantic-settings\n.env + env vars]
    end

    P --> CH
    P --> EP
    P --> VS
    CFG -.->|MODEL_DIMENSIONS\nindex name derivation| VS
    CFG -.->|env vars| HTTP
```

---

## 2. Request Lifecycle — Sequence Diagram

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI as FastAPI (app.py)
    participant Queue as LocalQueue (queue_.py)
    participant Pipeline as pipeline.ingest()
    participant Store as VectorStore
    participant Chunker as Chunker (achunk)
    participant Provider as EmbeddingProvider (embed)
    participant OS as OpenSearch

    Client->>FastAPI: POST /ingest (multipart file)
    FastAPI->>FastAPI: file.read() → bytes
    FastAPI->>Queue: enqueue(content, filename)
    Queue->>Queue: uuid4() → job_id; status = QUEUED
    Queue-->>FastAPI: job_id
    FastAPI-->>Client: 202 Accepted { job_id }

    Note over Queue,Pipeline: background asyncio task

    Queue->>Pipeline: ingest(content, filename, store, provider, chunker)
    Queue->>Queue: status = PROCESSING

    Pipeline->>Pipeline: SHA-256(bytes) → document_id
    Pipeline->>Store: document_exists(document_id)
    Store->>OS: term query { document_id }
    OS-->>Store: hits.total
    alt Already indexed
        Store-->>Pipeline: True
        Pipeline-->>Queue: IngestionResult(already_existed=True)
    else New document
        Store-->>Pipeline: False
        Pipeline->>Pipeline: load_document(content, filename)
        Note right of Pipeline: PDF → pypdf; else UTF-8 decode
        Pipeline->>Chunker: achunk(text)
        Chunker-->>Pipeline: list[str] chunks
        Pipeline->>Pipeline: log_cost_estimate(chunks, provider)
        Pipeline->>Provider: asyncio.to_thread(embed, chunks)
        Provider-->>Pipeline: list[list[float]] vectors
        Pipeline->>Pipeline: build ChunkVectors [{chunk_id}-{i}, doc_id, text, vector, meta}]
        Pipeline->>Store: bulk_upsert(chunk_vectors)
        Store->>OS: bulk index alternating [action, doc]
        OS-->>Store: response (check errors)
        Store-->>Pipeline: count
        Pipeline-->>Queue: IngestionResult(doc_id, chunk_count, provider)
    end

    Queue->>Queue: status = COMPLETE / FAILED

    Client->>FastAPI: GET /ingest/{job_id}
    FastAPI->>Queue: get_status(job_id)
    Queue-->>FastAPI: JobResult
    FastAPI-->>Client: { status, document_id, chunk_count, provider }
```

---

## 3. Class Hierarchy & Interfaces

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

---

## 4. Module Dependency Graph

```mermaid
graph LR
    app["app.py\nFastAPI entry"] --> queue_["queue_.py"]
    app --> config["config.py\nSettings"]
    app --> vector_store["vector_store.py"]

    queue_ --> pipeline["pipeline.py"]

    pipeline --> vector_store
    pipeline --> cost_estimation["cost_estimation.py"]
    pipeline --> chunkers_base["chunkers/base.py"]
    pipeline --> providers_base["embedding_providers/base.py"]

    chunkers_fixed["chunkers/fixed.py"] --> chunkers_base
    chunkers_recursive["chunkers/recursive.py"] --> chunkers_base
    chunkers_sentence["chunkers/sentence.py"] --> chunkers_base
    chunkers_structured["chunkers/structured.py"] --> chunkers_base
    chunkers_structured --> chunkers_recursive
    chunkers_semantic["chunkers/semantic.py"] --> chunkers_base
    chunkers_semantic --> chunkers_recursive
    chunkers_semantic --> cost_estimation

    providers_local["embedding_providers/local.py"] --> providers_base
    providers_openai["embedding_providers/openai.py"] --> providers_base
    providers_bedrock["embedding_providers/bedrock.py"] --> providers_base

    config -.->|MODEL_DIMENSIONS| vector_store
    config -.->|settings singleton| app

    style chunkers_recursive fill:#d4edda,stroke:#28a745
    style config fill:#fff3cd,stroke:#ffc107
    style pipeline fill:#cce5ff,stroke:#004085
```

> **Legend:** Green = default strategy, Yellow = single source of truth for config, Blue = core orchestrator

---

## 5. OpenSearch Index Schema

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

---

## 6. Configuration Flow

```mermaid
flowchart TD
    ENV[".env file / environment variables"]
    ENV --> S[Settings\npydantic-settings]

    S --> EP_FIELD["embedding_provider\n'local' | 'openai' | 'bedrock'"]
    S --> EM_FIELD["embedding_model\ne.g. all-MiniLM-L6-v2"]
    S --> CH_FIELD["chunker\n'recursive' | 'fixed' | 'sentence' | 'structured' | 'semantic'"]
    S --> OS_URL["opensearch_url\ndefault: http://localhost:9200"]
    S --> OS_IDX["opensearch_index\nauto-derived or explicit"]

    EM_FIELD --> DERIVE{"MODEL_DIMENSIONS\nlookup"}
    DERIVE -->|found| IDX_NAME["embeddings-{dims}\ne.g. embeddings-384"]
    DERIVE -->|not found + no explicit index| ERR["ValueError at startup\n⚠ fails loudly"]

    IDX_NAME --> OS_IDX

    style ERR fill:#f8d7da,stroke:#dc3545
    style IDX_NAME fill:#d4edda,stroke:#28a745
```

---

## 7. Known Gaps & Fragile Areas (at a glance)

```mermaid
graph TD
    subgraph G1["🔴 Not Implemented"]
        SQS["SQSQueue\ndocumented but missing\nLOCALQUEUE always used"]
        PROV_SEL["Provider/Chunker selection\napp.py hardwires LocalProvider\n+ RecursiveChunker at startup\nenv vars parsed but ignored"]
    end

    subgraph G2["🟡 Performance Risks"]
        BEDROCK["BedrockProvider\nN sequential HTTP calls\n1000 chunks = 1000 round trips"]
        SEMDUP["SemanticChunker\ndouble-embed cost:\nonce to find boundaries\nonce to store vectors"]
        MEMGROW["LocalQueue._jobs\nnever purged\nunbounded memory growth"]
    end

    subgraph G3["🟠 Silent Edge Cases"]
        CSV["CSV treated as plain text\nheaders appear in every chunk"]
        FILESZ["No file size limit\nentire file buffered in memory"]
        SENT_OVERFLOW["SentenceChunker\noversized sentences\nonly warned, not split\nmay exceed model token limit"]
    end

    subgraph G4["🔵 Future Stubs (declared, not wired)"]
        OBS["structlog\nopentelemetry-*\nlangsmith\ndeclared in pyproject.toml\nnot imported anywhere"]
    end
```

---

## 8. Chunker Strategy Decision Tree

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
