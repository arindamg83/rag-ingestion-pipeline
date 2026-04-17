# Ingestion Flow - Phase 0 (Current)

## Sequence Diagram

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI Server
    participant Q as LocalQueue (in-memory)
    participant P as Pipeline (ingest function)
    participant E as Embedding Provider
    participant OS as OpenSearch

    C->>API: POST /ingest (file upload)
    API->>API: Generate job_id (UUID)
    API->>Q: enqueue(content, filename)
    
    Note over Q: Store job_id → {"status": "queued"}
    
    Q->>Q: asyncio.create_task(ingest())
    API-->>C: 202 Accepted<br/>{job_id, status: "queued"}
    
    Note over C,API: Client can poll /status/{job_id}<br/>while background task runs
    
    Q->>Q: Update status: "processing"
    Q->>P: await ingest(content, filename, store, provider, chunker)
    
    P->>P: Compute SHA-256 document_id
    P->>OS: Check if document_id exists
    
    alt Document already indexed
        OS-->>P: Found
        P-->>Q: IngestionResult(already_existed=True)
        Q->>Q: Update status: "completed"
        Note over Q: No embedding work done<br/>(idempotent)
    else New document
        OS-->>P: Not found
        
        P->>P: load_document(content, filename)
        Note over P: Extract text from PDF/text/CSV
        
        P->>P: await chunker.achunk(text)
        Note over P: Split into chunks<br/>using configured strategy
        
        P->>P: Wrap embed() in asyncio.to_thread()
        P->>E: provider.embed(chunk_texts)
        
        Note over E: Tenacity retry logic:<br/>3 attempts, exponential backoff
        
        alt Rate limit / transient error
            E-->>P: RateLimitError
            Note over P: Wait 2s, retry
            P->>E: provider.embed(chunk_texts)
            E-->>P: vectors[]
        else Success
            E-->>P: vectors[]
        end
        
        P->>OS: bulk_upsert(chunk_vectors)
        Note over OS: Insert vectors + metadata<br/>into embeddings-{dims} index
        
        P-->>Q: IngestionResult(chunk_count, provider, already_existed=False)
        Q->>Q: Update status: "completed"
    end
    
    C->>API: GET /status/{job_id}
    API->>Q: get_status(job_id)
    Q-->>API: JobResult(status, result)
    API-->>C: 200 OK<br/>{status: "completed", result: {...}}
```

## Alternative Flow: Failure Handling

```mermaid
sequenceDiagram
    participant Q as LocalQueue
    participant P as Pipeline
    participant E as Embedding Provider

    Q->>P: await ingest(...)
    P->>E: provider.embed(chunks) [attempt 1]
    E-->>P: RateLimitError (429)
    
    Note over P: Tenacity: wait 2s
    
    P->>E: provider.embed(chunks) [attempt 2]
    E-->>P: ConnectionError
    
    Note over P: Tenacity: wait 4s
    
    P->>E: provider.embed(chunks) [attempt 3]
    E-->>P: RateLimitError (429)
    
    Note over P: All retries exhausted
    
    P-->>Q: Exception raised
    Q->>Q: Update status: "failed"<br/>Store error message
    
    Note over Q: Job marked failed,<br/>client can see error via /status
```

## Request Lifecycle

### 1. **Upload** (POST /ingest)
```python
# app.py
@app.post("/ingest")
async def ingest_endpoint(file: UploadFile):
    content = await file.read()  # Load into memory
    job_id = await queue.enqueue(content, file.filename)
    return {"job_id": job_id, "status": "queued"}
```

**Timing**: ~50ms (just accepts upload and enqueues)

### 2. **Background Processing** (LocalQueue)
```python
# queue_.py
async def enqueue(self, content: bytes, filename: str) -> str:
    job_id = str(uuid.uuid4())
    self._jobs[job_id] = JobResult(status="queued", ...)
    
    # Fire and forget
    asyncio.create_task(self._process_job(job_id, content, filename))
    
    return job_id
```

**Timing**: Immediate task creation, processing runs in background

### 3. **Ingestion Pipeline**
```python
# pipeline.py
async def ingest(...) -> IngestionResult:
    # 1. Compute document_id (instant)
    document_id = hashlib.sha256(content).hexdigest()
    
    # 2. Check OpenSearch (~10-50ms)
    if await store.document_exists(document_id):
        return IngestionResult(already_existed=True)
    
    # 3. Load document (~50-200ms for PDF)
    text = load_document(content, filename)
    
    # 4. Chunk text (~100-2500ms depending on chunker)
    chunks = await chunker.achunk(text)
    
    # 5. Embed chunks (~1-10s depending on provider)
    vectors = await asyncio.to_thread(
        embed_with_retry, provider, chunks
    )
    
    # 6. Store vectors (~100-500ms)
    await store.bulk_upsert(chunk_vectors)
    
    return IngestionResult(chunk_count=len(chunks), ...)
```

**Total timing**: 2-15 seconds (varies by document size, chunker, provider)

### 4. **Status Polling** (GET /status/{job_id})
```python
# app.py
@app.get("/status/{job_id}")
async def get_status(job_id: str):
    result = await queue.get_status(job_id)
    if result is None:
        raise HTTPException(404, "Job not found")
    return result
```

**Timing**: ~5ms (in-memory dict lookup)

## Timing Breakdown

### **Typical 100-page PDF ingestion**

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

### **Semantic chunking adds overhead**

| Step | Time | Notes |
|------|------|-------|
| Sentence splitting | 2.5s | spaCy NLP parsing |
| Sentence embedding | 5s | 1000 sentences via API |
| Similarity calculation | 50ms | Numpy cosine similarity |
| Chunk embedding | 3s | 180 chunks (fewer than Recursive) |
| **Total** | **~12s** | **2x slower, better quality** |

## Concurrency Model

### **Current: Single Process, Async I/O**

```
FastAPI (uvicorn)
├─ Main thread
│  ├─ Request 1: POST /ingest → create_task() → return 202
│  ├─ Request 2: GET /status → dict lookup → return 200
│  └─ Request 3: POST /ingest → create_task() → return 202
│
└─ Background tasks (asyncio event loop)
   ├─ Task 1: ingest() → await embed() → await store()
   ├─ Task 2: ingest() → await embed() → await store()
   └─ Task 3: ingest() → await embed() → await store()
```

**Limits:**
- CPU-bound work (embedding on local models) blocks event loop
- Memory-bound (all documents in RAM during processing)
- Single server (no horizontal scaling)

**Mitigations in current code:**
- `asyncio.to_thread()` offloads sync `embed()` to thread pool
- OpenSearch uses async `aiohttp` client (non-blocking I/O)

## Error Propagation

```
Exception in ingest()
        ↓
Caught by LocalQueue._process_job()
        ↓
Job status set to "failed"
        ↓
Error message stored in JobResult
        ↓
Client polls /status → sees "failed" + error
```

**No retry at queue level** (retries handled by tenacity inside `embed()`)

## State Management

### **Job Tracking** (in-memory dict)
```python
_jobs: dict[str, JobResult] = {
    "job-abc-123": JobResult(
        status="completed",
        result=IngestionResult(...),
        created_at=datetime(...)
    )
}
```

**Persistence**: ❌ None (lost on restart)

### **Document Tracking** (OpenSearch)
```json
{
  "_index": "embeddings-1536",
  "_id": "sha256-abc...def-0",
  "_source": {
    "document_id": "sha256-abc...def",
    "chunk_id": "sha256-abc...def-0",
    "chunk_index": 0,
    "filename": "sample.pdf",
    "text": "This is the first chunk...",
    "vector": [0.1, 0.3, -0.2, ...]
  }
}
```

**Persistence**: ✅ Durable in OpenSearch

## Comparison: Phase 0 vs Phase 4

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
