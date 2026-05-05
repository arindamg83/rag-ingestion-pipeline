# Phase 4: Production Hardening Design

**Status:** Deferred (design doc only, not implemented)  
**Purpose:** Document async job processing architecture for future production deployment

---

## Overview

Phase 4 transforms the pipeline from single-server synchronous processing to distributed async job processing with fault tolerance and observability. This phase is **not implemented** in the current sprint (Phase 2 focus on RAG query layer).

**When to implement:**
- Scaling beyond 100s of documents/day
- Need for fault tolerance and retry logic
- Multi-instance deployment (horizontal scaling)
- Production SLAs for ingestion throughput

---

## Architecture

```
┌─────────────┐      ┌─────────┐      ┌────────────┐      ┌───────────┐
│   FastAPI   │─────▶│   SQS   │─────▶│  Workers   │─────▶│ OpenSearch│
│  (HTTP API) │      │  Queue  │      │ (ECS/Fargate)│      │  Cluster  │
└─────────────┘      └─────────┘      └────────────┘      └───────────┘
       │                                     │
       │                                     │
       ▼                                     ▼
┌─────────────┐                      ┌────────────┐
│  DynamoDB   │                      │     S3     │
│  (Job State)│                      │ (Documents)│
└─────────────┘                      └────────────┘
       │
       ▼
┌─────────────┐
│     DLQ     │
│ (Failed Jobs)│
└─────────────┘
```

---

## Components

### 1. SQS Queue (Async Job Processing)

**Purpose:** Decouple HTTP ingestion from embedding/indexing work.

**Implementation:**
- `POST /ingest` → upload file to S3, enqueue job_id in SQS, return 202
- Workers poll SQS → download from S3 → process → ack message
- Visibility timeout: 15 minutes (embeddings can be slow)
- Max receives: 3 (retry up to 3 times before DLQ)

**Why SQS?**
- Exactly-once processing with deduplication
- Built-in retry and DLQ
- No state management (queue handles in-flight tracking)
- Scales to millions of messages

**Configuration:**
```python
# config.py additions
queue_url: str  # SQS queue URL
dlq_url: str    # Dead-letter queue URL
s3_bucket: str  # Document storage bucket
```

**Code changes:**
```python
# queue_.py - replace LocalQueue with SQSQueue
class SQSQueue:
    async def enqueue(self, content: bytes, filename: str) -> str:
        # 1. Upload content to S3: s3://{bucket}/documents/{job_id}
        # 2. Send message to SQS with job_id + S3 key
        # 3. Write initial job state to DynamoDB
        # 4. Return job_id
        ...

    async def poll(self) -> Job | None:
        # 1. Receive message from SQS (long polling, 20s wait)
        # 2. Download content from S3
        # 3. Return Job with content + job_id
        ...

    async def ack(self, job_id: str) -> None:
        # Delete message from SQS
        ...

    async def nack(self, job_id: str, error: str) -> None:
        # Log error to DynamoDB, let SQS retry or send to DLQ
        ...
```

---

### 2. DynamoDB (Job State Tracking)

**Purpose:** Persistent job status for `GET /ingest/{job_id}` polling.

**Schema:**
```
Table: ingestion_jobs
Primary Key: job_id (String)
Attributes:
  - status: ENUM(pending, processing, completed, failed)
  - filename: String
  - document_id: String (SHA-256, set on completion)
  - chunk_count: Number
  - provider: String (embedding provider)
  - error: String (null if succeeded)
  - created_at: ISO8601 timestamp
  - updated_at: ISO8601 timestamp
  - ttl: Number (auto-delete after 7 days)
```

**Code changes:**
```python
# Add DynamoDBJobStore
class DynamoDBJobStore:
    async def create_job(self, job_id: str, filename: str) -> None:
        table.put_item(Item={
            "job_id": job_id,
            "status": "pending",
            "filename": filename,
            "created_at": now_iso(),
            "ttl": int(time.time()) + 7 * 24 * 3600,  # 7 days
        })

    async def update_job(self, job_id: str, status: str, **kwargs) -> None:
        table.update_item(
            Key={"job_id": job_id},
            UpdateExpression="SET #status = :status, updated_at = :now, ...",
            ...
        )

    async def get_job(self, job_id: str) -> dict | None:
        response = table.get_item(Key={"job_id": job_id})
        return response.get("Item")
```

**Why DynamoDB?**
- Single-digit millisecond reads (fast polling)
- No schema migrations (NoSQL)
- TTL auto-deletes old jobs (cost optimization)
- Scales without capacity planning

---

### 3. S3 (Document Storage)

**Purpose:** Store uploaded documents before processing.

**Rationale:**
- SQS message size limit: 256KB (too small for PDFs/images)
- Lambda payload limit: 6MB (still too small for large docs)
- S3: unlimited object size, pay for storage only

**Layout:**
```
s3://{bucket}/
  documents/{job_id}      # Raw uploaded file
  failed/{job_id}         # Copy if processing failed (for debugging)
```

**Code changes:**
```python
# POST /ingest
async def ingest_document(file: UploadFile) -> dict:
    content = await file.read()
    job_id = str(uuid.uuid4())

    # Upload to S3
    s3_client.put_object(
        Bucket=cfg.s3_bucket,
        Key=f"documents/{job_id}",
        Body=content,
    )

    # Enqueue job
    await queue.enqueue(job_id, file.filename)
    return {"job_id": job_id}
```

---

### 4. Worker Processes (ECS Fargate)

**Purpose:** Poll SQS, process documents, update state.

**Deployment:**
- ECS Fargate task: `rag-worker`
- Auto-scaling: 1-10 tasks based on SQS queue depth
- Each task polls SQS in a loop

**Worker loop:**
```python
# worker.py
async def main():
    while True:
        job = await queue.poll()
        if not job:
            await asyncio.sleep(1)
            continue

        try:
            result = await ingest(job.content, job.filename, ...)
            await job_store.update_job(job.job_id, "completed", ...)
            await queue.ack(job.job_id)
        except Exception as e:
            await job_store.update_job(job.job_id, "failed", error=str(e))
            await queue.nack(job.job_id, str(e))
```

**Why Fargate over Lambda?**
- Local embedding models exceed 250MB Lambda limit
- Embedding can take >15 minutes (Lambda max is 15 min)
- Fargate: no package size limit, no timeout

---

### 5. Dead-Letter Queue (Failed Jobs)

**Purpose:** Capture jobs that failed after max retries.

**Implementation:**
- SQS DLQ receives messages after 3 failed attempts
- CloudWatch alarm triggers when DLQ depth > 10
- Manual investigation required (check S3 copy of failed doc)

**Monitoring:**
```python
# CloudWatch Alarms
DLQDepthAlarm:
  Metric: ApproximateNumberOfMessagesVisible
  Threshold: > 10
  Action: SNS → PagerDuty
```

---

### 6. OpenTelemetry Tracing

**Purpose:** Distributed request tracing across API + workers.

**Implementation:**
- Inject trace_id into SQS message attributes
- Workers extract trace_id and continue trace
- Send spans to AWS X-Ray or Honeycomb

**Code changes:**
```python
# app.py
from opentelemetry import trace

tracer = trace.get_tracer(__name__)

@app.post("/ingest")
async def ingest_document(file: UploadFile):
    with tracer.start_as_current_span("ingest_http"):
        trace_id = trace.get_current_span().get_span_context().trace_id
        # Include trace_id in SQS message attributes
        ...
```

---

## Placeholder TODOs in Code

Mark locations where Phase 4 work would be integrated:

```python
# app.py - POST /ingest
async def ingest_document(file: UploadFile):
    content = await file.read()
    # TODO(Phase 4): Upload to S3 instead of passing bytes directly
    # s3_client.put_object(Bucket=cfg.s3_bucket, Key=f"documents/{job_id}", Body=content)
    job_id = await _queue.enqueue(content, file.filename or "upload")
    return {"job_id": job_id}

# queue_.py - LocalQueue
class LocalQueue:
    # TODO(Phase 4): Replace with SQSQueue
    # - enqueue() → S3 upload + SQS send_message
    # - poll() → SQS receive_message + S3 download
    # - ack() → SQS delete_message
    # - nack() → log error, let SQS retry
    ...
```

---

## Migration Path

**Phase 2 → Phase 4 cutover:**

1. **Deploy infrastructure** (Terraform):
   - SQS queue + DLQ
   - DynamoDB table
   - S3 bucket
   - Fargate cluster

2. **Deploy workers**:
   - Build Docker image with worker.py
   - Deploy to ECS Fargate
   - Scale to 1 task, verify polling works

3. **Switch queue implementation**:
   - Update `create_app()` to use `SQSQueue` instead of `LocalQueue`
   - Deploy API with feature flag: `USE_SQS=true`

4. **Monitor cutover**:
   - Watch DLQ for failures
   - Compare throughput (jobs/min) vs Phase 2

5. **Decommission old pipeline**:
   - Stop synchronous processing
   - Remove `LocalQueue` code

---

## Cost Estimation

**Assumptions:** 1000 documents/day, avg 5 pages, 2KB/chunk

| Service | Usage | Cost/month |
|---------|-------|------------|
| SQS | 1000 requests/day × 30 = 30K requests | $0.01 |
| DynamoDB | 30K writes + 90K reads (3 polls/job) | $0.15 |
| S3 | 1000 docs × 1MB × 30 days = 30GB | $0.69 |
| Fargate | 1 vCPU, 2GB RAM, 24/7 | $29.55 |
| **Total** | | **~$30/month** |

**Scaling:** At 10K docs/day, cost rises to ~$60/month (Fargate remains constant, queue/storage scales linearly).

---

## When to Revisit

**Triggers for Phase 4 implementation:**

- Ingestion latency > 30 seconds (blocking HTTP)
- Request timeouts (documents too large for sync processing)
- Need for fault tolerance (workers crash = data loss in Phase 2)
- Horizontal scaling (>1 API instance)

**Interview talking points:**

*"For the demo, ingestion is synchronous. In production, I'd add SQS for async job queuing, DynamoDB for job status tracking, and worker containers polling the queue. I kept it simple for the portfolio to focus on the AI architecture—the RAG query layer and multi-agent orchestration. The async job pattern is straightforward AWS services integration."*
