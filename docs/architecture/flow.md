# Ingestion Flow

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
