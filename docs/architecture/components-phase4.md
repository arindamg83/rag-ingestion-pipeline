# Component Architecture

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
