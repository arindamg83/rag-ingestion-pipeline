# Architecture

This project evolves through 4 phases, each with different architectural characteristics.

---

## Phase 0: Current Implementation ✅

- [Component Diagram](architecture/components-phase0.md) — FastAPI server with LocalQueue and OpenSearch
- [Ingestion Flow](architecture/flow-phase0.md) — Synchronous pipeline in single process
- **Status**: Implemented and deployed for development
- **Suitable for**: Local development, testing, small-scale demos
- **Limitations**: In-memory queue, single server, no persistence

---

## Phase 4: Production Architecture 🚧

- [Component Diagram](architecture/components-phase4.md) — AWS infrastructure with ECS, SQS, S3, Lambda
- [Ingestion Flow](architecture/flow-phase4.md) — Distributed workers with async processing
- **Status**: Planned (Phases 1-3 are intermediate steps)
- **Suitable for**: Production deployments, high scale, fault tolerance
- **Features**: Horizontal scaling, durable queues, persistent storage, API security

---

## Common Across All Phases

- [Design Decisions](architecture/decisions.md) — Core design rationale, embedding model strategy, key tradeoffs

---

## Evolution Path

```
Phase 0 (Current)          Phase 1             Phase 2              Phase 3              Phase 4
─────────────────          ───────             ───────              ───────              ───────
FastAPI + LocalQueue   →   + Multi-format   →  + LLM query     →   + Docker/AWS     →  + SQS/Workers
OpenSearch                 loaders              /query endpoint      Terraform            DynamoDB
PDF/text only              DOCX/audio/OCR       7 LLM providers      ECS Fargate          S3 storage
Development-grade          Content expansion    Complete RAG         Infrastructure       Production-ready
```

See [../demo/README.md](../demo/README.md) for detailed demo guides for each phase.
