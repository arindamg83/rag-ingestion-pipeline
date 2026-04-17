# Design Decisions

**Scope**: These decisions apply across all phases of the project (Phase 0-4).

Phase-specific implementation details vary, but core principles remain constant.

## Embedding Model Strategy

**One model per deployment. All documents and all queries use the same model.**

The embedding model is set at the deployment level via `EMBEDDING_PROVIDER` env var. Every document ingested into a deployment is embedded with that model, and every query is vectorized with the same model before searching. This is a hard requirement — vector spaces are model-specific and incompatible across providers.

```
Dev deployment:   EMBEDDING_PROVIDER=local   → all docs use MiniLM (384d), free, no API calls
Prod deployment:  EMBEDDING_PROVIDER=openai  → all docs use text-embedding-3-small (1536d)
```

**Switching models requires re-ingesting the entire corpus.** Use index aliases so the cutover is atomic: build the new index in the background, validate retrieval quality, then flip the alias. The old index becomes the rollback target.

The multi-provider abstraction exists for:
- **Dev/prod parity without cost** — use a local model in dev, cloud provider in prod, same interface
- **A/B evaluation** — run the same corpus through two providers into separate indices, compare retrieval quality in LangSmith (Phase 5)
- **Future migration** — swap providers without rewriting pipeline code

It does **not** mean documents can be mixed across providers in a single searchable corpus.

---

## Decisions

| Decision | Choice | Alternative Rejected | Reason |
|---|---|---|---|
| Embedding model scope | One model per deployment | Per-request provider selection | Mixed providers fragment the corpus — queries can only search documents indexed with the same model |
| Compute for embeddings | ECS Fargate | Lambda only | Local models exceed 250MB Lambda limit; cold starts hurt latency |
| Async ingestion | SQS + job polling | Synchronous HTTP | Large files cannot block HTTP; enables retry without client reconnect |
| Vector store client | Raw `opensearch-py` | LangChain `OpenSearchVectorSearch` | Full control over HNSW settings, bulk indexing, and error handling |
| Idempotency | SHA-256 content hash | UUID per upload | Re-uploading the same document must not duplicate vectors |
| Index switchover | Alias flip | In-place re-index | Zero-downtime model migration; instant rollback to previous index |
| Observability | OpenTelemetry + LangSmith | LangSmith only | OTel is the production standard for infra traces; LangSmith for LLM-specific evals |
