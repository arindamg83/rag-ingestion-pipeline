# Testing Phase 2 RAG Query Layer

## Prerequisites

1. **Install dependencies**
   ```bash
   pip install -e ".[dev]"
   ```

2. **Set up environment** - Copy and configure `.env`:
   ```bash
   cp .env.example .env
   ```

3. **Add Phase 2 LLM configuration** to `.env`:
   ```bash
   # LLM Provider (Phase 2)
   LLM_PROVIDER=anthropic           # or: openai | bedrock
   LLM_MODEL=claude-sonnet-4-5      # or: gpt-4 | anthropic.claude-3-sonnet-20240229-v1:0
   ANTHROPIC_API_KEY=sk-ant-...     # Get from https://console.anthropic.com
   ```

   **OR use OpenAI instead:**
   ```bash
   LLM_PROVIDER=openai
   LLM_MODEL=gpt-4
   OPENAI_API_KEY=sk-...            # Get from https://platform.openai.com
   ```

4. **Start OpenSearch**
   ```bash
   docker-compose up -d
   ```

   Wait ~30 seconds for OpenSearch to be ready.

## Run Tests

### Option 1: Unit Tests (Fast)
```bash
pytest tests/ -v
```
**Expected:** 335 passed, 5 deselected (the integration tests). No failures.

### Option 1b: Integration Tests (Real OpenSearch + real embedding model)
```bash
# Start OpenSearch first
docker-compose up -d

# Run integration tests — uses real LocalProvider + real VectorStore
pytest tests/ -m integration -v
```
**Expected:** 5 passed (or 5 skipped if OpenSearch is unreachable —
integration tests never fail a run because of missing services).

These tests catch what mocked unit tests cannot: dimension mismatches between
the embedding model and the vector index, real k-NN ranking quality, and
end-to-end RAG flow with the LLM mocked but everything else live.

### Option 2: End-to-End Test (Full System)

1. **Start the API server** (in one terminal):
   ```bash
   uvicorn app:app --reload
   ```

2. **Run the test script** (in another terminal):
   ```bash
   ./test_phase2.sh
   ```

   **What it tests:**
   - ✓ Health check (`GET /health`)
   - ✓ Document ingestion (`POST /ingest`)
   - ✓ Job status polling (`GET /ingest/{job_id}`)
   - ✓ RAG query (`POST /query`)
   - ✓ Streaming query (`GET /query/stream`)
   - ✓ Source attribution
   - ✓ LLM synthesis with retrieved context

### Option 3: Manual Testing

1. **Start the server:**
   ```bash
   uvicorn app:app --reload
   ```

2. **Ingest a document:**
   ```bash
   curl -X POST http://localhost:8000/ingest \
     -F "file=@README.md"
   # Returns: {"job_id":"550e8400-e29b-41d4-a716-446655440000"}
   ```

3. **Check ingestion status:**
   ```bash
   curl http://localhost:8000/ingest/550e8400-e29b-41d4-a716-446655440000
   # Returns: {"status":"completed","chunk_count":15,...}
   ```

4. **Query with RAG:**
   ```bash
   curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{
       "query": "What is this project about?",
       "k": 5,
       "max_tokens": 200
     }'
   ```

5. **Stream a query:**
   ```bash
   curl -N http://localhost:8000/query/stream?query=What%20is%20RAG&k=3
   # Watch the response stream in real-time
   ```

## Troubleshooting

**"OpenSearch connection refused"**
- Make sure OpenSearch is running: `docker-compose ps`
- Check logs: `docker-compose logs opensearch`

**"API key not provided"**
- Verify `.env` has `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` set
- Restart the server after updating `.env`

**"No relevant documents found"**
- Ingest some documents first before querying
- Check ingestion completed: `GET /ingest/{job_id}`

**Tests fail with import errors**
- Reinstall: `pip install -e ".[dev]"`
- Check Python version: `python --version` (requires 3.11+)
