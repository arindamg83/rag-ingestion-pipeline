# Testing Guide

## Prerequisites

1. **Install dependencies**
   ```bash
   pip install -e ".[dev]"           # core dev: pytest, ruff, pip-tools
   # For the eval framework (DeepEval, Ragas, Phoenix):
   # pip install -e ".[dev,evals]"
   ```

2. **Set up environment** - Copy and configure `.env`:
   ```bash
   cp .env.example .env
   ```

3. **Add LLM configuration** to `.env`:
   ```bash
   # LLM Provider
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
**Expected:** 462 passed, 6 deselected (eval-marker tests; see Option 4 for evals). No failures. Integration tests are included in the default run; they auto-skip if OpenSearch is unreachable rather than failing.

### Option 1b: Integration Tests (Real OpenSearch + real embedding model)
```bash
# Start OpenSearch first
docker-compose up -d

# Run integration tests — uses real LocalProvider + real VectorStore
pytest tests/ -m integration -v
```
**Expected:** 6 passed (or 6 skipped if OpenSearch is unreachable —
integration tests never fail a run because of missing services).

These tests catch what mocked unit tests cannot: dimension mismatches between
the embedding model and the vector index, real k-NN ranking quality, and
end-to-end RAG flow with the LLM mocked but everything else live.

### Option 2: End-to-End Manual Test (Full System)

1. **Start the API server**:
   ```bash
   docker compose up -d
   # or for hot-reload during development:
   uvicorn rag_pipeline.app:app --reload
   ```

2. **Walk through the endpoints** with curl:
   ```bash
   # Health
   curl -s http://localhost:8000/health | jq

   # Ingest any document — replace with your own file
   curl -X POST http://localhost:8000/ingest \
     -F "file=@your_doc.pdf" | jq

   # Wait for ingestion to complete, then check status
   curl -s http://localhost:8000/ingest/<job_id> | jq

   # RAG query
   curl -sX POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"query": "your question here", "k": 10}' | jq

   # Streaming
   curl -N "http://localhost:8000/query/stream?query=your+question&k=10"
   ```

This exercises: health check, document ingestion (load → chunk → embed → store), job polling, RAG synchronous query, streaming SSE, and source attribution.

### Option 4: Eval Suite (RAG quality metrics)

Requires `pip install -e ".[dev,evals]"` and API keys. See [`docs/EVAL.md`](docs/EVAL.md) for full methodology.

```bash
# Bring up local services
docker-compose up -d opensearch phoenix

# One-time setup (idempotent)
python -m tests.evals.scripts.fetch_corpus       # download + SHA-256 verify the Apollo 11 corpus
python -m tests.evals.scripts.ingest_corpus      # ingest into evals-apollo11-{git_sha}
python -m tests.evals.scripts.calibrate_judges   # confirm judge↔human agreement ≥0.90 (hard gate)

# Run evals (skipped by default; opt in via markers)
pytest tests/evals/ -v -m eval_smoke             # ~30s; 3 Q&A sanity check
pytest tests/evals/ -v -m eval_tier1             # ~2min; deterministic retrieval metrics (hit_rate, MRR, recall@k, context_precision)
pytest tests/evals/ -v -m eval_tier2             # ~5min for /query baseline + ~40min for agent comparison study (4 arch × 30 Q&A, ~$2)

# Compare two eval runs (/query baseline)
python tools/compare_eval_runs.py tests/evals/reports/before.json tests/evals/reports/after.json

# Render the agent comparison leaderboard
python tools/agent_comparison_report.py tests/evals/reports/agent-*.json
```

Eval suite is reporting-only in v1 (no hard thresholds yet); see [`docs/EVAL_BASELINE.md`](docs/EVAL_BASELINE.md) for current numbers and how to interpret them.

#### Agent comparison study (Tier 2 extension)

`tests/evals/test_agent_comparison.py` adds a separate harness that compares the four agent architectures (ReAct, Plan-and-Execute, Multi-Agent, Hierarchical). It spins up a `uvicorn` subprocess on port 8765 (`agent_uvicorn` fixture) so agent HTTP tool calls work — the agents make real HTTP calls back into the same server. Reports go to `tests/evals/reports/agent-{architecture}-{timestamp}.json` (a sample is committed at `tests/evals/reports/SAMPLE_agent-hierarchical.json` so reviewers can inspect the schema without running the suite).

Env vars to know:

- `AGENT_COMPARISON_LIMIT=N` — limit to the first N pairs (use for smoke runs)
- `AGENT_COMPARISON_ALL=1` — run on all 200 Q&A (default: the 30 human-curated)

See [`docs/AGENTS.md`](AGENTS.md) for the n=30 leaderboard + methodology + limitations.

### Option 5: Manual Testing

1. **Start the server:**
   ```bash
   uvicorn rag_pipeline.app:app --reload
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
