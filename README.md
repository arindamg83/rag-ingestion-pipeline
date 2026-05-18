# RAG Ingestion Pipeline

A production-grade RAG system with document ingestion, vector storage, and query APIs. Ingest documents (PDF, text, JSON, Markdown, HTML, images, audio), chunk intelligently, generate embeddings, store in OpenSearch, and query with LLM-powered synthesis from retrieved context.

**Plus a four-architecture LangGraph agent comparison study** — ReAct, Plan-and-Execute, Multi-Agent, and Hierarchical — evaluated against a calibrated 30-pair LLM-judge benchmark. Leaderboard, methodology, and architecture decision framework in [`docs/AGENTS.md`](docs/AGENTS.md).

## Architecture

### Ingestion Flow
```
POST /ingest
    │
    ▼
[FastAPI]  →  enqueue job  →  [LocalQueue]  (SQS-backed workers documented in PHASE-4-DESIGN.md)
                                      │
                                      ▼
                              load_document  (7 loaders: PDF, text, JSON, Markdown, HTML, image, audio)
                                      │
                                      ▼
                              chunk_text  (5 strategies: fixed, recursive, sentence, structured, semantic)
                                      │
                                      ▼
                              embed_chunks  (3 providers: local, OpenAI, Bedrock)
                                      │
                                      ▼
                              store_vectors  (OpenSearch bulk upsert with HNSW)
```

### Query Flow
```
POST /query
    │
    ▼
embed_query  →  k-NN search  →  format_context  →  LLM generate
                      │                                   │
                      ▼                                   ▼
               [OpenSearch]                      [Anthropic/OpenAI/Bedrock]
                                                         │
                                                         ▼
                                              synthesized answer + sources
```

- **OpenSearch** stores vectors with HNSW indexing (approximate nearest-neighbor)
- **LocalQueue** is the shipped queue impl; an SQS-backed worker design lives in `docs/PHASE-4-DESIGN.md` and will land when scaling beyond ~100s of docs/day
- **RAG Orchestrator** coordinates: embed query → search → format context → LLM synthesis
- **Streaming** via Server-Sent Events for real-time response delivery
- **Phoenix OTel tracing** wired into the production app (`register(auto_instrument=True)` + FastAPI + HTTPX instrumentation) so `/agent/query` renders as a single nested trace tree

For full component diagrams and design decisions, see [`docs/architecture.md`](docs/architecture.md).

## Understanding this codebase

Two complementary paths, depending on whether you want to **read** or **explore**.

### Read the docs (linear, narrative)

| File | Purpose |
|---|---|
| [`README.md`](README.md) | Quick start, configuration, API surface (you're here) |
| [`docs/ONBOARDING.md`](docs/ONBOARDING.md) | New-contributor walkthrough — layers, key concepts, complexity hotspots |
| [`docs/architecture.md`](docs/architecture.md) | Component diagrams, design decisions, phase evolution |
| [`CLAUDE.md`](CLAUDE.md) | Project status, fragile areas, extension points (also primes Claude Code) |
| [`docs/AGENTS.md`](docs/AGENTS.md) | Agent comparison study: ReAct, Plan-and-Execute, Multi-Agent, Hierarchical |
| [`docs/SPRINT.md`](docs/SPRINT.md) | Day-by-day execution log of the build sprints |
| [`docs/PHASE-4-DESIGN.md`](docs/PHASE-4-DESIGN.md) | Future-state production architecture (theory only) |
| [`docs/EVAL.md`](docs/EVAL.md) | RAG evaluation methodology: 6-metric taxonomy, judge calibration, two-tier CI |
| [`docs/EVAL_EXPERIMENTS.md`](docs/EVAL_EXPERIMENTS.md) | Running log of eval measurements — v1.0 capture + v1.1+ iterations + diagnostic interpretation |

Recommended order for a new contributor: README → ONBOARDING.md → CLAUDE.md → architecture.md → pick a fragile area to explore. For the eval framework specifically, read EVAL.md then EVAL_EXPERIMENTS.md.

### Explore the knowledge graph (interactive)

The repo ships two [Understand-Anything](https://github.com/Lum1104/Understand-Anything) graphs:

- **`.understand-anything/knowledge-graph.json`** — structural view: every file, class, function, and the import/contains/inherits/tested_by edges (343 nodes, 677 edges, 10 layers, 12-step guided tour).
- **`.understand-anything/domain-graph.json`** — domain view: 6 business domains (Document Ingestion, Knowledge Query, Agent Reasoning, Evaluation & Quality, Cost & Observability, Configuration & Infrastructure) decomposed into 21 flows and 67 process steps that link back to the implementing files.

```bash
# Launch the interactive dashboard (toggle structural / domain view in the UI)
/understand-anything:understand-dashboard
```

Use the **structural view** when you want to see *which test exercises which class*, *which loaders inherit from `BaseLoader`*, or *what depends on `config.py`*. Use the **domain view** when you want to see *what business flow this code participates in* — questions a linear doc can't answer cleanly.

### Other useful skill commands

| Command | When to use |
|---|---|
| `/understand-anything:understand-explain <path>` | Deep-dive on a specific file or function — useful for PR review |
| `/understand-anything:understand-diff` | See which parts of the system your uncommitted changes affect |
| `/understand-anything:understand-chat` | Ask natural-language questions over the graph ("which parts handle auth?") |
| `/understand-anything:understand --full` | Regenerate both graphs after significant code or doc changes |
| `/understand-anything:understand-onboard` | Regenerate `docs/ONBOARDING.md` after the architecture shifts |
| `/understand-anything:understand-domain` | Regenerate the domain graph if business flows change |

## Project Structure

```
rag-ingestion-pipeline/
├── src/
│   └── rag_pipeline/             # The installable package
│       ├── app.py                # FastAPI: /ingest, /query, /query/stream, /agent/query, /health
│       ├── pipeline.py           # Ingestion: load → chunk → embed → store
│       ├── rag.py                # RAG orchestrator: query → search → synthesize
│       ├── config.py             # All env var parsing via pydantic-settings
│       ├── vector_store.py       # OpenSearch client: index mgmt, upsert, dense k-NN + BM25 primitives
│       ├── retrievers/           # Retriever abstraction: DenseRetriever + HybridRetriever (BM25 + dense, RRF fusion)
│       ├── queue.py              # LocalQueue impl; SQS-backed worker design in PHASE-4-DESIGN.md
│       ├── embedding_costs.py    # Embedding pre-flight cost estimation
│       ├── loaders/              # 7 document loaders (PDF, text, JSON, Markdown, HTML, image, audio)
│       ├── chunkers/             # 5 chunking strategies (fixed, recursive, sentence, structured, semantic)
│       ├── embedding_providers/  # Constructed via EmbeddingProviderFactory (OpenAI / Bedrock / Local)
│       ├── llm_providers/        # Constructed via LLMProviderFactory (Anthropic / OpenAI / Bedrock)
│       └── agents/               # 4 production agent architectures + shared cost/latency utilities
│           ├── react.py          # ReAct (LangChain create_agent)
│           ├── plan_and_execute.py  # Plan-and-Execute (raw StateGraph)
│           ├── multi_agent.py    # Researcher → Critic → Synthesizer
│           ├── hierarchical.py   # Manager → shallow/broad/deep workers
│           ├── cost.py           # LLM pricing table + compute_cost
│           ├── latency.py        # p50/p95/p99 helpers
│           └── tools/rag_tool.py # LangChain tool wrapping /query over HTTP
├── tests/                        # 462 unit + integration tests (pytest + pytest-asyncio)
│   ├── test_agents/              # Per-architecture unit tests
│   ├── test_compare_agent_runs.py        # Tests for the leaderboard renderer
│   ├── test_evals_conftest_helpers.py    # Tests for the eval subprocess fixture helpers
│   └── evals/                    # Eval framework: corpus, golden set, judges, Tier 1/2 metrics
│       ├── test_agent_comparison.py      # n=30 agent comparison harness (4 arch × 30 Q&A)
│       └── reports/SAMPLE_*.json         # Committed sample report (schema reference)
├── docs/                         # Architecture, eval methodology, agent comparison study
├── notebooks/                    # Interactive walkthroughs
│   ├── pipeline_walkthrough.ipynb    # load → chunk → embed → store + RAG query
│   └── agents_walkthrough.ipynb      # 4 agent architectures side-by-side
└── tools/
    ├── compare_eval_runs.py      # Diff two /query eval reports as a markdown delta
    └── agent_comparison_report.py    # Render the n=30 agent leaderboard as markdown
```

## Quickstart

### Prerequisites

- Python 3.11+
- Docker + docker-compose (for OpenSearch, Phoenix, and the API container)

### Setup

```bash
# Clone and enter project
git clone <repo>
cd rag-ingestion-pipeline

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies. Available extras: dev, evals, tracing, notebook.
pip install -e ".[dev]"                              # core + dev tooling (CI baseline)
# pip install -e ".[dev,tracing]"                    # add Phoenix OTel tracing for local uvicorn
# pip install -e ".[dev,evals,tracing]"              # add eval framework — see docs/EVAL.md
# pip install -e ".[dev,evals,tracing,notebook]"     # everything (adds JupyterLab)

# Install spaCy language model (required for SentenceChunker)
python -m spacy download en_core_web_sm

# Copy and configure environment
cp .env.example .env
```

### Local development

```bash
# Start local OpenSearch
docker-compose up -d opensearch

# Run the API on the host (auto-reloads on code changes)
uvicorn rag_pipeline.app:app --reload
```

### Run the full stack in Docker

For a containerized API + OpenSearch (matches what we deploy to App Runner):

```bash
# API keys are read from your local .env / shell — never baked into the image
docker compose up --build

# Then exercise the endpoints
curl http://localhost:8000/health
curl -X POST http://localhost:8000/ingest -F file=@README.md
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
     -d '{"query":"What does this pipeline do?","k":3}'
```

The image is multi-stage: a `builder` stage compiles wheels, a `runtime` stage
copies only the resolved site-packages. Sentence-transformer model weights
download lazily on first `/ingest` call, so the image stays slim and config-agnostic.

### Run tests

```bash
# Unit tests only (fast, no external services required)
pytest tests/ -v

# Include integration tests — requires OpenSearch on localhost:9200
docker-compose up -d
pytest tests/ -m integration -v

# Eval suite — requires docker compose + API keys; see docs/EVAL.md
pytest tests/evals/ -v -m eval_smoke    # ~30s; 3 Q&A sanity check
pytest tests/evals/ -v -m eval_tier1    # ~2min; deterministic retrieval metrics
pytest tests/evals/ -v -m eval_tier2    # ~5min; LLM-judge metrics, ~$1.50
```

Integration and eval tests are skipped by default (`addopts` in `pyproject.toml`).
They auto-skip individually if OpenSearch is unreachable, so a missing
service never turns a unit-test run red.

Integration tests catch what mocked unit tests cannot: dimension mismatches between the embedding model and the vector index, real k-NN ranking quality, and end-to-end RAG flow with the LLM mocked but everything else live.

## Configuration

All config is via environment variables (see `.env.example`):

### Ingestion Settings
| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_PROVIDER` | `local` | `openai` \| `bedrock` \| `local` |
| `EMBEDDING_MODEL` | provider-specific | Model name (e.g., `text-embedding-3-small`) |
| `CHUNKER` | `recursive` | `fixed` \| `recursive` \| `sentence` \| `structured` \| `semantic` |
| `OPENSEARCH_URL` | `http://localhost:9200` | OpenSearch endpoint |
| `OPENSEARCH_INDEX` | derived from model | Override index name |
| `QUEUE_TYPE` | `local` | `sqs` \| `local` |
| `SQS_QUEUE_URL` | — | Required when `QUEUE_TYPE=sqs` |

### Query Settings
| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` \| `openai` \| `bedrock` |
| `LLM_MODEL` | `claude-sonnet-4-5` | Model name (e.g., `gpt-4`, `claude-opus-4-7`) |
| `RETRIEVAL_MODE` | `dense` | `dense` (kNN only) \| `hybrid` (kNN + BM25 fused with RRF). Hybrid is opt-in; see `docs/EVAL_EXPERIMENTS.md` v1.3 for the rationale. |
| `ANTHROPIC_API_KEY` | — | Required when `LLM_PROVIDER=anthropic` |
| `OPENAI_API_KEY` | — | Required for OpenAI embedding or LLM |
| `AWS_REGION` | `us-east-1` | Required for Bedrock embedding or LLM |

**One embedding provider per deployment.** Switching providers requires re-ingesting the corpus (vector spaces are model-specific).

## Embedding Providers

| Provider | Model | Dimensions | Cost |
|---|---|---|---|
| `local` | all-MiniLM-L6-v2 | 384 | Free |
| `local` | all-mpnet-base-v2 | 768 | Free |
| `local` | BAAI/bge-large-en-v1.5 | 1024 | Free |
| `openai` | text-embedding-3-small | 1536 | Pay-per-token |
| `openai` | text-embedding-3-large | 3072 | Pay-per-token |
| `bedrock` | amazon.titan-embed-text-v1 | 1024 | Pay-per-token |
| `bedrock` | cohere.embed-english-v3 | 1024 | Pay-per-token |

## LLM Providers

| Provider | Model | Context Window | Streaming | Cost (input / output per 1M tokens) |
|---|---|---|---|---|
| `anthropic` | claude-sonnet-4-5 | 200K | ✓ | $3 / $15 |
| `anthropic` | claude-sonnet-4-6 | 200K | ✓ | $3 / $15 |
| `anthropic` | claude-opus-4-7 | 200K | ✓ | $15 / $75 |
| `anthropic` | claude-haiku-4-5 | 200K | ✓ | $0.80 / $4 |
| `openai` | gpt-4 | 8K | ✓ | $30 / $60 |
| `openai` | gpt-4-turbo | 128K | ✓ | $10 / $30 |
| `openai` | gpt-4o | 128K | ✓ | $2.50 / $10 |
| `openai` | gpt-4o-mini | 128K | ✓ | $0.15 / $0.60 |
| `openai` | gpt-3.5-turbo | 16K | ✓ | $0.50 / $1.50 |
| `bedrock` | anthropic.claude-3-sonnet-20240229-v1:0 | 200K | ✓ | $3 / $15 |
| `bedrock` | anthropic.claude-3-opus-20240229-v1:0 | 200K | ✓ | $15 / $75 |
| `bedrock` | anthropic.claude-3-haiku-20240307-v1:0 | 200K | ✓ | $0.25 / $1.25 |

Pricing source of truth: `src/rag_pipeline/agents/cost.py:PRICING`. Adding a model elsewhere without updating that table raises `KeyError` at runtime — intentional, to prevent silent zero-cost rows in the comparison study.

## Chunking Strategies

| Strategy | Class | Best for |
|---|---|---|
| `fixed` | `FixedSizeChunker` | Uniform text (logs, code) |
| `recursive` | `RecursiveChunker` | General prose (default) |
| `sentence` | `SentenceChunker` | Dense prose requiring full sentences |
| `structured` | `StructuredChunker` | Markdown, HTML, technical docs |
| `semantic` | `SemanticChunker` | Highest quality; async; expensive |

`SemanticChunker` is async — call it with `await chunker.achunk(text)`.

## API

### Ingestion
```bash
# Upload a document for ingestion
POST /ingest
    Body: multipart/form-data with file
    Returns: 202 { "job_id": "uuid" }

# Poll ingestion job status
GET /ingest/{job_id}
    Returns: {
        "status": "pending|processing|completed|failed",
        "document_id": "sha256-hash",
        "chunk_count": 42,
        "provider": "openai text-embedding-3-small",
        "error": null
    }
```

### Query
```bash
# Query the knowledge base with RAG
POST /query
    Body: {
        "query": "What is retrieval augmented generation?",
        "k": 10,             # number of chunks to retrieve (default: 10)
        "max_tokens": 1024   # max tokens in LLM response (default: 1024)
    }
    Returns: {
        "query": "...",
        "answer": "Synthesized answer from LLM using retrieved context",
        "sources": [
            {
                "text": "chunk text",
                "score": 0.85,
                "metadata": { "filename": "doc.pdf", "page": 3 },
                "chunk_id": "uuid"
            }
        ],
        "model": "claude-sonnet-4-5"
    }

# Stream query response in real-time (SSE)
GET /query/stream?query=...&k=10&max_tokens=1024
    Returns: text/event-stream
    Events:
        event: sources
        data: [{ "text": "...", "score": 0.85, ... }]
        
        event: content
        data: { "text": "partial answer chunk" }
        
        event: done
        data: { "model": "claude-sonnet-4-5" }
```

### Agent Query
```bash
# Query using a LangGraph agent architecture
POST /agent/query
    Body: {
        "question": "What happened during the Apollo 11 lunar landing?",
        "architecture": "react",  # react | plan-and-execute | multi-agent | hierarchical
        "k": 10,                  # optional, retrieval count (default: 10)
        "max_tokens": 1024        # optional, LLM response limit (default: 1024)
    }
    Returns: {
        "answer": "Synthesized answer from agent orchestrating multiple RAG calls",
        "architecture": "react",
        "iterations": 3,          # agent decision cycles
        "rag_calls": [
            {"query": "Apollo 11 landing", "chunk_count": 5},
            {"query": "lunar module descent", "chunk_count": 5}
        ],
        "cost_usd": 0.0234,       # total cost (agent LLM + RAG calls)
        "latency_seconds": 12.4,
        "model": "claude-sonnet-4-5"
    }
```

**Agent architectures:**
- `react` — Tool-calling loop: thought → action → observation (fastest, p50=10.4s)
- `plan-and-execute` — Upfront plan, then execute steps (high tail latency, p95=102s)
- `multi-agent` — Researcher → Critic → Synthesizer with revision loop
- `hierarchical` — Manager routes to shallow/broad/deep workers (best ROI: $0.0169/correct)

See [`docs/AGENTS.md`](docs/AGENTS.md) for the full comparison study (n=30 benchmark).

### Health
```bash
GET /health
    Returns: { "opensearch": "ok|error" }
```

### Usage Example
```bash
# Ingest a document
curl -X POST http://localhost:8000/ingest \
  -F "file=@paper.pdf"
# {"job_id":"550e8400-e29b-41d4-a716-446655440000"}

# Check status
curl http://localhost:8000/ingest/550e8400-e29b-41d4-a716-446655440000
# {"status":"completed","chunk_count":15,"provider":"local all-MiniLM-L6-v2"}

# Query with RAG
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the main findings?",
    "k": 3,
    "max_tokens": 512
  }'

# Stream response
curl -N http://localhost:8000/query/stream?query=What+are+the+main+findings&k=3

# Query with an agent (orchestrates multiple RAG calls)
curl -sX POST http://localhost:8000/agent/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What was the significance of Apollo 11?",
    "architecture": "hierarchical"
  }' | jq
```

## Dependency Management

Direct dependencies are declared in `pyproject.toml`. Pinned transitive dependencies live in `requirements.txt`, generated by `pip-compile`:

```bash
pip install pip-tools
pip-compile requirements.in --output-file requirements.txt
```

To upgrade all dependencies:

```bash
pip-compile --upgrade requirements.in --output-file requirements.txt
```
