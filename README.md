# RAG Ingestion Pipeline

A production-grade document ingestion pipeline for Retrieval-Augmented Generation. Accepts PDFs, text files, and CSVs; chunks them intelligently; generates embeddings via a provider-agnostic abstraction; and stores vectors in OpenSearch.

## Architecture

```
POST /ingest
    │
    ▼
[FastAPI]  →  enqueue job  →  [SQS / thread pool]
                                      │
                                      ▼
                              load_document
                                      │
                                      ▼
                              chunk_text  (strategy selected by CHUNKER env var)
                                      │
                                      ▼
                              embed_chunks  (provider selected by EMBEDDING_PROVIDER)
                                      │
                                      ▼
                              store_vectors  (OpenSearch bulk upsert)
```

- **Lambda** handles HTTP ingestion requests
- **Fargate** handles heavy embedding workloads (local models exceed Lambda's 250MB package limit)
- **OpenSearch** stores vectors with HNSW indexing (k-NN)
- **SQS** decouples ingestion from embedding; DLQ after 3 retries

For full component diagrams and design decisions, see [`docs/architecture.md`](docs/architecture.md).

## Project Structure

```
rag-ingestion-pipeline/
├── app.py                    # FastAPI: /ingest, /ingest/{job_id}, /health
├── pipeline.py               # Core logic: load → chunk → embed → store
├── config.py                 # All env var parsing via pydantic-settings
├── vector_store.py           # opensearch-py client: index mgmt, bulk upsert
├── queue.py                  # SQS producer/consumer (local: thread pool)
├── evals.py                  # LangSmith retrieval evaluation
├── chunkers/
│   ├── base.py               # BaseChunker ABC
│   ├── fixed.py              # Fixed character windows
│   ├── recursive.py          # Paragraph/sentence/word boundaries (default)
│   ├── sentence.py           # Strict sentence integrity via spaCy
│   ├── structured.py         # Markdown headers / HTML blocks
│   └── semantic.py           # Embedding similarity boundaries (async)
├── embedding_providers/
│   ├── base.py               # EmbeddingProvider ABC
│   ├── openai_provider.py    # text-embedding-3-small / 3-large
│   ├── bedrock_provider.py   # Titan / Cohere via AWS Bedrock
│   └── local_provider.py     # all-MiniLM-L6-v2 (no API cost)
└── tests/
```

## Quickstart

### Prerequisites

- Python 3.11+
- Docker (for local OpenSearch + LocalStack)

### Setup

```bash
# Clone and enter project
git clone <repo>
cd rag-ingestion-pipeline

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e ".[dev]"

# Install spaCy language model (required for SentenceChunker)
python -m spacy download en_core_web_sm

# Copy and configure environment
cp .env.example .env
```

### Local development

```bash
# Start OpenSearch + LocalStack (SQS)
docker-compose up -d

# Run the API
uvicorn app:app --reload
```

### Run tests

```bash
pytest tests/ -v
```

## Configuration

All config is via environment variables (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_PROVIDER` | `local` | `openai` \| `bedrock` \| `local` |
| `CHUNKER` | `recursive` | `fixed` \| `recursive` \| `sentence` \| `structured` \| `semantic` |
| `OPENAI_API_KEY` | — | Required when `EMBEDDING_PROVIDER=openai` |
| `AWS_REGION` | `us-east-1` | Required when `EMBEDDING_PROVIDER=bedrock` |
| `OPENSEARCH_URL` | `http://localhost:9200` | OpenSearch endpoint |
| `OPENSEARCH_INDEX` | derived from provider | Override index name |
| `QUEUE_TYPE` | `local` | `sqs` \| `local` |
| `SQS_QUEUE_URL` | — | Required when `QUEUE_TYPE=sqs` |

**One provider per deployment.** Switching providers requires re-ingesting the corpus (vector spaces are model-specific).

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

```
POST /ingest
    Body: multipart/form-data with file
    Returns: 202 { "job_id": "..." }

GET /ingest/{job_id}
    Returns: { "status": "queued|processing|complete|failed", "detail": "..." }

GET /health
    Returns: { "opensearch": "ok|error", "embedding_provider": "ok|error" }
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
