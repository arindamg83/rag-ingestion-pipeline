# syntax=docker/dockerfile:1.6
#
# Multi-stage build for the RAG ingestion pipeline.
#   builder  — installs Python deps + spaCy model into a venv
#   runtime  — slim image that only carries the venv and app code
#
# Local model weights (sentence-transformers all-MiniLM-L6-v2, ~80MB) are
# downloaded lazily on first /ingest call — not baked in, so the image stays
# small and the same image works for any embedding_provider config.

# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — builder
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Build deps for any wheels that need compiling (numpy, sentence-transformers, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
    && rm -rf /var/lib/apt/lists/*

# Create the venv in a fixed location so we can copy it to the runtime stage
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build

# Install dependencies first for layer caching — only re-runs when pyproject changes
COPY pyproject.toml requirements.txt ./
# Install CPU-only torch BEFORE the rest so sentence-transformers picks it up
# instead of pulling 2.8GB of nvidia/CUDA packages we'll never use.
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r requirements.txt

# spaCy model is required by SentenceChunker — bake it in (tiny, ~12MB)
RUN python -m spacy download en_core_web_sm

# Now copy source and install the package itself
COPY app.py config.py cost_estimation.py pipeline.py queue_.py rag.py vector_store.py ./
COPY chunkers ./chunkers
COPY embedding_providers ./embedding_providers
COPY llm_providers ./llm_providers
COPY loaders ./loaders
RUN pip install --no-deps -e .

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — runtime
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    # OpenSearch service name in docker-compose network. Override at deploy time.
    OPENSEARCH_URL=http://opensearch:9200

# curl is used by the healthcheck; libgomp is required by sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user — least-privilege runtime
RUN useradd --create-home --shell /bin/bash --uid 1000 app

# Pull the prebuilt venv (with spaCy model) and the editable package shim
COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=app:app app.py config.py cost_estimation.py pipeline.py queue_.py rag.py vector_store.py ./
COPY --chown=app:app chunkers ./chunkers
COPY --chown=app:app embedding_providers ./embedding_providers
COPY --chown=app:app llm_providers ./llm_providers
COPY --chown=app:app loaders ./loaders

USER app

EXPOSE 8000

# Healthcheck hits /health so docker-compose can sequence dependencies cleanly
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
