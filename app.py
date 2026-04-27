"""FastAPI application — ingestion endpoints and health check.

Routes:
    POST /ingest                 Accept a file, enqueue for processing, return 202 + job_id.
    GET  /ingest/{job_id}        Poll ingestion job status.
    GET  /health                 Check OpenSearch connectivity.

The app is constructed via create_app() so dependencies (queue, store) can be
injected in tests without touching global state.
"""

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from config import ChunkerType, Settings, settings as default_settings
from queue_ import LocalQueue
from vector_store import VectorStore


def _build_chunker(chunker_type: ChunkerType, provider: Any) -> Any:
    """Instantiate the correct chunker based on config.

    Args:
        chunker_type: One of the ``ChunkerType`` literals from config.
        provider: An ``EmbeddingProvider`` instance — required by
            ``SemanticChunker``; ignored by all other chunker types.

    Raises:
        ValueError: If ``chunker_type`` is not recognised.
    """
    if chunker_type == "fixed":
        from chunkers.fixed import FixedSizeChunker
        return FixedSizeChunker()
    if chunker_type == "recursive":
        from chunkers.recursive import RecursiveChunker
        return RecursiveChunker()
    if chunker_type == "sentence":
        from chunkers.sentence import SentenceChunker
        return SentenceChunker()
    if chunker_type == "structured":
        from chunkers.structured import StructuredChunker
        return StructuredChunker()
    if chunker_type == "semantic":
        from chunkers.semantic import SemanticChunker
        return SemanticChunker(provider=provider)
    raise ValueError(
        f"Unrecognised chunker type '{chunker_type}'. "
        f"Valid values are: fixed, recursive, sentence, structured, semantic."
    )


def create_app(
    queue: LocalQueue | None = None,
    store: VectorStore | None = None,
    app_settings: Settings | None = None,
) -> FastAPI:
    """Construct the FastAPI application with injected dependencies.

    In production, call create_app() with no arguments — it builds everything
    from environment config. In tests, pass mock queue/store instances.

    Args:
        queue: Job queue for ingestion. Built from config if not provided.
        store: VectorStore for health checks. Built from config if not provided.
        app_settings: Settings instance. Defaults to the module-level singleton.
    """
    cfg = app_settings or default_settings

    # Capture dependencies in closure so routes can access them.
    _queue = queue
    _store = store

    @asynccontextmanager
    async def lifespan(application: FastAPI):  # noqa: ARG001
        nonlocal _queue, _store
        if _store is None:
            from opensearchpy._async.client import AsyncOpenSearch
            from config import MODEL_DIMENSIONS
            client = AsyncOpenSearch(hosts=[cfg.opensearch_url])
            dims = MODEL_DIMENSIONS[cfg.embedding_model]
            _store = VectorStore(client=client, index_name=cfg.opensearch_index, dims=dims)
            await _store.ensure_index()
        if _queue is None:
            from embedding_providers.local_provider import LocalProvider
            provider = LocalProvider(
                model_name=cfg.embedding_model,
                expected_dimensions=MODEL_DIMENSIONS[cfg.embedding_model],
            )
            chunker = _build_chunker(cfg.chunker, provider)
            _queue = LocalQueue(store=_store, provider=provider, chunker=chunker, settings=cfg)
        yield

    app = FastAPI(title="RAG Ingestion Pipeline", lifespan=lifespan)

    @app.post("/ingest", status_code=202)
    async def ingest_document(file: UploadFile = File(...)) -> dict[str, Any]:
        """Accept a document and schedule it for ingestion.

        Returns:
            202 with ``{"job_id": "<uuid>"}`` for polling via GET /ingest/{job_id}.
        """
        content = await file.read()
        job_id = await _queue.enqueue(content, file.filename or "upload")
        return {"job_id": job_id}

    @app.get("/ingest/{job_id}")
    async def get_job_status(job_id: str) -> dict[str, Any]:
        """Poll the status of an ingestion job.

        Returns:
            Job state dict with ``status``, and on completion: ``chunk_count``,
            ``provider``, ``document_id``.

        Raises:
            404: If the job_id is not recognised.
        """
        result = await _queue.get_status(job_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return {
            "status": result.status,
            "document_id": result.document_id,
            "chunk_count": result.chunk_count,
            "provider": result.provider,
            "error": result.error,
        }

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Check connectivity to downstream dependencies.

        Always returns 200 — callers should inspect the body for component status.
        """
        os_ok = await _store.health()
        return {"opensearch": "ok" if os_ok else "error"}

    return app


# Module-level app instance for uvicorn: `uvicorn app:app`
app = create_app()
