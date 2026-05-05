"""FastAPI application — ingestion and query endpoints.

Routes:
    POST /ingest                 Accept a file, enqueue for processing, return 202 + job_id.
    GET  /ingest/{job_id}        Poll ingestion job status.
    POST /query                  RAG query with retrieved context.
    GET  /health                 Check OpenSearch connectivity.

The app is constructed via create_app() so dependencies (queue, store) can be
injected in tests without touching global state.
"""

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import ChunkerType, Settings, settings as default_settings
from queue_ import LocalQueue
from rag import RAGOrchestrator
from vector_store import VectorStore


class QueryRequest(BaseModel):
    """Request body for POST /query."""

    query: str = Field(..., min_length=1, description="User's question")
    k: int = Field(5, ge=1, le=20, description="Number of chunks to retrieve")
    max_tokens: int = Field(1024, ge=1, le=4096, description="Max tokens for LLM response")


class QueryResponse(BaseModel):
    """Response body for POST /query."""

    query: str
    answer: str
    sources: list[dict[str, Any]]
    model: str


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
    rag_orchestrator: RAGOrchestrator | None = None,
    app_settings: Settings | None = None,
) -> FastAPI:
    """Construct the FastAPI application with injected dependencies.

    In production, call create_app() with no arguments — it builds everything
    from environment config. In tests, pass mock queue/store instances.

    Args:
        queue: Job queue for ingestion. Built from config if not provided.
        store: VectorStore for health checks. Built from config if not provided.
        rag_orchestrator: RAG orchestrator for queries. Built from config if not provided.
        app_settings: Settings instance. Defaults to the module-level singleton.
    """
    cfg = app_settings or default_settings

    # Capture dependencies in closure so routes can access them.
    _queue = queue
    _store = store
    _rag = rag_orchestrator

    @asynccontextmanager
    async def lifespan(application: FastAPI):  # noqa: ARG001
        nonlocal _queue, _store, _rag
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
        if _rag is None:
            # Build RAG orchestrator with embedding provider and LLM provider
            from embedding_providers import EmbeddingProviderFactory
            from llm_providers.anthropic import AnthropicProvider

            embedding_provider = EmbeddingProviderFactory.create(cfg)
            llm_provider = AnthropicProvider(
                model=cfg.llm_model,
                api_key=cfg.anthropic_api_key,
            )
            _rag = RAGOrchestrator(
                embedding_provider=embedding_provider,
                vector_store=_store,
                llm_provider=llm_provider,
            )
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

    @app.post("/query")
    async def query(request: QueryRequest) -> QueryResponse:
        """Answer a query using retrieval augmented generation.

        Args:
            request: Query request with question and parameters.

        Returns:
            Query response with answer and source chunks.

        Raises:
            400: If query is invalid.
            500: If RAG pipeline fails.
        """
        try:
            result = await _rag.query(
                query=request.query,
                k=request.k,
                max_tokens=request.max_tokens,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"RAG query failed: {str(e)}",
            ) from e

        # Format sources for response
        sources = [
            {
                "text": source.text,
                "score": source.score,
                "metadata": source.metadata,
                "chunk_id": source.chunk_id,
            }
            for source in result.sources
        ]

        return QueryResponse(
            query=result.query,
            answer=result.answer,
            sources=sources,
            model=result.model,
        )

    @app.get("/query/stream")
    async def query_stream(
        query: str,
        k: int = 5,
        max_tokens: int = 1024,
    ) -> StreamingResponse:
        """Stream a RAG query response using Server-Sent Events.

        Args:
            query: User's question (query parameter).
            k: Number of chunks to retrieve (default: 5).
            max_tokens: Max tokens for LLM response (default: 1024).

        Returns:
            Streaming response with SSE format.

        Raises:
            400: If query is invalid.
            500: If RAG pipeline fails.
        """
        if not query or not query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        if k <= 0 or k > 20:
            raise HTTPException(status_code=400, detail="k must be between 1 and 20")

        if max_tokens <= 0 or max_tokens > 4096:
            raise HTTPException(
                status_code=400,
                detail="max_tokens must be between 1 and 4096",
            )

        async def event_generator():
            """Generate SSE events for streaming response."""
            try:
                # Step 1: Embed and search (same as non-streaming)
                query_embedding = _rag._embedding_provider.embed([query])[0]
                search_results = await _rag._vector_store.search(query_embedding, k=k)

                # Send sources event
                sources_data = [
                    {
                        "text": source.text,
                        "score": source.score,
                        "metadata": source.metadata,
                        "chunk_id": source.chunk_id,
                    }
                    for source in search_results
                ]
                yield f"event: sources\ndata: {json.dumps(sources_data)}\n\n"

                if not search_results:
                    yield 'event: content\ndata: {"text": "No relevant documents found in the knowledge base."}\n\n'
                    yield "event: done\ndata: {}\n\n"
                    return

                # Step 2: Stream LLM response
                context = _rag._format_context(search_results)
                prompt = _rag._build_prompt(query, context)

                async for chunk in _rag._llm_provider.stream(prompt, max_tokens=max_tokens):
                    yield f'event: content\ndata: {json.dumps({"text": chunk})}\n\n'

                # Send done event
                yield f'event: done\ndata: {json.dumps({"model": _rag._llm_provider.model})}\n\n'

            except ValueError as e:
                yield f'event: error\ndata: {json.dumps({"error": str(e)})}\n\n'
            except Exception as e:
                yield f'event: error\ndata: {json.dumps({"error": f"RAG query failed: {str(e)}"})}\n\n'

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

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
