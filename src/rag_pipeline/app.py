"""FastAPI application — ingestion, query, and agent endpoints.

Routes:
    POST /ingest                 Accept a file, enqueue for processing, return 202 + job_id.
    GET  /ingest/{job_id}        Poll ingestion job status.
    POST /query                  RAG query with retrieved context.
    POST /agent/query            Agentic query — picks an architecture (ReAct, etc.)
                                 and iterates over /query under the hood.
    GET  /health                 Check OpenSearch connectivity.

The app is constructed via create_app() so dependencies (queue, store) can be
injected in tests without touching global state.
"""

import json
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from rag_pipeline.agents.hierarchical import HierarchicalAgent
from rag_pipeline.agents.multi_agent import MultiAgentSystem
from rag_pipeline.agents.plan_and_execute import PlanExecuteAgent
from rag_pipeline.agents.react import ReActAgent
from rag_pipeline.config import ChunkerType, Settings, settings as default_settings
from rag_pipeline.queue import LocalQueue
from rag_pipeline.rag import RAGOrchestrator, RAGStreamPrelude
from rag_pipeline.retrievers import build_retriever
from rag_pipeline.vector_store import VectorStore


# Architectures available via /agent/query. Adding a new one is:
#   1. Implement it in agents/<name>.py with a `run(question) -> Result` method
#   2. Add the literal here
#   3. Wire it into the dispatch table in _run_agent below
AgentArchitecture = Literal["react", "plan_execute", "multi_agent", "hierarchical"]


class QueryRequest(BaseModel):
    """Request body for POST /query."""

    query: str = Field(..., min_length=1, description="User's question")
    k: int = Field(10, ge=1, le=20, description="Number of chunks to retrieve")
    max_tokens: int = Field(1024, ge=1, le=4096, description="Max tokens for LLM response")


class UsageResponse(BaseModel):
    """Token usage from the LLM call. Zero when no LLM call was made
    (e.g., when no documents matched the query).
    """

    tokens_input: int
    tokens_output: int
    model: str


class QueryResponse(BaseModel):
    """Response body for POST /query."""

    query: str
    answer: str
    sources: list[dict[str, Any]]
    model: str
    usage: UsageResponse


class AgentQueryRequest(BaseModel):
    """Request body for POST /agent/query."""

    question: str = Field(..., min_length=1, description="The question for the agent to answer.")
    architecture: AgentArchitecture = Field(
        "react",
        description="Which agent pattern to use. Default: ReAct (iterative reasoning).",
    )


class AgentRAGCall(BaseModel):
    """One /query invocation made by the agent. Surfaced for traceability."""

    query: str
    sources_count: int
    tokens_input: int
    tokens_output: int


class AgentQueryResponse(BaseModel):
    """Response body for POST /agent/query.

    Returns the answer plus per-run cost/latency metrics so callers can
    compare architectures directly.
    """

    question: str
    answer: str
    architecture: AgentArchitecture
    iterations: int
    rag_calls: list[AgentRAGCall]
    agent_tokens_input: int
    agent_tokens_output: int
    cost_usd: float
    latency_seconds: float


def _build_chat_model(cfg: Settings) -> BaseChatModel:
    """Construct a LangChain chat model from Settings.

    Mirrors `LLMProviderFactory.create()` (used by `/query`) but returns a
    LangChain `BaseChatModel` instead of our internal provider wrapper.
    Agents need the LangChain shape because they use `bind_tools()` and
    `with_structured_output()` — features that live on `BaseChatModel`, not
    on our `BaseLLMProvider` ABC.

    Auth is wired here, in ONE place, from `Settings` — agents are then
    provider-agnostic.

    Raises:
        ValueError: If `cfg.llm_provider` is unknown.
        NotImplementedError: If `cfg.llm_provider == "bedrock"`. Bedrock-via-
            LangChain needs the `langchain-aws` package, which is not yet a
            project dependency. Add it to pyproject.toml and add a ChatBedrock
            branch below to enable.
    """
    if cfg.llm_provider == "anthropic":
        return ChatAnthropic(model=cfg.llm_model, api_key=cfg.anthropic_api_key)
    if cfg.llm_provider == "openai":
        return ChatOpenAI(model=cfg.llm_model, api_key=cfg.openai_api_key)
    if cfg.llm_provider == "bedrock":
        raise NotImplementedError(
            "Bedrock chat models are not yet wired for agents. Add "
            "`langchain-aws` to pyproject.toml and a `ChatBedrock` branch in "
            "`_build_chat_model()` to enable."
        )
    raise ValueError(f"Unknown llm_provider: {cfg.llm_provider!r}")


async def _run_agent(
    question: str,
    architecture: AgentArchitecture,
    base_url: str,
    cfg: Settings,
):
    """Dispatch to the requested agent architecture.

    Builds the chat model inside this function (rather than in the route
    handler) so that tests can monkey-patch `_run_agent` and entirely
    bypass `_build_chat_model` — which would otherwise raise in any
    environment without a configured API key (e.g. CI without secrets).
    All four architectures receive an identically-configured chat model.
    """
    llm = _build_chat_model(cfg)
    model = cfg.llm_model
    if architecture == "react":
        agent = ReActAgent(llm=llm, model=model, base_url=base_url)
        return await agent.run(question)
    if architecture == "plan_execute":
        agent = PlanExecuteAgent(llm=llm, model=model, base_url=base_url)
        return await agent.run(question)
    if architecture == "multi_agent":
        agent = MultiAgentSystem(llm=llm, model=model, base_url=base_url)
        return await agent.run(question)
    if architecture == "hierarchical":
        agent = HierarchicalAgent(llm=llm, model=model, base_url=base_url)
        return await agent.run(question)
    raise ValueError(f"Unknown agent architecture: {architecture}")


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
        from rag_pipeline.chunkers.fixed import FixedSizeChunker
        return FixedSizeChunker()
    if chunker_type == "recursive":
        from rag_pipeline.chunkers.recursive import RecursiveChunker
        return RecursiveChunker()
    if chunker_type == "sentence":
        from rag_pipeline.chunkers.sentence import SentenceChunker
        return SentenceChunker()
    if chunker_type == "structured":
        from rag_pipeline.chunkers.structured import StructuredChunker
        return StructuredChunker()
    if chunker_type == "semantic":
        from rag_pipeline.chunkers.semantic import SemanticChunker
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
        queue: Job queue for ingestion. Built from rag_pipeline.config if not provided.
        store: VectorStore for health checks. Built from rag_pipeline.config if not provided.
        rag_orchestrator: RAG orchestrator for queries. Built from rag_pipeline.config if not provided.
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

        from rag_pipeline.config import MODEL_DIMENSIONS
        from rag_pipeline.embedding_providers import EmbeddingProviderFactory
        from rag_pipeline.llm_providers import LLMProviderFactory

        # Build embedding provider once — reused by queue (ingestion) and RAG (query).
        # Switching providers requires re-ingestion, so a single instance per app is correct.
        embedding_provider = EmbeddingProviderFactory.create(cfg) if (_queue is None or _rag is None) else None

        if _store is None:
            from opensearchpy._async.client import AsyncOpenSearch
            client = AsyncOpenSearch(hosts=[cfg.opensearch_url])
            dims = MODEL_DIMENSIONS[cfg.embedding_model]
            _store = VectorStore(client=client, index_name=cfg.opensearch_index, dims=dims)
            await _store.ensure_index()
        if _queue is None:
            chunker = _build_chunker(cfg.chunker, embedding_provider)
            _queue = LocalQueue(store=_store, provider=embedding_provider, chunker=chunker, settings=cfg)
        if _rag is None:
            llm_provider = LLMProviderFactory.create(cfg)
            retriever = build_retriever(
                cfg.retrieval_mode, embedding_provider, _store
            )
            _rag = RAGOrchestrator(retriever=retriever, llm_provider=llm_provider)
        yield

    app = FastAPI(title="RAG Ingestion Pipeline", lifespan=lifespan)

    # Phoenix OTel — wired at construction time, NOT in lifespan. FastAPI
    # finalizes its middleware stack on first request, so instrument_app()
    # must run before any request handling (lifespan startup is too late
    # for middleware insertion in some FastAPI versions). Three layers so
    # one /agent/query run renders as a single trace:
    #   1. register(auto_instrument=True) hooks OpenAI/Anthropic/Bedrock
    #      SDKs via the openinference packages.
    #   2. FastAPIInstrumentor creates the per-request root span — every
    #      SDK call beneath it nests under this span.
    #   3. HTTPXClientInstrumentor propagates trace context across the
    #      agent → /query HTTP hop so child spans nest.
    # Soft-fail covers Phoenix-the-service being unreachable.
    try:
        import os
        from phoenix.otel import register
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

        register(
            project_name="rag-pipeline",
            endpoint=os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317"),
            auto_instrument=True,
        )
        FastAPIInstrumentor.instrument_app(app)
        HTTPXClientInstrumentor().instrument()
    except Exception as e:  # noqa: BLE001 — soft-fail intentional
        import warnings
        warnings.warn(f"Phoenix unreachable ({e}); continuing without tracing", stacklevel=2)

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
            usage=UsageResponse(
                tokens_input=result.usage.tokens_input,
                tokens_output=result.usage.tokens_output,
                model=result.usage.model,
            ),
        )

    @app.get("/query/stream")
    async def query_stream(
        query: str = Query(..., min_length=1, description="User's question"),
        k: int = Query(10, ge=1, le=20, description="Number of chunks to retrieve"),
        max_tokens: int = Query(1024, ge=1, le=4096, description="Max tokens for LLM response"),
    ) -> StreamingResponse:
        """Stream a RAG query response using Server-Sent Events.

        Emits three event types:
            - ``sources``: JSON array of retrieved chunks (sent first)
            - ``content``: ``{"text": "..."}`` per LLM token chunk
            - ``done``: ``{"model": "..."}`` final event
            - ``error``: ``{"error": "..."}`` on failure (terminates stream)

        Validation matches POST /query — same Pydantic constraints.
        """

        async def event_generator():
            """Serialise RAGOrchestrator.stream() output as SSE."""
            try:
                async for item in _rag.stream(query=query, k=k, max_tokens=max_tokens):
                    if isinstance(item, RAGStreamPrelude):
                        sources_data = [
                            {
                                "text": s.text,
                                "score": s.score,
                                "metadata": s.metadata,
                                "chunk_id": s.chunk_id,
                            }
                            for s in item.sources
                        ]
                        yield f"event: sources\ndata: {json.dumps(sources_data)}\n\n"
                        # Capture model for the done event below.
                        model_name = item.model
                    else:
                        # Content chunk
                        yield f'event: content\ndata: {json.dumps({"text": item})}\n\n'

                yield f'event: done\ndata: {json.dumps({"model": model_name})}\n\n'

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

    @app.post("/agent/query")
    async def agent_query(
        request: AgentQueryRequest,
        architecture: AgentArchitecture | None = Query(
            None,
            description=(
                "Architecture override via query string. If provided, takes "
                "precedence over `request.architecture`. Supports the curl/docs "
                "convention `?architecture=...`."
            ),
        ),
    ) -> AgentQueryResponse:
        """Run an agent over the knowledge base.

        Each architecture iterates over the standard /query endpoint via HTTP
        (the production service boundary). Cost/latency metrics in the response
        come from the agent's run; use them to compare architectures.

        Architecture can be specified two ways (query param wins when both are
        present): `?architecture=plan_execute` OR `{"architecture": "plan_execute"}`
        in the JSON body. Body-only style is what the eval harness uses; query-
        string style matches the curl examples in CLAUDE.md and the notebooks.

        Args:
            request: Agent question (and optional architecture in body).
            architecture: Optional architecture override from query string.

        Returns:
            Answer plus per-run cost/iteration/latency metrics.

        Raises:
            400: If the question is invalid.
            500: If the agent run fails.
        """
        # Resolve architecture: query param wins, body falls through.
        arch: AgentArchitecture = architecture if architecture is not None else request.architecture
        try:
            result = await _run_agent(
                question=request.question,
                architecture=arch,
                base_url=cfg.agent_rag_url,
                cfg=cfg,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Agent run failed: {str(e)}",
            ) from e

        return AgentQueryResponse(
            question=request.question,
            answer=result.answer,
            architecture=arch,
            iterations=result.iterations,
            rag_calls=[
                AgentRAGCall(
                    query=c.query,
                    sources_count=c.sources_count,
                    tokens_input=c.tokens_input,
                    tokens_output=c.tokens_output,
                )
                for c in result.rag_calls
            ],
            agent_tokens_input=result.agent_usage.tokens_input,
            agent_tokens_output=result.agent_usage.tokens_output,
            cost_usd=result.cost_usd,
            latency_seconds=result.latency_seconds,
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
