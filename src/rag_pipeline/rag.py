"""RAG orchestrator: query → embed → search → generate.

Coordinates the retrieval augmented generation flow:
1. Embed the user's query using the embedding provider
2. Search the vector store for relevant chunks
3. Format chunks as context for the LLM
4. Generate a response using the LLM provider
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass

from rag_pipeline.config import RetrievalMode
from rag_pipeline.embedding_providers.base import EmbeddingProvider
from rag_pipeline.llm_providers.base import BaseLLMProvider, LLMUsage
from rag_pipeline.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)

NO_RESULTS_MESSAGE = "No relevant documents found in the knowledge base."


@dataclass
class RAGResponse:
    """Response from a RAG query.

    Args:
        query: The original user query.
        answer: The LLM-generated response.
        sources: The chunks used as context, with scores.
        model: The LLM model used for generation.
        usage: Token usage from the LLM call. Zero tokens when no LLM call
            was made (e.g., when no search results matched).
    """

    query: str
    answer: str
    sources: list[SearchResult]
    model: str
    usage: LLMUsage


@dataclass
class RAGStreamPrelude:
    """Initial event from a streaming RAG query, sent before the first content chunk.

    Carries the retrieved sources so the client can render attribution while the
    LLM is still streaming. Yielded once, before any text chunks.
    """

    sources: list[SearchResult]
    model: str


class RAGOrchestrator:
    """Orchestrates retrieval augmented generation.

    Coordinates embedding provider, vector store, and LLM provider to answer
    queries using retrieved document chunks as context.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        llm_provider: BaseLLMProvider,
        retrieval_mode: RetrievalMode = "dense",
    ):
        """Initialize RAG orchestrator.

        Args:
            embedding_provider: Provider for embedding queries.
            vector_store: Vector store for similarity search.
            llm_provider: LLM provider for generating responses.
            retrieval_mode: ``"dense"`` (kNN only) or ``"hybrid"`` (kNN + BM25
                fused with RRF). See ``Settings.retrieval_mode``.
        """
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._llm_provider = llm_provider
        self._retrieval_mode = retrieval_mode

    async def query(
        self,
        query: str,
        k: int = 10,
        max_tokens: int = 1024,
    ) -> RAGResponse:
        """Answer a query using retrieval augmented generation.

        Args:
            query: User's question.
            k: Number of chunks to retrieve. Defaults to 5.
            max_tokens: Maximum tokens for LLM response. Defaults to 1024.

        Returns:
            RAGResponse with answer and source chunks.

        Raises:
            ValueError: If query is empty or k is invalid.
            RuntimeError: If embedding, search, or generation fails.
        """
        self._validate(query, k)

        search_results = await self._retrieve(query, k)

        if not search_results:
            logger.info("RAG query returned no results: query=%r", query[:80])
            return RAGResponse(
                query=query,
                answer=NO_RESULTS_MESSAGE,
                sources=[],
                model=self._llm_provider.model,
                usage=LLMUsage(
                    tokens_input=0,
                    tokens_output=0,
                    model=self._llm_provider.model,
                ),
            )

        prompt = self._build_prompt(query, self._format_context(search_results))

        try:
            # Wrap sync call in to_thread so it does not block the event loop.
            answer, usage = await asyncio.to_thread(
                self._llm_provider.generate_with_usage, prompt, max_tokens
            )
        except Exception as e:
            raise RuntimeError(f"Failed to generate LLM response: {e}") from e

        logger.info(
            "RAG query complete: chunks=%d, model=%s, tokens=%d/%d, query=%r",
            len(search_results),
            self._llm_provider.model,
            usage.tokens_input,
            usage.tokens_output,
            query[:80],
        )

        return RAGResponse(
            query=query,
            answer=answer,
            sources=search_results,
            model=self._llm_provider.model,
            usage=usage,
        )

    async def stream(
        self,
        query: str,
        k: int = 10,
        max_tokens: int = 1024,
    ) -> AsyncIterator[RAGStreamPrelude | str]:
        """Stream a RAG response.

        Yields a single ``RAGStreamPrelude`` (sources + model) followed by zero
        or more ``str`` content chunks. Callers serialise these into whatever
        transport format they need (SSE, websocket, etc.).

        If no documents match, yields the prelude with empty sources and a
        single content chunk containing ``NO_RESULTS_MESSAGE``.

        Args:
            query: User's question.
            k: Number of chunks to retrieve.
            max_tokens: Maximum tokens for LLM response.

        Raises:
            ValueError: If query is empty or k is invalid.
            RuntimeError: If embedding, search, or generation fails.
        """
        self._validate(query, k)

        search_results = await self._retrieve(query, k)

        yield RAGStreamPrelude(sources=search_results, model=self._llm_provider.model)

        if not search_results:
            yield NO_RESULTS_MESSAGE
            return

        prompt = self._build_prompt(query, self._format_context(search_results))

        try:
            async for chunk in self._llm_provider.stream(prompt, max_tokens=max_tokens):
                yield chunk
        except Exception as e:
            raise RuntimeError(f"Failed to stream LLM response: {e}") from e

    @staticmethod
    def _validate(query: str, k: int) -> None:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")

    async def _retrieve(self, query: str, k: int) -> list[SearchResult]:
        """Embed the query and search the vector store. Common to query/stream."""
        try:
            query_embedding = await asyncio.to_thread(
                lambda: self._embedding_provider.embed([query])[0]
            )
        except Exception as e:
            raise RuntimeError(f"Failed to embed query: {e}") from e

        try:
            if self._retrieval_mode == "hybrid":
                return await self._vector_store.search_hybrid(
                    query_text=query, query_embedding=query_embedding, k=k
                )
            return await self._vector_store.search(query_embedding, k=k)
        except Exception as e:
            raise RuntimeError(f"Failed to search vector store: {e}") from e

    def _format_context(self, results: list[SearchResult]) -> str:
        """Format search results into context string for LLM."""
        parts = []
        for i, result in enumerate(results, 1):
            metadata_str = ", ".join(f"{k}={v}" for k, v in result.metadata.items())
            parts.append(
                f"[{i}] {result.text}\n    Source: {metadata_str} (score: {result.score:.3f})"
            )
        return "\n\n".join(parts)

    def _build_prompt(self, query: str, context: str) -> str:
        """Build the prompt for the LLM."""
        return f"""Answer the following question using only the context provided below.
If the context doesn't contain enough information to answer the question, say so clearly.
Cite the source numbers [1], [2], etc. when referencing specific information.

Context:
{context}

Question: {query}

Answer:"""
