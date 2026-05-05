"""RAG orchestrator: query → embed → search → generate.

Coordinates the retrieval augmented generation flow:
1. Embed the user's query using the embedding provider
2. Search the vector store for relevant chunks
3. Format chunks as context for the LLM
4. Generate a response using the LLM provider
"""

from dataclasses import dataclass

from embedding_providers.base import EmbeddingProvider
from llm_providers.base import BaseLLMProvider
from vector_store import SearchResult, VectorStore


@dataclass
class RAGResponse:
    """Response from a RAG query.

    Args:
        query: The original user query.
        answer: The LLM-generated response.
        sources: The chunks used as context, with scores.
        model: The LLM model used for generation.
    """

    query: str
    answer: str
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
    ):
        """Initialize RAG orchestrator.

        Args:
            embedding_provider: Provider for embedding queries.
            vector_store: Vector store for similarity search.
            llm_provider: LLM provider for generating responses.
        """
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._llm_provider = llm_provider

    async def query(
        self,
        query: str,
        k: int = 5,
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
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")

        # Step 1: Embed the query
        try:
            query_embedding = self._embedding_provider.embed([query])[0]
        except Exception as e:
            raise RuntimeError(f"Failed to embed query: {e}") from e

        # Step 2: Search for relevant chunks
        try:
            search_results = await self._vector_store.search(query_embedding, k=k)
        except Exception as e:
            raise RuntimeError(f"Failed to search vector store: {e}") from e

        # If no results found, return empty answer
        if not search_results:
            return RAGResponse(
                query=query,
                answer="No relevant documents found in the knowledge base.",
                sources=[],
                model=self._llm_provider.model,
            )

        # Step 3: Format context from search results
        context = self._format_context(search_results)

        # Step 4: Generate response using LLM
        prompt = self._build_prompt(query, context)

        try:
            answer = self._llm_provider.generate(prompt, max_tokens=max_tokens)
        except Exception as e:
            raise RuntimeError(f"Failed to generate LLM response: {e}") from e

        return RAGResponse(
            query=query,
            answer=answer,
            sources=search_results,
            model=self._llm_provider.model,
        )

    def _format_context(self, results: list[SearchResult]) -> str:
        """Format search results into context string for LLM.

        Args:
            results: Search results with text and metadata.

        Returns:
            Formatted context string with numbered chunks.
        """
        context_parts = []
        for i, result in enumerate(results, 1):
            # Include chunk text and metadata (filename, page, etc.)
            metadata_str = ", ".join(f"{k}={v}" for k, v in result.metadata.items())
            context_parts.append(
                f"[{i}] {result.text}\n    Source: {metadata_str} (score: {result.score:.3f})"
            )

        return "\n\n".join(context_parts)

    def _build_prompt(self, query: str, context: str) -> str:
        """Build the prompt for the LLM.

        Args:
            query: User's question.
            context: Formatted context from search results.

        Returns:
            Complete prompt for the LLM.
        """
        return f"""Answer the following question using only the context provided below.
If the context doesn't contain enough information to answer the question, say so clearly.
Cite the source numbers [1], [2], etc. when referencing specific information.

Context:
{context}

Question: {query}

Answer:"""
