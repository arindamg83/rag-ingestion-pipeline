"""RAG tool for calling the /query endpoint via HTTP."""

import httpx
from typing import TypedDict


class RAGResponse(TypedDict):
    """Response schema from /query endpoint."""
    answer: str
    sources: list[dict]
    model: str


class RAGTool:
    """Wrapper for calling the RAG /query endpoint via HTTP.

    Agents use this tool to retrieve information from the RAG system.
    Keeps agents decoupled from the core RAG implementation.
    """

    def __init__(self, base_url: str = "http://localhost:8000"):
        """Initialize RAG tool.

        Args:
            base_url: Base URL of the RAG API (default: localhost:8000)
        """
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=30.0)

    async def query(
        self,
        question: str,
        k: int = 5,
        max_tokens: int = 1024
    ) -> RAGResponse:
        """Call the /query endpoint to retrieve information.

        Args:
            question: User's question
            k: Number of chunks to retrieve (1-20, default=5)
            max_tokens: Max tokens for LLM response (default=1024)

        Returns:
            RAGResponse with answer, sources, and model

        Raises:
            httpx.HTTPError: If the request fails
            ValueError: If response format is invalid
        """
        response = await self.client.post(
            f"{self.base_url}/query",
            json={"query": question, "k": k, "max_tokens": max_tokens}
        )
        response.raise_for_status()

        data = response.json()
        return RAGResponse(
            answer=data["answer"],
            sources=data["sources"],
            model=data["model"]
        )

    def close(self):
        """Close the HTTP client."""
        self.client.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, *args):
        """Context manager exit - closes client."""
        self.close()
