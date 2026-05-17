"""Retriever abstraction: query string in, top-k SearchResults out.

The retriever encapsulates *how* to find relevant chunks for a query. The
RAGOrchestrator depends on this abstraction rather than on a vector store
directly, so swapping retrieval strategies (dense, hybrid, future rerank)
does not touch orchestration or generation code.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from rag_pipeline.vector_store import SearchResult


class Retriever(ABC):
    """Maps a natural-language query to ranked SearchResults."""

    @abstractmethod
    async def search(self, query: str, k: int) -> list[SearchResult]:
        """Return the top-k chunks most relevant to `query`."""
