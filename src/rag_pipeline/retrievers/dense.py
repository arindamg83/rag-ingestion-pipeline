"""Dense (embedding-only) retriever.

Embeds the query with the configured embedding provider and runs k-NN search
against the OpenSearch index. The default RAG strategy and the historical
baseline for the eval suite.
"""
from __future__ import annotations

import asyncio

from rag_pipeline.embedding_providers.base import EmbeddingProvider
from rag_pipeline.retrievers.base import Retriever
from rag_pipeline.vector_store import SearchResult, VectorStore


class DenseRetriever(Retriever):
    """k-NN retrieval over query embeddings."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    async def search(self, query: str, k: int) -> list[SearchResult]:
        # embedding_provider.embed is synchronous — wrap in to_thread to keep
        # the event loop free for concurrent requests.
        embedding = await asyncio.to_thread(
            lambda: self._embedding_provider.embed([query])[0]
        )
        return await self._vector_store.search(embedding, k=k)
