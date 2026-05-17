"""Retrieval strategies: dense kNN, hybrid (dense + BM25 RRF).

Adding a new strategy:
1. Subclass `Retriever` in a new module under this package.
2. Implement `async search(query, k) -> list[SearchResult]`.
3. Add a literal to `RetrievalMode` in config.py.
4. Add a dispatch branch to `build_retriever` below.
"""
from __future__ import annotations

from rag_pipeline.config import RetrievalMode
from rag_pipeline.embedding_providers.base import EmbeddingProvider
from rag_pipeline.retrievers.base import Retriever
from rag_pipeline.retrievers.dense import DenseRetriever
from rag_pipeline.retrievers.hybrid import HybridRetriever
from rag_pipeline.vector_store import VectorStore

__all__ = ["Retriever", "DenseRetriever", "HybridRetriever", "build_retriever"]


def build_retriever(
    mode: RetrievalMode,
    embedding_provider: EmbeddingProvider,
    vector_store: VectorStore,
) -> Retriever:
    """Construct the configured retriever."""
    if mode == "dense":
        return DenseRetriever(embedding_provider, vector_store)
    if mode == "hybrid":
        return HybridRetriever(embedding_provider, vector_store)
    raise ValueError(f"Unknown retrieval_mode: {mode!r}")
