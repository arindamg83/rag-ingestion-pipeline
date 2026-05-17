"""Hybrid retriever: dense + BM25 fused with Reciprocal Rank Fusion.

Targets the failure pattern where dense embeddings retrieve topically-
adjacent-but-wrong chunks (e.g. "steerable antenna" content for a question
about "landing radar antenna position"). BM25 prefers exact lexical
matches; RRF combines the two without needing to normalize incompatible
score scales (cosine similarity vs BM25 raw score).

Per the v1.3 eval study, hybrid is a wash on small corpora (~1k chunks)
because BM25's TF-IDF statistics are unstable when most chunks share the
question's keywords. It pays off at production scale (10k+ chunks).
"""
from __future__ import annotations

import asyncio

from rag_pipeline.embedding_providers.base import EmbeddingProvider
from rag_pipeline.retrievers.base import Retriever
from rag_pipeline.vector_store import SearchResult, VectorStore

# Standard RRF k constant — dampens the influence of low-ranked hits. The
# v1.3-tuned experiment showed equal-weight (1:1) RRF beat down-weighted
# BM25 (0.7:0.3) at the Apollo 11 scale, so we use the canonical formula.
_RRF_K = 60


class HybridRetriever(Retriever):
    """Dense kNN + BM25 fused with Reciprocal Rank Fusion."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    async def search(self, query: str, k: int) -> list[SearchResult]:
        embedding = await asyncio.to_thread(
            lambda: self._embedding_provider.embed([query])[0]
        )

        # Oversample from each side so RRF has signal to fuse. Capped at a
        # floor of 20 so very small k still gives BM25 enough room to surface
        # an exact-match chunk that dense ranked low.
        candidate_size = max(2 * k, 20)

        dense_results, bm25_results = await asyncio.gather(
            self._vector_store.search(embedding, k=candidate_size),
            self._vector_store.search_bm25(query, k=candidate_size),
        )

        return _rrf_fuse(dense_results, bm25_results, k=k)


def _rrf_fuse(
    a: list[SearchResult],
    b: list[SearchResult],
    k: int,
) -> list[SearchResult]:
    """Reciprocal Rank Fusion of two result lists.

    Score = sum over input lists of 1/(_RRF_K + rank). Returns top-k by
    fused score. Each result's `score` field is replaced by the fused score
    so downstream consumers see the fusion verdict, not the per-list scalar.
    """
    fused: dict[str, float] = {}
    by_id: dict[str, SearchResult] = {}
    for results in (a, b):
        for rank, r in enumerate(results):
            fused[r.chunk_id] = fused.get(r.chunk_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
            by_id.setdefault(r.chunk_id, r)

    ranked = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:k]
    return [
        SearchResult(
            chunk_id=by_id[cid].chunk_id,
            document_id=by_id[cid].document_id,
            text=by_id[cid].text,
            score=fused[cid],
            metadata=by_id[cid].metadata,
        )
        for cid in ranked
    ]
