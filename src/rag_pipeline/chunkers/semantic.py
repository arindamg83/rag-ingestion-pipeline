"""Semantic chunking using embedding similarity.

Groups sentences by topical coherence rather than character count. Embeds every
sentence, computes cosine similarity between adjacent sentences, and inserts a
chunk boundary wherever similarity drops below a threshold — indicating a topic
shift.

This produces the most semantically coherent chunks but is the most expensive
strategy: it requires one embedding API call per document during ingestion
(not just at query time). Reserve for use cases where retrieval quality
justifies the added latency and cost, or for offline A/B evaluation (Phase 5).

Interface difference from other chunkers:
    SemanticChunker is I/O-bound and must be called with ``await achunk(text)``.
    Calling the sync ``chunk()`` raises NotImplementedError.

Requires numpy:
    pip install numpy
"""

import asyncio
import logging
import re

import numpy as np

from rag_pipeline.embedding_costs import log_cost_estimate
from rag_pipeline.embedding_providers.base import EmbeddingProvider

from .base import BaseChunker
from .recursive import RecursiveChunker

logger = logging.getLogger(__name__)

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")

# OpenAI embeddings cap inputs per request at 2048. 1000 leaves headroom and
# stays well under per-request token limits for typical sentence lengths.
# Tune up only if your provider has a higher input ceiling.
_SENTENCE_EMBED_BATCH = 1000


class SemanticChunker(BaseChunker):
    """Groups sentences by topic coherence using embedding cosine similarity."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        similarity_threshold: float = 0.75,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1000,
    ) -> None:
        """
        Args:
            provider: Embedding provider used to vectorize each sentence.
                Must be the same provider configured for the deployment index.
            similarity_threshold: Cosine similarity below which a chunk boundary
                is inserted. Lower values produce fewer, larger chunks; higher
                values produce more, tighter topic splits. Tune via evals.
            min_chunk_size: Chunks shorter than this (chars) are merged into
                the next chunk to avoid embedding near-empty vectors.
            max_chunk_size: Chunks exceeding this are sub-split using
                RecursiveChunker to stay within embedding model token limits.
        """
        self._provider = provider
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self._fallback = RecursiveChunker(chunk_size=max_chunk_size, chunk_overlap=50)

    def chunk(self, text: str) -> list[str]:
        """Not supported — SemanticChunker requires an embedding API call.

        Raises:
            NotImplementedError: Always. Use ``await achunk(text)`` instead.
        """
        raise NotImplementedError(
            "SemanticChunker is async. Use: chunks = await chunker.achunk(text)"
        )

    async def achunk(self, text: str) -> list[str]:
        """Split text into topically coherent chunks using embedding similarity.

        Embeds all sentences in a single batched API call, then inserts boundaries
        where adjacent sentence similarity drops below ``similarity_threshold``.

        Args:
            text: Raw input text.

        Returns:
            List of semantically coherent text chunks. Empty list if text is empty.
        """
        if not text:
            return []

        sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(text) if s.strip()]

        if len(sentences) == 1:
            return sentences

        # Log cost estimate before embedding
        log_cost_estimate(
            sentences, self._provider.provider_name, operation="semantic chunking (sentence embedding)"
        )

        embeddings: list[list[float]] = []
        for start in range(0, len(sentences), _SENTENCE_EMBED_BATCH):
            batch = sentences[start : start + _SENTENCE_EMBED_BATCH]
            batch_vecs = await asyncio.to_thread(self._provider.embed, batch)
            embeddings.extend(batch_vecs)

        vectors = np.array(embeddings, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normalized = vectors / np.maximum(norms, 1e-10)

        # Cosine similarity between each adjacent pair of sentence vectors
        similarities: np.ndarray = np.sum(normalized[:-1] * normalized[1:], axis=1)

        # Boundary = position where topic shifts (similarity drops below threshold)
        breakpoints: list[int] = [
            i + 1
            for i, sim in enumerate(similarities)
            if sim < self.similarity_threshold
        ]

        boundaries = [0] + breakpoints + [len(sentences)]
        raw_chunks: list[str] = [
            " ".join(sentences[start:end])
            for start, end in zip(boundaries[:-1], boundaries[1:])
        ]

        # Merge chunks that are too short (avoids embedding near-empty vectors)
        merged: list[str] = []
        for raw in raw_chunks:
            if merged and len(merged[-1]) < self.min_chunk_size:
                merged[-1] = merged[-1] + " " + raw
            else:
                merged.append(raw)

        # Sub-split chunks that exceed the embedding model's token window
        final: list[str] = []
        for chunk in merged:
            if len(chunk) > self.max_chunk_size:
                final.extend(self._fallback.chunk(chunk))
            elif chunk:
                final.append(chunk)

        return final
