"""Tests for SemanticChunker."""

import math
from unittest.mock import MagicMock

import pytest

from rag_pipeline.chunkers.semantic import SemanticChunker
from rag_pipeline.embedding_providers.base import EmbeddingProvider


def _make_provider(vectors: list[list[float]]) -> EmbeddingProvider:
    """Return a mock EmbeddingProvider that returns the given vectors in order."""
    provider = MagicMock(spec=EmbeddingProvider)
    provider.embed.return_value = vectors
    return provider


def _unit_vector(angle_deg: float, dims: int = 4) -> list[float]:
    """Return a unit vector pointing in the given direction (first two dims only)."""
    angle = math.radians(angle_deg)
    v = [math.cos(angle), math.sin(angle)] + [0.0] * (dims - 2)
    return v


class TestSemanticChunker:
    """Tests for embedding-similarity-based topic boundary detection."""

    @pytest.mark.asyncio
    async def test_empty_string_returns_empty_list(self) -> None:
        provider = _make_provider([])
        chunker = SemanticChunker(provider=provider)
        result = await chunker.achunk("")
        assert result == []
        provider.embed.assert_not_called()

    @pytest.mark.asyncio
    async def test_single_sentence_returns_one_chunk(self) -> None:
        provider = _make_provider([[1.0, 0.0, 0.0, 0.0]])
        chunker = SemanticChunker(provider=provider, min_chunk_size=0)
        result = await chunker.achunk("Only one sentence here.")
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_high_similarity_produces_single_chunk(self) -> None:
        """Sentences pointing in nearly the same direction should stay together."""
        # All vectors pointing in the same direction → similarity ~1.0
        vectors = [_unit_vector(0) for _ in range(4)]
        provider = _make_provider(vectors)
        chunker = SemanticChunker(
            provider=provider, similarity_threshold=0.5, min_chunk_size=0
        )
        text = "Cats are mammals. Cats have fur. Cats purr. Cats hunt mice."
        result = await chunker.achunk(text)
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_low_similarity_produces_multiple_chunks(self) -> None:
        """Sentences pointing in opposite directions should split into separate chunks."""
        # Alternating orthogonal vectors → similarity ~0.0 between adjacent sentences
        vectors = [
            _unit_vector(0),    # sentence 1 → topic A
            _unit_vector(90),   # sentence 2 → topic B (orthogonal)
            _unit_vector(0),    # sentence 3 → topic A
            _unit_vector(90),   # sentence 4 → topic B
        ]
        provider = _make_provider(vectors)
        chunker = SemanticChunker(
            provider=provider, similarity_threshold=0.8, min_chunk_size=0
        )
        text = "Cats are mammals. The economy grew last quarter. Cats have whiskers. Inflation rose sharply."
        result = await chunker.achunk(text)
        assert len(result) > 1

    @pytest.mark.asyncio
    async def test_sync_chunk_raises_not_implemented(self) -> None:
        provider = _make_provider([])
        chunker = SemanticChunker(provider=provider)
        with pytest.raises(NotImplementedError, match="async"):
            chunker.chunk("some text")

    @pytest.mark.asyncio
    async def test_oversized_chunk_is_sub_split(self) -> None:
        """A chunk exceeding max_chunk_size must be further split by RecursiveChunker."""
        long_sentence = "word " * 100  # 500 chars
        text = f"{long_sentence}. {long_sentence}."
        # Make all sentences very similar so they'd merge — then max_chunk_size splits them
        vectors = [_unit_vector(0)] * 2
        provider = _make_provider(vectors)
        chunker = SemanticChunker(
            provider=provider,
            similarity_threshold=0.0,  # never split on similarity
            min_chunk_size=0,
            max_chunk_size=200,
        )
        result = await chunker.achunk(text)
        assert all(len(chunk) <= 200 for chunk in result)

    @pytest.mark.asyncio
    async def test_embed_called_once_with_all_sentences(self) -> None:
        """Provider.embed must be called once per document, not once per sentence."""
        vectors = [_unit_vector(i * 10) for i in range(3)]
        provider = _make_provider(vectors)
        chunker = SemanticChunker(provider=provider, min_chunk_size=0)
        await chunker.achunk("First sentence. Second sentence. Third sentence.")
        provider.embed.assert_called_once()
        assert len(provider.embed.call_args[0][0]) == 3
