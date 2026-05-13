"""Tests for FixedSizeChunker."""

import pytest

from rag_pipeline.chunkers.fixed import FixedSizeChunker


class TestFixedSizeChunker:
    """Tests for fixed-size character windows with overlap."""

    def test_empty_string_returns_empty_list(self) -> None:
        chunker = FixedSizeChunker(chunk_size=500, overlap=50)
        assert chunker.chunk("") == []

    def test_text_shorter_than_chunk_size_returns_single_chunk(self) -> None:
        text = "Short text."
        chunker = FixedSizeChunker(chunk_size=500, overlap=50)
        assert chunker.chunk(text) == [text]

    def test_1000_chars_produces_3_chunks(self) -> None:
        chunker = FixedSizeChunker(chunk_size=500, overlap=50)
        result = chunker.chunk("a" * 1000)
        assert len(result) == 3

    def test_overlap_content_matches_between_consecutive_chunks(self) -> None:
        chunker = FixedSizeChunker(chunk_size=500, overlap=50)
        result = chunker.chunk("abcdefghij" * 100)
        assert result[0][-50:] == result[1][:50]
        assert result[1][-50:] == result[2][:50]

    def test_last_chunk_contains_remaining_text(self) -> None:
        text = "x" * 1000
        chunker = FixedSizeChunker(chunk_size=500, overlap=50)
        result = chunker.chunk(text)
        assert result[-1] == text[900:]
        assert len(result[-1]) == 100

    def test_exact_chunk_size_produces_trailing_overlap_chunk(self) -> None:
        text = "b" * 500
        chunker = FixedSizeChunker(chunk_size=500, overlap=50)
        result = chunker.chunk(text)
        assert len(result) == 2
        assert result[0] == text
        assert result[1] == text[450:]

    def test_no_overlap_produces_clean_splits(self) -> None:
        chunker = FixedSizeChunker(chunk_size=500, overlap=0)
        result = chunker.chunk("c" * 1000)
        assert len(result) == 2
        assert len(result[0]) == 500
        assert len(result[1]) == 500


class TestFixedSizeChunkerValidation:
    """Tests for constructor validation."""

    def test_zero_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            FixedSizeChunker(chunk_size=0, overlap=0)

    def test_negative_overlap_raises(self) -> None:
        with pytest.raises(ValueError, match="overlap must be non-negative"):
            FixedSizeChunker(chunk_size=500, overlap=-1)

    def test_overlap_equal_to_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError, match="overlap.*must be less than chunk_size"):
            FixedSizeChunker(chunk_size=500, overlap=500)

    def test_overlap_greater_than_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError, match="overlap.*must be less than chunk_size"):
            FixedSizeChunker(chunk_size=100, overlap=200)
