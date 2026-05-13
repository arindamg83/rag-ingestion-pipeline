"""Tests for RecursiveChunker."""

from rag_pipeline.chunkers.recursive import RecursiveChunker


class TestRecursiveChunker:
    """Tests that recursive splitting respects natural text boundaries."""

    def test_empty_string_returns_empty_list(self) -> None:
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        assert chunker.chunk("") == []

    def test_short_text_returns_single_chunk(self) -> None:
        text = "This is a short sentence."
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        result = chunker.chunk(text)
        assert result == [text]

    def test_splits_on_paragraph_boundary_before_sentence(self) -> None:
        """Paragraph breaks should be preferred over mid-sentence splits."""
        para1 = "First paragraph with enough content to matter. " * 5
        para2 = "Second paragraph with different content. " * 5
        text = para1 + "\n\n" + para2
        chunker = RecursiveChunker(chunk_size=len(para1) + 10, chunk_overlap=0)
        result = chunker.chunk(text)
        # Each paragraph should be its own chunk (not split mid-sentence)
        assert any(para1.strip() in chunk for chunk in result)

    def test_no_chunk_exceeds_chunk_size(self) -> None:
        text = "word " * 500  # 2500 chars
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        result = chunker.chunk(text)
        assert all(len(chunk) <= 200 for chunk in result)

    def test_overlap_produces_repeated_content(self) -> None:
        text = "sentence one. sentence two. sentence three. " * 20
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=30)
        result = chunker.chunk(text)
        assert len(result) > 1
        # Adjacent chunks should share some content due to overlap
        assert result[0][-10:] in result[1] or result[1][:10] in result[0]

    def test_custom_separators_are_respected(self) -> None:
        """Custom separators must be used; no chunk should exceed chunk_size."""
        text = "part1|part2|part3|part4|part5"
        chunker = RecursiveChunker(chunk_size=10, chunk_overlap=0, separators=["|", ""])
        result = chunker.chunk(text)
        assert len(result) > 1
        assert all(len(chunk) <= 10 for chunk in result)

    def test_produces_multiple_chunks_for_long_text(self) -> None:
        text = "This is a sentence. " * 100  # ~2000 chars
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        result = chunker.chunk(text)
        assert len(result) > 1
