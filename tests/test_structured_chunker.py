"""Tests for StructuredChunker."""

from rag_pipeline.chunkers.structured import StructuredChunker


class TestStructuredChunkerMarkdown:
    """Tests for markdown header-based splitting."""

    def test_empty_string_returns_empty_list(self) -> None:
        chunker = StructuredChunker(max_chunk_size=500)
        assert chunker.chunk("") == []

    def test_plain_text_falls_back_to_recursive(self) -> None:
        text = "word " * 200  # 1000 chars, no structure
        chunker = StructuredChunker(max_chunk_size=200)
        result = chunker.chunk(text)
        assert len(result) > 1
        assert all(len(chunk) <= 200 for chunk in result)

    def test_markdown_header_starts_new_chunk(self) -> None:
        text = (
            "# Introduction\n\nThis is the introduction section.\n\n"
            "# Methods\n\nThis is the methods section.\n\n"
            "# Results\n\nThis is the results section."
        )
        chunker = StructuredChunker(max_chunk_size=500)
        result = chunker.chunk(text)
        assert len(result) == 3
        assert any("Introduction" in chunk for chunk in result)
        assert any("Methods" in chunk for chunk in result)
        assert any("Results" in chunk for chunk in result)

    def test_large_markdown_section_is_sub_split(self) -> None:
        long_body = "word " * 200  # 1000 chars
        text = f"# Big Section\n\n{long_body}"
        chunker = StructuredChunker(max_chunk_size=200)
        result = chunker.chunk(text)
        assert len(result) > 1
        assert all(len(chunk) <= 200 for chunk in result)

    def test_content_before_first_header_is_included(self) -> None:
        text = "Preamble content before any header.\n\n# Section One\n\nSection body."
        chunker = StructuredChunker(max_chunk_size=500)
        result = chunker.chunk(text)
        assert any("Preamble" in chunk for chunk in result)

    def test_nested_headers_each_start_new_chunk(self) -> None:
        text = (
            "# Top Level\n\nTop content.\n\n"
            "## Sub Section\n\nSub content.\n\n"
            "### Sub Sub Section\n\nDeep content."
        )
        chunker = StructuredChunker(max_chunk_size=500)
        result = chunker.chunk(text)
        assert len(result) == 3


class TestStructuredChunkerHTML:
    """Tests for HTML block-element splitting."""

    def test_html_paragraphs_grouped_into_chunks(self) -> None:
        text = "<p>First paragraph.</p><p>Second paragraph.</p><p>Third paragraph.</p>"
        chunker = StructuredChunker(max_chunk_size=500)
        result = chunker.chunk(text)
        assert len(result) >= 1
        assert all("paragraph" in chunk for chunk in result)

    def test_html_falls_back_when_no_block_elements(self) -> None:
        text = "<span>just inline</span> <em>content</em>"
        chunker = StructuredChunker(max_chunk_size=500)
        result = chunker.chunk(text)
        assert len(result) >= 1
