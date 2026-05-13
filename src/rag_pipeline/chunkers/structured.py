"""Document-structure-aware chunking.

Splits on explicit structural markers — markdown headers, HTML block elements —
keeping each chunk within a single logical section. Falls back to RecursiveChunker
for plain text or sections that exceed max_chunk_size.

Document type is auto-detected from content; no configuration required.

When to use:
    - Technical documentation, wikis, markdown files
    - HTML pages and scraped web content
    - Any document with explicit section structure

For unstructured prose, use SentenceChunker or RecursiveChunker instead.

HTML support requires beautifulsoup4:
    pip install beautifulsoup4
"""

import re
from enum import Enum, auto

from .base import BaseChunker
from .recursive import RecursiveChunker


class _DocType(Enum):
    MARKDOWN = auto()
    HTML = auto()
    PLAIN = auto()


_MARKDOWN_HEADER_RE = re.compile(r"(^#{1,6}\s+.+)", re.MULTILINE)
_HTML_TAG_RE = re.compile(r"<[a-zA-Z][^>]*>")
_HTML_BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "td", "pre", "blockquote", "section", "article"}


class StructuredChunker(BaseChunker):
    """Splits on document structure: markdown headers, HTML sections, or falls back to recursive."""

    def __init__(self, max_chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        """
        Args:
            max_chunk_size: Maximum characters per chunk. Sections exceeding this
                are sub-split using RecursiveChunker.
            chunk_overlap: Overlap passed to the RecursiveChunker fallback.
        """
        self.max_chunk_size = max_chunk_size
        self._fallback = RecursiveChunker(
            chunk_size=max_chunk_size, chunk_overlap=chunk_overlap
        )

    def _detect_type(self, text: str) -> _DocType:
        if _HTML_TAG_RE.search(text):
            return _DocType.HTML
        if _MARKDOWN_HEADER_RE.search(text):
            return _DocType.MARKDOWN
        return _DocType.PLAIN

    def _chunk_markdown(self, text: str) -> list[str]:
        """Split on markdown headers, keeping each header with its content."""
        parts = _MARKDOWN_HEADER_RE.split(text)
        # split() with a capture group alternates: [pre-match, match, between, match, ...]
        # Reconstruct as (header, body) pairs.
        chunks: list[str] = []

        # Text before the first header
        if parts[0].strip():
            chunks.extend(self._fallback.chunk(parts[0].strip()))

        # Each subsequent pair: (header_line, body_text)
        it = iter(parts[1:])
        for header in it:
            body = next(it, "")
            section = (header + body).strip()
            if not section:
                continue
            if len(section) <= self.max_chunk_size:
                chunks.append(section)
            else:
                chunks.extend(self._fallback.chunk(section))

        return [c for c in chunks if c]

    def _chunk_html(self, text: str) -> list[str]:
        """Extract block-level elements and group them into chunks."""
        try:
            from bs4 import BeautifulSoup
        except ImportError as exc:
            raise RuntimeError(
                "beautifulsoup4 is required for HTML chunking: pip install beautifulsoup4"
            ) from exc

        soup = BeautifulSoup(text, "html.parser")
        blocks: list[str] = [
            el.get_text(separator=" ", strip=True)
            for el in soup.find_all(_HTML_BLOCK_TAGS)
            if el.get_text(strip=True)
        ]

        if not blocks:
            return self._fallback.chunk(soup.get_text(separator=" ", strip=True))

        chunks: list[str] = []
        current: list[str] = []
        current_size: int = 0

        for block in blocks:
            if current and current_size + len(block) > self.max_chunk_size:
                chunks.append("\n".join(current))
                current = []
                current_size = 0
            current.append(block)
            current_size += len(block)

        if current:
            chunks.append("\n".join(current))

        return chunks

    def chunk(self, text: str) -> list[str]:
        """Split text using structure-aware detection.

        Args:
            text: Raw input text (markdown, HTML, or plain).

        Returns:
            List of text chunks. Empty list if text is empty.
        """
        if not text:
            return []

        doc_type = self._detect_type(text)

        if doc_type == _DocType.MARKDOWN:
            return self._chunk_markdown(text)
        if doc_type == _DocType.HTML:
            return self._chunk_html(text)
        return self._fallback.chunk(text)
