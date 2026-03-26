"""Recursive character chunking using LangChain's RecursiveCharacterTextSplitter.

Attempts to split on natural text boundaries in priority order:
    1. Paragraph breaks  (\\n\\n)
    2. Line breaks       (\\n)
    3. Sentence endings  (. ! ?)
    4. Word boundaries   ( )
    5. Characters        (fallback — only if no separator fits)

This means chunks will almost never cut mid-sentence, and only cut
mid-word as a last resort. Produces cleaner, more coherent chunks than
fixed-size splitting for most prose documents.

Prefer this over FixedSizeChunker for general-purpose ingestion.
Use SentenceChunker when strict sentence integrity is required.
Use StructuredChunker when the document has explicit section headers.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .base import BaseChunker

_DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]


class RecursiveChunker(BaseChunker):
    """Splits on natural boundaries, falling back to characters only as a last resort."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
    ) -> None:
        """
        Args:
            chunk_size: Target maximum number of characters per chunk.
            chunk_overlap: Number of characters to repeat between consecutive chunks.
            separators: Ordered list of separator strings to try. Defaults to
                paragraph → line → sentence → word → character.
        """
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or _DEFAULT_SEPARATORS,
        )

    def chunk(self, text: str) -> list[str]:
        """Split text using recursive boundary detection.

        Args:
            text: Raw input text.

        Returns:
            List of text chunks. Empty list if text is empty.
        """
        if not text:
            return []
        return self._splitter.split_text(text)
