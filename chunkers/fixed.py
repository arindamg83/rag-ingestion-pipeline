"""Fixed-size character chunking.

Splits text into equal-length character windows with a configurable overlap.
The simplest strategy — useful as a baseline and for highly uniform text
(e.g. log lines, code). For natural prose, prefer RecursiveChunker or
SentenceChunker which respect linguistic boundaries.

Overlap rationale:
    Without overlap, sentences that straddle a chunk boundary are split across
    two chunks — neither contains the complete thought, so neither scores well
    at retrieval time. Overlap duplicates a configurable number of characters at
    every boundary, ensuring boundary-crossing phrases appear intact in at least
    one chunk. The tradeoff is ~(overlap / chunk_size) storage duplication.

    Example — chunk_size=30, text="The cat sat on the mat and watched the birds fly away":

    No overlap:
        Chunk 1: "The cat sat on the mat and wa"
        Chunk 2: "tched the birds fly away"
        A search for "watched the birds" matches neither chunk.

    With overlap=10:
        Chunk 1: "The cat sat on the mat and wa"
        Chunk 2: "e mat and watched the birds f"
        Chunk 3: "e birds fly away"
        Chunk 2 now contains "watched the birds" and retrieval succeeds.
"""

from .base import BaseChunker


class FixedSizeChunker(BaseChunker):
    """Splits text into fixed-size character windows with overlap."""

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        """
        Args:
            chunk_size: Maximum number of characters per chunk.
            overlap: Number of characters to repeat between consecutive chunks.

        Raises:
            ValueError: If chunk_size <= 0, overlap < 0, or overlap >= chunk_size.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if overlap < 0:
            raise ValueError(f"overlap must be non-negative, got {overlap}")
        if overlap >= chunk_size:
            raise ValueError(
                f"overlap ({overlap}) must be less than chunk_size ({chunk_size})"
            )
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        """Split text into fixed-size character chunks with overlap.

        Args:
            text: The raw text to chunk.

        Returns:
            List of text chunks. Empty list if text is empty.
        """
        if not text:
            return []

        step: int = self.chunk_size - self.overlap
        chunks: list[str] = []
        start: int = 0

        while start < len(text):
            chunks.append(text[start : start + self.chunk_size])
            start += step

        return chunks
