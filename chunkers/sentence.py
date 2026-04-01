"""Sentence-boundary chunking using spaCy.

Groups complete sentences into chunks without ever splitting mid-sentence.
Overlap is expressed in sentences rather than characters, preserving context
at chunk boundaries without introducing partial thoughts.

When to use:
    - Dense prose where ideas are sentence-scoped (legal, academic, medical)
    - When mid-sentence cuts are unacceptable for your retrieval use case

Requires the spaCy English model:
    python -m spacy download en_core_web_sm
"""

import logging

import spacy

from .base import BaseChunker

logger = logging.getLogger(__name__)


class SentenceChunker(BaseChunker):
    """Groups sentences into chunks that respect sentence boundaries."""

    def __init__(
        self,
        max_chunk_size: int = 500,
        overlap_sentences: int = 1,
        spacy_model: str = "en_core_web_sm",
    ) -> None:
        """
        Args:
            max_chunk_size: Maximum number of characters per chunk. A single
                sentence that exceeds this limit is emitted as its own chunk.
            overlap_sentences: Number of sentences to repeat from the end of one
                chunk at the start of the next, preserving cross-boundary context.
            spacy_model: Name of the spaCy model to load for sentence detection.

        Raises:
            RuntimeError: If the spaCy model is not installed.
        """
        self.max_chunk_size = max_chunk_size
        self.overlap_sentences = overlap_sentences
        self._spacy_model = spacy_model
        self._nlp: spacy.Language | None = None

    @property
    def nlp(self) -> spacy.Language:
        """Lazy-load the spaCy model on first use."""
        if self._nlp is None:
            try:
                self._nlp = spacy.load(self._spacy_model)
            except OSError as exc:
                raise RuntimeError(
                    f"spaCy model '{self._spacy_model}' not found. "
                    f"Run: python -m spacy download {self._spacy_model}"
                ) from exc
        return self._nlp

    def chunk(self, text: str) -> list[str]:
        """Split text into sentence-grouped chunks.

        Args:
            text: Raw input text.

        Returns:
            List of text chunks where each chunk contains one or more complete
            sentences. Empty list if text is empty.
        """
        if not text:
            return []

        doc = self.nlp(text)
        sentences: list[str] = [
            sent.text.strip() for sent in doc.sents if sent.text.strip()
        ]

        if not sentences:
            return []

        chunks: list[str] = []
        current: list[str] = []

        for sentence in sentences:
            # Calculate what the chunk size would be if we add this sentence
            if current:
                proposed_chunk = " ".join(current + [sentence])
                if len(proposed_chunk) > self.max_chunk_size:
                    # Flush current chunk and start new one with overlap
                    chunks.append(" ".join(current))
                    current = current[-self.overlap_sentences :] if self.overlap_sentences else []

            current.append(sentence)

            # If the current chunk exceeds max_chunk_size with multiple sentences,
            # it means overlap + new sentence is too large. Drop overlap.
            if len(current) > 1:
                current_text = " ".join(current)
                if len(current_text) > self.max_chunk_size:
                    # Keep only the new sentence (last one)
                    current = [sentence]

            # Warn about single oversized sentences that may hit embedding token limits
            if len(current) == 1 and len(sentence) > 2 * self.max_chunk_size:
                logger.warning(
                    f"Single sentence exceeds 2x max_chunk_size ({len(sentence)} > "
                    f"{2 * self.max_chunk_size}). May hit embedding model token limits. "
                    f"Preview: {sentence[:100]}..."
                )

        if current:
            chunks.append(" ".join(current))

        return chunks
