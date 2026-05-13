"""Tests for SentenceChunker.

Requires spaCy and the en_core_web_sm model:
    python -m spacy download en_core_web_sm
"""

import pytest

from rag_pipeline.chunkers.sentence import SentenceChunker


class TestSentenceChunker:
    """Tests that sentence chunking never splits mid-sentence."""

    def test_empty_string_returns_empty_list(self) -> None:
        chunker = SentenceChunker(max_chunk_size=500)
        assert chunker.chunk("") == []

    def test_single_sentence_returns_one_chunk(self) -> None:
        text = "The quick brown fox jumps over the lazy dog."
        chunker = SentenceChunker(max_chunk_size=500)
        result = chunker.chunk(text)
        assert len(result) == 1
        assert text in result[0]

    def test_chunks_never_exceed_max_chunk_size_unless_single_sentence(self) -> None:
        text = (
            "The cat sat on the mat. " * 10
            + "The dog barked loudly. " * 10
            + "Birds flew overhead. " * 10
        )
        chunker = SentenceChunker(max_chunk_size=100)
        result = chunker.chunk(text)
        # A single sentence that exceeds max_chunk_size is emitted as-is
        sentences_over_limit = [r for r in result if len(r) > 100]
        for oversized in sentences_over_limit:
            # Must be a single sentence, not a multi-sentence chunk
            assert oversized.count(".") <= 2

    def test_overlap_sentences_appear_in_consecutive_chunks(self) -> None:
        sentences = [f"Sentence number {i} contains some text." for i in range(10)]
        text = " ".join(sentences)
        chunker = SentenceChunker(max_chunk_size=120, overlap_sentences=1)
        result = chunker.chunk(text)
        assert len(result) > 1
        # The last sentence of chunk N should appear at the start of chunk N+1
        for i in range(len(result) - 1):
            last_sentence = result[i].split(".")[-2].strip() + "."
            assert last_sentence in result[i + 1]

    def test_no_overlap_does_not_repeat_sentences(self) -> None:
        sentences = [f"Unique sentence {i}." for i in range(20)]
        text = " ".join(sentences)
        chunker = SentenceChunker(max_chunk_size=100, overlap_sentences=0)
        result = chunker.chunk(text)
        all_text = " ".join(result)
        for sentence in sentences:
            assert all_text.count(sentence) == 1

    def test_missing_spacy_model_raises_runtime_error(self) -> None:
        chunker = SentenceChunker(spacy_model="en_nonexistent_model_xyz")
        with pytest.raises(RuntimeError, match="spaCy model.*not found"):
            chunker.chunk("Some text.")
