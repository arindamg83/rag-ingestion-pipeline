"""Chunking strategies for the RAG ingestion pipeline.

Strategies in order of complexity and retrieval quality:

    FixedSizeChunker   — character windows, baseline, fast
    RecursiveChunker   — respects paragraph/sentence/word boundaries (default)
    SentenceChunker    — strict sentence integrity via spaCy
    StructuredChunker  — markdown headers / HTML block elements
    SemanticChunker    — embedding similarity topic boundaries (async, expensive)
"""

from .base import BaseChunker
from .fixed import FixedSizeChunker
from .recursive import RecursiveChunker
from .semantic import SemanticChunker
from .sentence import SentenceChunker
from .structured import StructuredChunker

__all__ = [
    "BaseChunker",
    "FixedSizeChunker",
    "RecursiveChunker",
    "SentenceChunker",
    "StructuredChunker",
    "SemanticChunker",
]
