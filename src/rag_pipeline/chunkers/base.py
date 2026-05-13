"""Abstract base class for all chunking strategies."""

from abc import ABC, abstractmethod


class BaseChunker(ABC):
    """Common interface for every chunking strategy.

    Sync strategies implement ``chunk()``.
    Strategies requiring I/O (e.g. embedding API calls) override ``achunk()``
    and raise ``NotImplementedError`` from ``chunk()``.
    """

    @abstractmethod
    def chunk(self, text: str) -> list[str]:
        """Split text into chunks.

        Args:
            text: Raw input text.

        Returns:
            Ordered list of text chunks. Empty list if text is empty.
        """
        ...

    async def achunk(self, text: str) -> list[str]:
        """Async variant. Override for I/O-bound strategies (e.g. SemanticChunker).

        Defaults to calling the sync ``chunk()`` method.
        """
        return self.chunk(text)
