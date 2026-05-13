"""Abstract base class for document loaders.

All loaders implement synchronous load(). Async callers (the pipeline)
wrap load() in asyncio.to_thread to keep the event loop unblocked —
mirroring the pattern used for embedding providers.
"""

from abc import ABC, abstractmethod


class BaseLoader(ABC):
    """Common interface for every document loading strategy."""

    @property
    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """File extensions this loader handles (e.g., ['.json', '.jsonl']).

        Returns:
            List of lowercase extensions with leading dot.
        """
        ...

    @property
    @abstractmethod
    def loader_name(self) -> str:
        """Human-readable loader name for logging (e.g., 'JSON Loader').

        Returns:
            Display name of this loader.
        """
        ...

    @abstractmethod
    def load(self, content: bytes, filename: str) -> str:
        """Extract plain text from file bytes.

        Args:
            content: Raw file bytes.
            filename: Original filename (for context/metadata).

        Returns:
            Extracted text as string.

        Raises:
            ValueError: If content cannot be parsed.
        """
        ...
