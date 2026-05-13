"""Plain text loader via UTF-8 decoding."""

from rag_pipeline.loaders.base import BaseLoader


class TextLoader(BaseLoader):
    """Load plain text files, CSV, logs, and other text-based formats.

    Uses UTF-8 decoding with error replacement for invalid sequences.
    """

    @property
    def supported_extensions(self) -> list[str]:
        return [".txt", ".csv", ".log", ".md", ".markdown"]

    @property
    def loader_name(self) -> str:
        return "Plain Text Loader"

    def load(self, content: bytes, filename: str) -> str:
        """Decode bytes as UTF-8 text.

        Args:
            content: Raw file bytes.
            filename: Original filename (unused, for interface compatibility).

        Returns:
            Decoded text string.
        """
        # EXACT copy from pipeline.py:68 to preserve SHA-256 hashes
        return content.decode("utf-8", errors="replace")
