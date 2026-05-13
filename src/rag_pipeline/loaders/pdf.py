"""PDF loader via pypdf."""

import io

import pypdf

from rag_pipeline.loaders.base import BaseLoader


class PdfLoader(BaseLoader):
    """Load PDF files using pypdf for text extraction.

    Extracts text from each page and joins with newlines.
    """

    @property
    def supported_extensions(self) -> list[str]:
        return [".pdf"]

    @property
    def loader_name(self) -> str:
        return "PDF Loader (pypdf)"

    def load(self, content: bytes, filename: str) -> str:
        """Extract text from PDF using pypdf.

        Args:
            content: Raw PDF file bytes.
            filename: Original filename (unused, for interface compatibility).

        Returns:
            Extracted text from all pages, joined with newlines.
        """
        # EXACT copy from pipeline.py:64-67 to preserve SHA-256 hashes
        reader = pypdf.PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
