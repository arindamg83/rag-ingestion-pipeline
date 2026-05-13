"""Web/HTML loader using trafilatura for clean content extraction."""

try:
    import trafilatura
except ImportError:
    trafilatura = None  # type: ignore

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore

from rag_pipeline.loaders.base import BaseLoader


class WebLoader(BaseLoader):
    """Load HTML files using trafilatura for clean web content extraction.

    Trafilatura removes boilerplate (navigation, ads, footers) and extracts
    main content. Falls back to BeautifulSoup if extraction fails.
    """

    @property
    def supported_extensions(self) -> list[str]:
        return [".html", ".htm"]

    @property
    def loader_name(self) -> str:
        return "Web Loader (trafilatura)"

    def load(self, content: bytes, filename: str) -> str:
        """Extract clean text from HTML using trafilatura.

        Args:
            content: Raw HTML file bytes.
            filename: Original filename (unused, for interface compatibility).

        Returns:
            Extracted main content text with boilerplate removed.

        Raises:
            RuntimeError: If trafilatura is not installed.
        """
        if trafilatura is None:
            raise RuntimeError(
                "trafilatura is required for HTML loading. "
                "Install with: pip install trafilatura"
            )

        html = content.decode("utf-8", errors="replace")

        # Extract main content (removes boilerplate)
        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            no_fallback=False,  # Use fallback if extraction fails
        )

        if extracted is None:
            # Fallback: basic HTML stripping with BeautifulSoup
            if BeautifulSoup is None:
                raise RuntimeError(
                    "BeautifulSoup is required as HTML fallback. "
                    "Install with: pip install beautifulsoup4"
                )

            soup = BeautifulSoup(html, "html.parser")
            return soup.get_text(separator="\n", strip=True)

        return extracted
