"""Tests for WebLoader."""

from unittest.mock import MagicMock, patch

import pytest

from loaders.web import WebLoader


class TestWebLoader:
    """Tests for HTML/web file loading."""

    def test_supported_extensions(self):
        loader = WebLoader()
        assert loader.supported_extensions == [".html", ".htm"]

    def test_loader_name(self):
        loader = WebLoader()
        assert loader.loader_name == "Web Loader (trafilatura)"

    def test_load_extracts_main_content(self):
        loader = WebLoader()
        sample_html = b"""
        <html><head><title>Test</title></head>
        <body>
            <nav>Navigation links</nav>
            <article>
                <h1>Main Title</h1>
                <p>This is the main content.</p>
            </article>
            <footer>Footer content</footer>
        </body></html>
        """

        with patch("loaders.web.trafilatura") as mock_traf:
            mock_traf.extract.return_value = "Main Title\nThis is the main content."
            result = loader.load(sample_html, "page.html")

        assert "Main Title" in result
        assert "main content" in result
        mock_traf.extract.assert_called_once()

    def test_load_passes_correct_parameters_to_trafilatura(self):
        loader = WebLoader()
        html = b"<html><body>Content</body></html>"

        with patch("loaders.web.trafilatura") as mock_traf:
            mock_traf.extract.return_value = "Content"
            loader.load(html, "page.html")

        # Verify trafilatura.extract called with correct parameters
        call_args = mock_traf.extract.call_args
        assert call_args[1]["include_comments"] is False
        assert call_args[1]["include_tables"] is True
        assert call_args[1]["no_fallback"] is False

    def test_load_fallback_to_beautifulsoup(self):
        loader = WebLoader()
        html = b"<html><body><p>Fallback content</p></body></html>"

        with patch("loaders.web.trafilatura") as mock_traf:
            # Simulate trafilatura extraction failing (returns None)
            mock_traf.extract.return_value = None

            with patch("loaders.web.BeautifulSoup") as mock_bs:
                mock_soup = MagicMock()
                mock_soup.get_text.return_value = "Fallback content"
                mock_bs.return_value = mock_soup

                result = loader.load(html, "page.html")

        assert "Fallback content" in result
        mock_bs.assert_called_once()

    def test_load_handles_malformed_html(self):
        loader = WebLoader()
        content = b"<html><body><p>Unclosed tag"

        with patch("loaders.web.trafilatura") as mock_traf:
            mock_traf.extract.return_value = "Unclosed tag"
            result = loader.load(content, "page.html")

        assert "Unclosed tag" in result

    def test_load_handles_empty_html(self):
        loader = WebLoader()
        content = b"<html></html>"

        with patch("loaders.web.trafilatura") as mock_traf:
            mock_traf.extract.return_value = ""
            result = loader.load(content, "empty.html")

        assert result == ""

    def test_load_preserves_table_content(self):
        loader = WebLoader()
        html = b"""<table>
            <tr><th>Name</th><th>Age</th></tr>
            <tr><td>Alice</td><td>30</td></tr>
        </table>"""

        with patch("loaders.web.trafilatura") as mock_traf:
            mock_traf.extract.return_value = "Name Age\nAlice 30"
            result = loader.load(html, "table.html")

        assert "Alice" in result
        assert "30" in result

    def test_load_requires_trafilatura(self):
        loader = WebLoader()

        with patch("loaders.web.trafilatura", None):
            with pytest.raises(RuntimeError, match="trafilatura is required"):
                loader.load(b"<html></html>", "page.html")

    def test_load_requires_beautifulsoup_for_fallback(self):
        loader = WebLoader()

        with patch("loaders.web.trafilatura") as mock_traf:
            mock_traf.extract.return_value = None  # Trigger fallback

            with patch("loaders.web.BeautifulSoup", None):
                with pytest.raises(RuntimeError, match="BeautifulSoup is required"):
                    loader.load(b"<html></html>", "page.html")


class TestWebLoaderAsync:
    """Tests for async loading."""

    async def test_aload_delegates_to_load(self):
        loader = WebLoader()
        html = b"<html><body>Async content</body></html>"

        with patch("loaders.web.trafilatura") as mock_traf:
            mock_traf.extract.return_value = "Async content"
            result = await loader.aload(html, "async.html")

        assert "Async content" in result
