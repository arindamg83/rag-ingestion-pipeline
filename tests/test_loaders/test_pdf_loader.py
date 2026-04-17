"""Tests for PdfLoader."""

from unittest.mock import MagicMock, patch

from loaders.pdf import PdfLoader


class TestPdfLoader:
    """Tests for PDF file loading."""

    def test_supported_extensions(self):
        loader = PdfLoader()
        assert loader.supported_extensions == [".pdf"]

    def test_loader_name(self):
        loader = PdfLoader()
        assert loader.loader_name == "PDF Loader (pypdf)"

    def test_load_uses_pypdf(self):
        loader = PdfLoader()
        pdf_bytes = b"%PDF fake content"

        # Mock pypdf.PdfReader to avoid needing real PDF
        with patch("loaders.pdf.pypdf.PdfReader") as mock_reader:
            mock_page = MagicMock()
            mock_page.extract_text.return_value = "Page one content"
            mock_reader.return_value.pages = [mock_page]

            result = loader.load(pdf_bytes, "doc.pdf")

        assert result == "Page one content"
        mock_reader.assert_called_once()

    def test_load_joins_multiple_pages(self):
        loader = PdfLoader()
        pdf_bytes = b"%PDF fake content"

        with patch("loaders.pdf.pypdf.PdfReader") as mock_reader:
            mock_page1 = MagicMock()
            mock_page1.extract_text.return_value = "Page one"
            mock_page2 = MagicMock()
            mock_page2.extract_text.return_value = "Page two"
            mock_page3 = MagicMock()
            mock_page3.extract_text.return_value = "Page three"
            mock_reader.return_value.pages = [mock_page1, mock_page2, mock_page3]

            result = loader.load(pdf_bytes, "doc.pdf")

        assert result == "Page one\nPage two\nPage three"

    def test_load_handles_empty_pages(self):
        loader = PdfLoader()
        pdf_bytes = b"%PDF fake content"

        with patch("loaders.pdf.pypdf.PdfReader") as mock_reader:
            mock_page1 = MagicMock()
            mock_page1.extract_text.return_value = "Page one"
            mock_page2 = MagicMock()
            mock_page2.extract_text.return_value = None  # Empty page
            mock_page3 = MagicMock()
            mock_page3.extract_text.return_value = "Page three"
            mock_reader.return_value.pages = [mock_page1, mock_page2, mock_page3]

            result = loader.load(pdf_bytes, "doc.pdf")

        # Empty page should be replaced with ""
        assert result == "Page one\n\nPage three"

    def test_load_hash_preservation(self):
        """Verify that PDF extraction produces identical output to old pipeline.py logic.

        This is critical for SHA-256 document_id preservation (idempotency).
        """
        loader = PdfLoader()
        pdf_bytes = b"%PDF fake content"

        with patch("loaders.pdf.pypdf.PdfReader") as mock_reader:
            mock_page = MagicMock()
            mock_page.extract_text.return_value = "Test content"
            mock_reader.return_value.pages = [mock_page]

            result = loader.load(pdf_bytes, "doc.pdf")

        # Should match exact output format from pipeline.py:64-67
        assert result == "Test content"


class TestPdfLoaderAsync:
    """Tests for async loading (should delegate to sync load)."""

    async def test_aload_delegates_to_load(self):
        loader = PdfLoader()
        pdf_bytes = b"%PDF fake content"

        with patch("loaders.pdf.pypdf.PdfReader") as mock_reader:
            mock_page = MagicMock()
            mock_page.extract_text.return_value = "Async page"
            mock_reader.return_value.pages = [mock_page]

            result = await loader.aload(pdf_bytes, "async.pdf")

        assert result == "Async page"
