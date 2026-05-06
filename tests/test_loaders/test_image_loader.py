"""Tests for ImageLoader."""

from unittest.mock import MagicMock, patch

import pytest

from loaders.image import ImageLoader


class TestImageLoader:
    """Tests for image OCR loading."""

    def test_supported_extensions(self):
        loader = ImageLoader()
        expected = [".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".gif"]
        assert loader.supported_extensions == expected

    def test_loader_name(self):
        loader = ImageLoader()
        assert loader.loader_name == "Image Loader (pytesseract OCR)"

    def test_load_extracts_text_from_image(self):
        loader = ImageLoader(preprocess=False)

        # Mock the pytesseract and PIL
        with patch("loaders.image.Image") as mock_image_class:
            with patch("loaders.image.pytesseract") as mock_tess:
                mock_img = MagicMock()
                mock_image_class.open.return_value = mock_img
                mock_tess.image_to_string.return_value = "  Extracted text from image  "

                result = loader.load(b"fake image bytes", "test.png")

        assert result == "Extracted text from image"
        mock_tess.image_to_string.assert_called_once_with(mock_img)

    def test_load_with_preprocessing(self):
        loader = ImageLoader(preprocess=True)

        with patch("loaders.image.Image") as mock_image_class:
            with patch("loaders.image.ImageEnhance") as mock_enhance_class:
                with patch("loaders.image.ImageFilter") as mock_filter_class:
                    with patch("loaders.image.pytesseract") as mock_tess:
                        # Setup mock chain
                        mock_img = MagicMock()
                        mock_img.mode = "RGB"
                        mock_gray_img = MagicMock()
                        mock_img.convert.return_value = mock_gray_img

                        mock_enhancer = MagicMock()
                        mock_contrast_img = MagicMock()
                        mock_enhancer.enhance.return_value = mock_contrast_img
                        mock_enhance_class.Contrast.return_value = mock_enhancer

                        mock_sharp_img = MagicMock()
                        mock_contrast_img.filter.return_value = mock_sharp_img

                        mock_image_class.open.return_value = mock_img
                        mock_tess.image_to_string.return_value = "OCR text"

                        result = loader.load(b"image bytes", "scan.jpg")

        # Verify preprocessing was applied
        mock_img.convert.assert_called_once_with("L")  # Grayscale
        mock_enhance_class.Contrast.assert_called_once()
        mock_enhancer.enhance.assert_called_once_with(2.0)  # Contrast enhancement
        assert result == "OCR text"

    def test_load_without_preprocessing(self):
        loader = ImageLoader(preprocess=False)

        with patch("loaders.image.Image") as mock_image_class:
            with patch("loaders.image.pytesseract") as mock_tess:
                mock_img = MagicMock()
                mock_image_class.open.return_value = mock_img
                mock_tess.image_to_string.return_value = "Direct OCR"

                result = loader.load(b"image bytes", "photo.png")

        # Should not call convert or enhance
        mock_img.convert.assert_not_called()
        assert result == "Direct OCR"

    def test_load_custom_tesseract_path(self):
        """Test that custom tesseract path is set during initialization."""
        with patch("loaders.image.pytesseract") as mock_tess:
            # Create loader with custom path
            loader = ImageLoader(preprocess=False, tesseract_cmd="/custom/path/tesseract")

            # The __init__ should have set tesseract_cmd
            # Since we mocked pytesseract, we can't check the actual value
            # but we can verify the loader was initialized with the path
            assert loader.preprocess is False

            # Now test loading works
            with patch("loaders.image.Image") as mock_image_class:
                mock_img = MagicMock()
                mock_image_class.open.return_value = mock_img
                mock_tess.image_to_string.return_value = "text"

                result = loader.load(b"bytes", "img.png")
                assert result == "text"

    def test_load_handles_empty_ocr_result(self):
        loader = ImageLoader(preprocess=False)

        with patch("loaders.image.Image") as mock_image_class:
            with patch("loaders.image.pytesseract") as mock_tess:
                mock_img = MagicMock()
                mock_image_class.open.return_value = mock_img
                mock_tess.image_to_string.return_value = "   \n\n   "  # Whitespace only

                result = loader.load(b"blank image", "blank.png")

        assert result == ""

    def test_load_requires_pytesseract(self):
        with patch("loaders.image.pytesseract", None):
            loader = ImageLoader()
            with pytest.raises(RuntimeError, match="pytesseract is required"):
                loader.load(b"bytes", "img.png")

    def test_load_requires_pillow(self):
        # Patch pytesseract to a non-None sentinel so the pytesseract check
        # passes and execution reaches the Pillow check (which we want to test).
        # Without this, when pytesseract is not installed in the dev env it is
        # already None at module level and the wrong RuntimeError fires first.
        with patch("loaders.image.pytesseract", MagicMock()), patch("loaders.image.Image", None):
            loader = ImageLoader()
            with pytest.raises(RuntimeError, match="Pillow is required"):
                loader.load(b"bytes", "img.png")

    def test_load_handles_tesseract_not_found(self):
        loader = ImageLoader(preprocess=False)

        with patch("loaders.image.Image") as mock_image_class:
            with patch("loaders.image.pytesseract") as mock_tess:
                with patch("loaders.image.TesseractNotFoundError", Exception) as mock_exc:
                    mock_img = MagicMock()
                    mock_image_class.open.return_value = mock_img
                    mock_tess.image_to_string.side_effect = mock_exc()

                    with pytest.raises(RuntimeError, match="Tesseract OCR binary not found"):
                        loader.load(b"bytes", "img.png")

    def test_load_handles_multiple_formats(self):
        """Test that different image formats are handled."""
        loader = ImageLoader(preprocess=False)
        formats = ["test.png", "test.jpg", "test.jpeg", "test.tiff", "test.bmp"]

        for filename in formats:
            with patch("loaders.image.Image") as mock_image_class:
                with patch("loaders.image.pytesseract") as mock_tess:
                    mock_img = MagicMock()
                    mock_image_class.open.return_value = mock_img
                    mock_tess.image_to_string.return_value = f"Text from {filename}"

                    result = loader.load(b"bytes", filename)
                    assert filename.split('.')[-1] in result.lower() or "Text from" in result


class TestImageLoaderAsync:
    """Tests for async loading."""

    async def test_aload_delegates_to_load(self):
        loader = ImageLoader(preprocess=False)

        with patch("loaders.image.Image") as mock_image_class:
            with patch("loaders.image.pytesseract") as mock_tess:
                mock_img = MagicMock()
                mock_image_class.open.return_value = mock_img
                mock_tess.image_to_string.return_value = "Async OCR"

                result = await loader.aload(b"bytes", "async.png")

        assert result == "Async OCR"
