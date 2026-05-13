"""Image loader using pytesseract OCR with preprocessing."""

import io

try:
    import pytesseract
    from pytesseract import TesseractNotFoundError
except ImportError:
    pytesseract = None  # type: ignore
    TesseractNotFoundError = Exception  # type: ignore

try:
    from PIL import Image, ImageEnhance, ImageFilter
except ImportError:
    Image = None  # type: ignore
    ImageEnhance = None  # type: ignore
    ImageFilter = None  # type: ignore

from rag_pipeline.loaders.base import BaseLoader


class ImageLoader(BaseLoader):
    """Load image files using OCR (Optical Character Recognition).

    Uses pytesseract for text extraction with optional preprocessing
    to improve OCR accuracy (grayscale, contrast enhancement, noise reduction).
    """

    def __init__(self, preprocess: bool = True, tesseract_cmd: str | None = None):
        """Initialize ImageLoader.

        Args:
            preprocess: Whether to apply image preprocessing before OCR.
            tesseract_cmd: Path to tesseract binary. None uses system PATH.
        """
        self.preprocess = preprocess
        if tesseract_cmd and pytesseract is not None:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    @property
    def supported_extensions(self) -> list[str]:
        return [".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".gif"]

    @property
    def loader_name(self) -> str:
        return "Image Loader (pytesseract OCR)"

    def load(self, content: bytes, filename: str) -> str:
        """Extract text from image using OCR.

        Args:
            content: Raw image file bytes.
            filename: Original filename (unused, for interface compatibility).

        Returns:
            Extracted text from OCR.

        Raises:
            RuntimeError: If pytesseract or PIL is not installed.
            RuntimeError: If tesseract binary is not found.
        """
        if pytesseract is None:
            raise RuntimeError(
                "pytesseract is required for image OCR. "
                "Install with: pip install pytesseract"
            )

        if Image is None:
            raise RuntimeError(
                "Pillow is required for image processing. "
                "Install with: pip install Pillow"
            )

        try:
            # Load image from bytes
            image = Image.open(io.BytesIO(content))

            # Preprocess if enabled
            if self.preprocess:
                image = self._preprocess_image(image)

            # Extract text using OCR
            text = pytesseract.image_to_string(image)

            return text.strip()

        except TesseractNotFoundError as exc:
            raise RuntimeError(
                "Tesseract OCR binary not found. "
                "Install tesseract-ocr: "
                "macOS: brew install tesseract, "
                "Ubuntu: apt-get install tesseract-ocr, "
                "Windows: download from https://github.com/UB-Mannheim/tesseract/wiki"
            ) from exc

    def _preprocess_image(self, image: "Image.Image") -> "Image.Image":
        """Apply preprocessing to improve OCR accuracy.

        Args:
            image: PIL Image object.

        Returns:
            Preprocessed PIL Image.
        """
        # Convert to grayscale
        if image.mode != "L":
            image = image.convert("L")

        # Increase contrast
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(2.0)

        # Apply slight sharpening
        image = image.filter(ImageFilter.SHARPEN)

        # Optional: denoise (median filter)
        # image = image.filter(ImageFilter.MedianFilter(size=3))

        return image
