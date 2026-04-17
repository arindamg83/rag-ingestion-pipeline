"""Document loader registry and factory.

Provides a registry-based factory pattern for mapping file extensions to
loader implementations. New loaders can be added by:
1. Subclassing BaseLoader
2. Implementing required methods
3. Adding extension mappings to LOADER_REGISTRY
"""

from loaders.audio import AudioLoader
from loaders.base import BaseLoader
from loaders.image import ImageLoader
from loaders.json_loader import JsonLoader
from loaders.markdown import MarkdownLoader
from loaders.pdf import PdfLoader
from loaders.text import TextLoader
from loaders.web import WebLoader

__all__: list[str] = [
    "BaseLoader",
    "PdfLoader",
    "TextLoader",
    "JsonLoader",
    "MarkdownLoader",
    "WebLoader",
    "ImageLoader",
    "AudioLoader",
    "get_loader_for_file",
]

# Extension-to-loader mapping
# Extensions should be lowercase with leading dot (e.g., '.pdf')
LOADER_REGISTRY: dict[str, type[BaseLoader]] = {
    ".pdf": PdfLoader,
    ".txt": TextLoader,
    ".csv": TextLoader,
    ".log": TextLoader,
    ".json": JsonLoader,
    ".jsonl": JsonLoader,
    ".md": MarkdownLoader,
    ".markdown": MarkdownLoader,
    ".html": WebLoader,
    ".htm": WebLoader,
    ".png": ImageLoader,
    ".jpg": ImageLoader,
    ".jpeg": ImageLoader,
    ".tiff": ImageLoader,
    ".tif": ImageLoader,
    ".bmp": ImageLoader,
    ".gif": ImageLoader,
    ".mp3": AudioLoader,
    ".wav": AudioLoader,
    ".m4a": AudioLoader,
    ".flac": AudioLoader,
    ".ogg": AudioLoader,
    ".wma": AudioLoader,
}


def get_loader_for_file(filename: str) -> BaseLoader:
    """Return appropriate loader instance for a filename.

    Args:
        filename: File name to determine loader from. Extension is extracted
            and normalized to lowercase.

    Returns:
        Instantiated loader for the file type.

    Examples:
        >>> loader = get_loader_for_file("document.pdf")
        >>> isinstance(loader, PdfLoader)
        True
        >>> loader = get_loader_for_file("DATA.CSV")  # case-insensitive
        >>> isinstance(loader, TextLoader)
        True
        >>> loader = get_loader_for_file("unknown.xyz")  # defaults to text
        >>> isinstance(loader, TextLoader)
        True
    """
    # Extract extension, normalize to lowercase with leading dot
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ".txt"

    # Get loader class from registry, default to TextLoader for unknown types
    loader_class = LOADER_REGISTRY.get(ext, TextLoader)

    return loader_class()
