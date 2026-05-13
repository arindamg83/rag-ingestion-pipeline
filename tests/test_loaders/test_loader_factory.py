"""Tests for loader factory (get_loader_for_file)."""

from rag_pipeline.loaders import get_loader_for_file
from rag_pipeline.loaders.audio import AudioLoader
from rag_pipeline.loaders.image import ImageLoader
from rag_pipeline.loaders.json_loader import JsonLoader
from rag_pipeline.loaders.markdown import MarkdownLoader
from rag_pipeline.loaders.pdf import PdfLoader
from rag_pipeline.loaders.text import TextLoader
from rag_pipeline.loaders.web import WebLoader


class TestGetLoaderForFile:
    """Tests for extension-based loader routing."""

    def test_pdf_extension_returns_pdf_loader(self):
        loader = get_loader_for_file("document.pdf")
        assert isinstance(loader, PdfLoader)

    def test_txt_extension_returns_text_loader(self):
        loader = get_loader_for_file("notes.txt")
        assert isinstance(loader, TextLoader)

    def test_csv_extension_returns_text_loader(self):
        loader = get_loader_for_file("data.csv")
        assert isinstance(loader, TextLoader)

    def test_log_extension_returns_text_loader(self):
        loader = get_loader_for_file("rag_pipeline.app.log")
        assert isinstance(loader, TextLoader)

    def test_case_insensitive_extension(self):
        loader = get_loader_for_file("REPORT.PDF")
        assert isinstance(loader, PdfLoader)

        loader = get_loader_for_file("DATA.CSV")
        assert isinstance(loader, TextLoader)

    def test_unknown_extension_defaults_to_text(self):
        loader = get_loader_for_file("unknown.xyz")
        assert isinstance(loader, TextLoader)

    def test_no_extension_defaults_to_text(self):
        loader = get_loader_for_file("README")
        assert isinstance(loader, TextLoader)

    def test_multiple_dots_in_filename(self):
        loader = get_loader_for_file("archive.tar.gz.txt")
        assert isinstance(loader, TextLoader)

    def test_hidden_file_with_extension(self):
        loader = get_loader_for_file(".gitignore.txt")
        assert isinstance(loader, TextLoader)

    def test_json_extension_returns_json_loader(self):
        loader = get_loader_for_file("data.json")
        assert isinstance(loader, JsonLoader)

    def test_jsonl_extension_returns_json_loader(self):
        loader = get_loader_for_file("data.jsonl")
        assert isinstance(loader, JsonLoader)

    def test_markdown_extension_returns_markdown_loader(self):
        loader = get_loader_for_file("README.md")
        assert isinstance(loader, MarkdownLoader)

        loader = get_loader_for_file("doc.markdown")
        assert isinstance(loader, MarkdownLoader)

    def test_html_extension_returns_web_loader(self):
        loader = get_loader_for_file("page.html")
        assert isinstance(loader, WebLoader)

    def test_htm_extension_returns_web_loader(self):
        loader = get_loader_for_file("index.htm")
        assert isinstance(loader, WebLoader)

    def test_case_insensitive_new_formats(self):
        loader = get_loader_for_file("DATA.JSON")
        assert isinstance(loader, JsonLoader)

        loader = get_loader_for_file("README.MD")
        assert isinstance(loader, MarkdownLoader)

        loader = get_loader_for_file("INDEX.HTML")
        assert isinstance(loader, WebLoader)

    def test_image_extensions_return_image_loader(self):
        """Test that all image extensions route to ImageLoader."""
        image_files = [
            "photo.png",
            "scan.jpg",
            "image.jpeg",
            "diagram.tiff",
            "graphic.tif",
            "icon.bmp",
            "animation.gif",
        ]
        for filename in image_files:
            loader = get_loader_for_file(filename)
            assert isinstance(loader, ImageLoader), f"Failed for {filename}"

    def test_audio_extensions_return_audio_loader(self):
        """Test that all audio extensions route to AudioLoader."""
        audio_files = [
            "song.mp3",
            "recording.wav",
            "podcast.m4a",
            "audio.flac",
            "music.ogg",
            "voice.wma",
        ]
        for filename in audio_files:
            loader = get_loader_for_file(filename)
            assert isinstance(loader, AudioLoader), f"Failed for {filename}"

    def test_case_insensitive_image_and_audio(self):
        """Test case-insensitive routing for image and audio files."""
        loader = get_loader_for_file("PHOTO.PNG")
        assert isinstance(loader, ImageLoader)

        loader = get_loader_for_file("SONG.MP3")
        assert isinstance(loader, AudioLoader)
