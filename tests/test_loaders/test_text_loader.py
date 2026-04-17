"""Tests for TextLoader."""

from loaders.text import TextLoader


class TestTextLoader:
    """Tests for plain text file loading."""

    def test_supported_extensions(self):
        loader = TextLoader()
        assert ".txt" in loader.supported_extensions
        assert ".csv" in loader.supported_extensions
        assert ".log" in loader.supported_extensions

    def test_loader_name(self):
        loader = TextLoader()
        assert loader.loader_name == "Plain Text Loader"

    def test_load_decodes_utf8(self):
        loader = TextLoader()
        result = loader.load(b"Hello world", "doc.txt")
        assert result == "Hello world"

    def test_load_handles_csv(self):
        loader = TextLoader()
        csv_bytes = b"name,age\nAlice,30"
        result = loader.load(csv_bytes, "data.csv")
        assert result == "name,age\nAlice,30"

    def test_load_handles_encoding_errors_gracefully(self):
        loader = TextLoader()
        # Invalid UTF-8 sequence
        bad_bytes = b"\xff\xfe invalid utf8"
        result = loader.load(bad_bytes, "doc.txt")
        # Should not raise, should use replacement character
        assert isinstance(result, str)
        assert len(result) > 0

    def test_load_handles_empty_content(self):
        loader = TextLoader()
        result = loader.load(b"", "empty.txt")
        assert result == ""

    def test_load_preserves_newlines(self):
        loader = TextLoader()
        content = b"Line 1\nLine 2\nLine 3"
        result = loader.load(content, "multi.txt")
        assert result == "Line 1\nLine 2\nLine 3"

    def test_load_handles_unicode(self):
        loader = TextLoader()
        content = "Hello 世界 🌍".encode("utf-8")
        result = loader.load(content, "unicode.txt")
        assert result == "Hello 世界 🌍"


class TestTextLoaderAsync:
    """Tests for async loading (should delegate to sync load)."""

    async def test_aload_delegates_to_load(self):
        loader = TextLoader()
        result = await loader.aload(b"Async test", "async.txt")
        assert result == "Async test"
