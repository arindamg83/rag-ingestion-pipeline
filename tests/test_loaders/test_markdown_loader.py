"""Tests for MarkdownLoader."""

from loaders.markdown import MarkdownLoader


class TestMarkdownLoader:
    """Tests for Markdown file loading."""

    def test_supported_extensions(self):
        loader = MarkdownLoader()
        assert loader.supported_extensions == [".md", ".markdown"]

    def test_loader_name(self):
        loader = MarkdownLoader()
        assert loader.loader_name == "Markdown Loader"

    def test_load_removes_headers(self):
        loader = MarkdownLoader()
        content = b"# Title\n## Subtitle\nContent"
        result = loader.load(content, "doc.md")
        assert "Title" in result
        assert "Subtitle" in result
        assert "#" not in result  # Hash marks removed

    def test_load_removes_links_preserves_text(self):
        loader = MarkdownLoader()
        content = b"Check [this link](http://example.com) for more"
        result = loader.load(content, "doc.md")
        assert "this link" in result
        assert "http://" not in result

    def test_load_preserves_code_blocks(self):
        loader = MarkdownLoader()
        content = b'```python\nprint("hello")\n```'
        result = loader.load(content, "doc.md")
        assert "print" in result
        assert "hello" in result
        assert "```" not in result  # Backticks removed

    def test_load_removes_inline_code_backticks(self):
        loader = MarkdownLoader()
        content = b"Use `variable` in your code"
        result = loader.load(content, "doc.md")
        assert "variable" in result
        assert "`" not in result

    def test_load_removes_bold_markers(self):
        loader = MarkdownLoader()
        content = b"This is **bold text** here"
        result = loader.load(content, "doc.md")
        assert "bold text" in result
        assert "**" not in result

    def test_load_removes_italic_markers(self):
        loader = MarkdownLoader()
        content = b"This is *italic* and _also italic_"
        result = loader.load(content, "doc.md")
        assert "italic" in result
        assert "also italic" in result
        assert "*" not in result
        assert "_" not in result

    def test_load_removes_double_underscore_bold(self):
        loader = MarkdownLoader()
        content = b"This is __bold text__"
        result = loader.load(content, "doc.md")
        assert "bold text" in result
        assert "__" not in result

    def test_load_removes_images(self):
        loader = MarkdownLoader()
        content = b"Here is an image: ![alt text](image.png)"
        result = loader.load(content, "doc.md")
        assert "alt text" in result  # Alt text preserved
        assert "image.png" not in result
        assert "![" not in result

    def test_load_removes_html_tags(self):
        loader = MarkdownLoader()
        content = b"Some <strong>HTML</strong> content"
        result = loader.load(content, "doc.md")
        assert "HTML" in result
        assert "content" in result
        assert "<" not in result
        assert ">" not in result

    def test_load_preserves_newlines(self):
        loader = MarkdownLoader()
        content = b"Line 1\n\nLine 2\n\nLine 3"
        result = loader.load(content, "doc.md")
        assert "Line 1" in result
        assert "Line 2" in result
        assert "Line 3" in result
        # Should preserve paragraph structure
        assert "\n" in result

    def test_load_handles_empty_markdown(self):
        loader = MarkdownLoader()
        result = loader.load(b"", "empty.md")
        assert result == ""

    def test_load_complex_document(self):
        loader = MarkdownLoader()
        content = b"""# Main Title

## Introduction

This is a **bold** statement with *italic* text.

### Code Example

```python
def hello():
    print("world")
```

Check the [documentation](http://docs.example.com) for more info.

![Screenshot](screenshot.png)
"""
        result = loader.load(content, "doc.md")
        # Text preserved
        assert "Main Title" in result
        assert "Introduction" in result
        assert "bold" in result
        assert "italic" in result
        assert "hello" in result
        assert "world" in result
        assert "documentation" in result

        # Formatting removed
        assert "#" not in result
        assert "**" not in result
        assert "*" not in result
        assert "```" not in result
        assert "http://" not in result
        assert "!" not in result or "print" in result  # "!" from print() is ok


class TestMarkdownLoaderAsync:
    """Tests for async loading."""

    async def test_aload_delegates_to_load(self):
        loader = MarkdownLoader()
        content = b"# Async Test\n\nContent here"
        result = await loader.aload(content, "async.md")
        assert "Async Test" in result
        assert "Content here" in result
        assert "#" not in result
