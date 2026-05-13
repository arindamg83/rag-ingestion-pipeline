"""Markdown loader with regex-based formatting removal."""

import re

from rag_pipeline.loaders.base import BaseLoader


class MarkdownLoader(BaseLoader):
    """Load Markdown files by stripping formatting but preserving text.

    Uses regex-based parsing (no external dependencies). Removes:
    - Headers (# symbols)
    - Links (keeps text, removes URLs)
    - Images (keeps alt text)
    - Bold/italic markers
    - HTML tags

    Preserves:
    - Text content
    - Code block content
    - Document structure (newlines)
    """

    @property
    def supported_extensions(self) -> list[str]:
        return [".md", ".markdown"]

    @property
    def loader_name(self) -> str:
        return "Markdown Loader"

    def load(self, content: bytes, filename: str) -> str:
        """Extract text from Markdown, preserving structure.

        Args:
            content: Raw markdown file bytes.
            filename: Original filename (unused, for interface compatibility).

        Returns:
            Plain text with formatting markers removed.
        """
        text = content.decode("utf-8", errors="replace")

        # Remove code blocks but preserve content (strip backticks)
        text = re.sub(r"```[\w]*\n(.*?)\n```", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"`([^`]+)`", r"\1", text)

        # Remove markdown links but keep text: [text](url) -> text
        text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)

        # Remove image references: ![alt](url) -> alt
        text = re.sub(r"!\[([^\]]*)\]\([^\)]+\)", r"\1", text)

        # Remove headers but keep text (# Header -> Header)
        text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)

        # Remove bold/italic markers but keep text
        text = re.sub(r"\*\*([^\*]+)\*\*", r"\1", text)  # **bold**
        text = re.sub(r"\*([^\*]+)\*", r"\1", text)  # *italic*
        text = re.sub(r"__([^_]+)__", r"\1", text)  # __bold__
        text = re.sub(r"_([^_]+)_", r"\1", text)  # _italic_

        # Remove HTML tags if present
        text = re.sub(r"<[^>]+>", "", text)

        return text
