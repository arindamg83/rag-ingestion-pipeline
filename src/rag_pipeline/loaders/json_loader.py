"""JSON loader with recursive text extraction."""

import json

from rag_pipeline.loaders.base import BaseLoader


class JsonLoader(BaseLoader):
    """Load JSON files by recursively extracting all text values.

    Supports both regular JSON and JSONL (newline-delimited JSON).
    Falls back to plain text if JSON parsing fails.
    """

    @property
    def supported_extensions(self) -> list[str]:
        return [".json", ".jsonl"]

    @property
    def loader_name(self) -> str:
        return "JSON Loader"

    def load(self, content: bytes, filename: str) -> str:
        """Extract all text values from JSON.

        Args:
            content: Raw JSON file bytes.
            filename: Original filename (used to detect JSONL format).

        Returns:
            Extracted text with values joined by spaces.
        """
        try:
            text = content.decode("utf-8", errors="replace")

            # Handle JSONL (newline-delimited JSON)
            if filename.endswith(".jsonl"):
                lines = text.strip().split("\n")
                all_text = []
                for line in lines:
                    if line.strip():
                        try:
                            obj = json.loads(line)
                            all_text.append(self._extract_text(obj))
                        except json.JSONDecodeError:
                            # Skip invalid JSON lines
                            continue
                return "\n".join(all_text)

            # Regular JSON
            data = json.loads(text)
            return self._extract_text(data)

        except json.JSONDecodeError:
            # Graceful fallback - return as plain text
            return content.decode("utf-8", errors="replace")

    def _extract_text(self, obj: any) -> str:
        """Recursively extract string values from JSON structure.

        Args:
            obj: JSON object (dict, list, string, number, bool, or None).

        Returns:
            Extracted text with values space-separated.
        """
        if isinstance(obj, str):
            return obj
        elif isinstance(obj, dict):
            # Extract values, join with spaces
            texts = [self._extract_text(v) for v in obj.values()]
            return " ".join(t for t in texts if t)
        elif isinstance(obj, list):
            texts = [self._extract_text(item) for item in obj]
            return " ".join(t for t in texts if t)
        elif obj is None:
            return ""
        else:
            # Numbers, booleans - convert to string
            return str(obj)
