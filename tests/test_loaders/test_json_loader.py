"""Tests for JsonLoader."""

from loaders.json_loader import JsonLoader


class TestJsonLoader:
    """Tests for JSON file loading."""

    def test_supported_extensions(self):
        loader = JsonLoader()
        assert loader.supported_extensions == [".json", ".jsonl"]

    def test_loader_name(self):
        loader = JsonLoader()
        assert loader.loader_name == "JSON Loader"

    def test_load_simple_object(self):
        loader = JsonLoader()
        content = b'{"title": "Hello", "body": "World"}'
        result = loader.load(content, "doc.json")
        assert "Hello" in result
        assert "World" in result

    def test_load_nested_structure(self):
        loader = JsonLoader()
        content = b'{"user": {"name": "Alice", "bio": "Engineer"}}'
        result = loader.load(content, "doc.json")
        assert "Alice" in result
        assert "Engineer" in result

    def test_load_array(self):
        loader = JsonLoader()
        content = b'[{"text": "First"}, {"text": "Second"}]'
        result = loader.load(content, "doc.json")
        assert "First" in result
        assert "Second" in result

    def test_load_mixed_types(self):
        loader = JsonLoader()
        content = b'{"name": "Alice", "age": 30, "active": true, "score": null}'
        result = loader.load(content, "doc.json")
        assert "Alice" in result
        assert "30" in result  # Number converted to string
        assert "True" in result  # Boolean converted to string

    def test_load_jsonl(self):
        loader = JsonLoader()
        content = b'{"line": "one"}\n{"line": "two"}\n{"line": "three"}'
        result = loader.load(content, "doc.jsonl")
        assert "one" in result
        assert "two" in result
        assert "three" in result

    def test_load_jsonl_skips_invalid_lines(self):
        loader = JsonLoader()
        content = b'{"valid": "first"}\ninvalid json\n{"valid": "second"}'
        result = loader.load(content, "doc.jsonl")
        assert "first" in result
        assert "second" in result
        # Invalid line should be skipped, not cause failure

    def test_load_jsonl_handles_empty_lines(self):
        loader = JsonLoader()
        content = b'{"data": "one"}\n\n{"data": "two"}\n'
        result = loader.load(content, "doc.jsonl")
        assert "one" in result
        assert "two" in result

    def test_load_invalid_json_fallback(self):
        loader = JsonLoader()
        content = b'{invalid json}'
        result = loader.load(content, "doc.json")
        # Should fall back to plain text
        assert result == "{invalid json}"

    def test_load_empty_object(self):
        loader = JsonLoader()
        result = loader.load(b'{}', "doc.json")
        assert result == ""

    def test_load_empty_array(self):
        loader = JsonLoader()
        result = loader.load(b'[]', "doc.json")
        assert result == ""

    def test_load_deeply_nested(self):
        loader = JsonLoader()
        content = b'{"a": {"b": {"c": {"d": "deep value"}}}}'
        result = loader.load(content, "doc.json")
        assert "deep value" in result

    def test_load_array_of_primitives(self):
        loader = JsonLoader()
        content = b'["apple", "banana", "cherry"]'
        result = loader.load(content, "doc.json")
        assert "apple" in result
        assert "banana" in result
        assert "cherry" in result


class TestJsonLoaderAsync:
    """Tests for async loading."""

    async def test_aload_delegates_to_load(self):
        loader = JsonLoader()
        content = b'{"async": "test"}'
        result = await loader.aload(content, "async.json")
        assert "test" in result
