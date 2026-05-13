"""Tests for pipeline.py — document loading, ID computation, and ingestion orchestration."""

import hashlib
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from rag_pipeline.config import Settings
from rag_pipeline.pipeline import compute_document_id, load_document, ingest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_settings():
    """Mock settings with defaults for testing."""
    return Settings()


@pytest.fixture
def mock_store():
    store = AsyncMock()
    store.document_exists.return_value = False
    store.bulk_upsert.return_value = 2
    return store


@pytest.fixture
def mock_provider():
    provider = MagicMock()
    provider.provider_name = "Local all-MiniLM-L6-v2"
    provider.embed.return_value = [[0.1] * 384, [0.2] * 384]
    return provider


@pytest.fixture
def mock_chunker():
    chunker = AsyncMock()
    chunker.achunk.return_value = ["chunk one", "chunk two"]
    return chunker


# ---------------------------------------------------------------------------
# compute_document_id
# ---------------------------------------------------------------------------

def test_document_id_is_sha256_hex():
    content = b"hello world"
    expected = hashlib.sha256(content).hexdigest()
    assert compute_document_id(content) == expected


def test_document_id_is_deterministic():
    content = b"same content"
    assert compute_document_id(content) == compute_document_id(content)


def test_document_id_differs_for_different_content():
    assert compute_document_id(b"aaa") != compute_document_id(b"bbb")


# ---------------------------------------------------------------------------
# load_document
# ---------------------------------------------------------------------------

def test_load_document_decodes_txt(mock_settings):
    assert load_document(b"Hello world", "doc.txt", mock_settings) == "Hello world"


def test_load_document_decodes_csv(mock_settings):
    csv_bytes = b"name,age\nAlice,30"
    assert load_document(csv_bytes, "data.csv", mock_settings) == "name,age\nAlice,30"


def test_load_document_handles_encoding_errors_gracefully(mock_settings):
    bad_bytes = b"\xff\xfe invalid utf8"
    result = load_document(bad_bytes, "doc.txt", mock_settings)
    assert isinstance(result, str)


def test_load_document_defaults_to_text_for_unknown_extension(mock_settings):
    assert load_document(b"raw text", "notes.log", mock_settings) == "raw text"


def test_load_document_pdf_uses_pdf_loader(mock_settings):
    pdf_bytes = b"%PDF fake"
    with patch("rag_pipeline.loaders.pdf.pypdf.PdfReader") as mock_reader:
        mock_reader.return_value.pages = [MagicMock(extract_text=lambda: "page one")]
        result = load_document(pdf_bytes, "doc.pdf", mock_settings)
    assert result == "page one"


# ---------------------------------------------------------------------------
# ingest — already existed
# ---------------------------------------------------------------------------

async def test_ingest_returns_already_existed_when_document_known(mock_store, mock_provider, mock_chunker, mock_settings):
    mock_store.document_exists.return_value = True
    result = await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker, mock_settings)
    assert result.already_existed is True


async def test_ingest_skips_chunking_when_document_already_exists(mock_store, mock_provider, mock_chunker, mock_settings):
    mock_store.document_exists.return_value = True
    await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker, mock_settings)
    mock_chunker.achunk.assert_not_called()


async def test_ingest_skips_embedding_when_document_already_exists(mock_store, mock_provider, mock_chunker, mock_settings):
    mock_store.document_exists.return_value = True
    await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker, mock_settings)
    mock_provider.embed.assert_not_called()


# ---------------------------------------------------------------------------
# ingest — new document
# ---------------------------------------------------------------------------

async def test_ingest_returns_not_already_existed_for_new_doc(mock_store, mock_provider, mock_chunker, mock_settings):
    result = await ingest(b"new content", "doc.txt", mock_store, mock_provider, mock_chunker, mock_settings)
    assert result.already_existed is False


async def test_ingest_returns_correct_chunk_count(mock_store, mock_provider, mock_chunker, mock_settings):
    mock_chunker.achunk.return_value = ["a", "b", "c"]
    mock_provider.embed.return_value = [[0.1] * 384] * 3
    result = await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker, mock_settings)
    assert result.chunk_count == 3


async def test_ingest_returns_provider_name(mock_store, mock_provider, mock_chunker, mock_settings):
    result = await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker, mock_settings)
    assert result.provider == "Local all-MiniLM-L6-v2"


async def test_ingest_returns_document_id(mock_store, mock_provider, mock_chunker, mock_settings):
    content = b"some content"
    result = await ingest(content, "doc.txt", mock_store, mock_provider, mock_chunker, mock_settings)
    assert result.document_id == compute_document_id(content)


async def test_ingest_chunk_ids_are_prefixed_with_document_id(mock_store, mock_provider, mock_chunker, mock_settings):
    content = b"content"
    doc_id = compute_document_id(content)
    await ingest(content, "doc.txt", mock_store, mock_provider, mock_chunker, mock_settings)
    chunks_stored = mock_store.bulk_upsert.call_args[0][0]
    assert all(c.chunk_id.startswith(doc_id) for c in chunks_stored)


async def test_ingest_metadata_includes_filename(mock_store, mock_provider, mock_chunker, mock_settings):
    await ingest(b"content", "report.txt", mock_store, mock_provider, mock_chunker, mock_settings)
    chunks_stored = mock_store.bulk_upsert.call_args[0][0]
    assert all(c.metadata["filename"] == "report.txt" for c in chunks_stored)


async def test_ingest_retries_embed_on_transient_failure(mock_store, mock_provider, mock_chunker, mock_settings):
    """Embed should be retried up to 3 times before succeeding."""
    call_count = 0
    def flaky_embed(texts):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise ConnectionError("transient")
        return [[0.1] * 384, [0.2] * 384]

    mock_provider.embed.side_effect = flaky_embed
    result = await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker, mock_settings)
    assert call_count == 3
    assert result.chunk_count == 2


async def test_ingest_returns_zero_chunks_when_loader_yields_empty_text(
    mock_store, mock_provider, mock_chunker, mock_settings
):
    """Loaders sometimes return empty strings (photo with no OCR text, silent
    audio, image-only scanned PDF). The pipeline must record the document with
    chunk_count=0 instead of letting embed([]) raise downstream."""
    mock_chunker.achunk.return_value = []  # chunker of "" yields nothing

    # Use a .txt filename so load_document doesn't try to decode bytes as image/audio;
    # what matters for this test is the empty-chunks path, not the loader's output.
    with patch("rag_pipeline.pipeline.load_document", return_value=""):
        result = await ingest(b"raw bytes", "photo.txt", mock_store, mock_provider, mock_chunker, mock_settings)

    assert result.chunk_count == 0
    assert result.already_existed is False
    assert result.document_id == compute_document_id(b"raw bytes")
    mock_provider.embed.assert_not_called()
    mock_store.bulk_upsert.assert_not_called()

# ---------------------------------------------------------------------------
# New loader integration tests
# ---------------------------------------------------------------------------

async def test_ingest_json_document(mock_store, mock_provider, mock_chunker, mock_settings):
    """Test full pipeline with JSON document."""
    json_content = b'{"title": "Test Document", "content": "Sample content for testing"}'
    result = await ingest(json_content, "doc.json", mock_store, mock_provider, mock_chunker, mock_settings)

    assert result.chunk_count == 2
    assert not result.already_existed

    # Verify text was extracted from JSON
    chunks_arg = mock_chunker.achunk.call_args[0][0]
    assert "Test Document" in chunks_arg
    assert "Sample content" in chunks_arg


async def test_ingest_markdown_document(mock_store, mock_provider, mock_chunker, mock_settings):
    """Test full pipeline with Markdown document."""
    md_content = b"""# Main Title

This is **bold** content in markdown.

## Subtitle

More content here.
"""
    result = await ingest(md_content, "doc.md", mock_store, mock_provider, mock_chunker, mock_settings)

    assert result.chunk_count == 2
    assert not result.already_existed

    # Verify text was extracted and formatting removed
    chunks_arg = mock_chunker.achunk.call_args[0][0]
    assert "Main Title" in chunks_arg
    assert "bold" in chunks_arg
    assert "Subtitle" in chunks_arg
    assert "#" not in chunks_arg  # Headers removed
    assert "**" not in chunks_arg  # Bold markers removed


async def test_ingest_html_document(mock_store, mock_provider, mock_chunker, mock_settings):
    """Test full pipeline with HTML document."""
    with patch("rag_pipeline.loaders.web.trafilatura") as mock_traf:
        mock_traf.extract.return_value = "Main page content extracted by trafilatura"

        html_content = b"<html><body><h1>Title</h1><p>Content</p></body></html>"
        result = await ingest(html_content, "page.html", mock_store, mock_provider, mock_chunker, mock_settings)

    assert result.chunk_count == 2
    assert not result.already_existed

    # Verify HTML was processed
    chunks_arg = mock_chunker.achunk.call_args[0][0]
    assert "trafilatura" in chunks_arg


async def test_ingest_jsonl_document(mock_store, mock_provider, mock_chunker, mock_settings):
    """Test full pipeline with JSONL (newline-delimited JSON) document."""
    jsonl_content = b'{"line": "first line"}\n{"line": "second line"}\n{"line": "third line"}'
    result = await ingest(jsonl_content, "data.jsonl", mock_store, mock_provider, mock_chunker, mock_settings)

    assert result.chunk_count == 2
    assert not result.already_existed

    # Verify all lines were extracted
    chunks_arg = mock_chunker.achunk.call_args[0][0]
    assert "first line" in chunks_arg
    assert "second line" in chunks_arg
    assert "third line" in chunks_arg
