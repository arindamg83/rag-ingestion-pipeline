"""Tests for pipeline.py — document loading, ID computation, and ingestion orchestration."""

import hashlib
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from pipeline import IngestionResult, compute_document_id, load_document, ingest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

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

def test_load_document_decodes_txt():
    assert load_document(b"Hello world", "doc.txt") == "Hello world"


def test_load_document_decodes_csv():
    csv_bytes = b"name,age\nAlice,30"
    assert load_document(csv_bytes, "data.csv") == "name,age\nAlice,30"


def test_load_document_handles_encoding_errors_gracefully():
    bad_bytes = b"\xff\xfe invalid utf8"
    result = load_document(bad_bytes, "doc.txt")
    assert isinstance(result, str)


def test_load_document_defaults_to_text_for_unknown_extension():
    assert load_document(b"raw text", "notes.log") == "raw text"


def test_load_document_pdf_uses_pypdf():
    pdf_bytes = b"%PDF fake"
    with patch("pipeline.pypdf.PdfReader") as mock_reader:
        mock_reader.return_value.pages = [MagicMock(extract_text=lambda: "page one")]
        result = load_document(pdf_bytes, "doc.pdf")
    assert result == "page one"


# ---------------------------------------------------------------------------
# ingest — already existed
# ---------------------------------------------------------------------------

async def test_ingest_returns_already_existed_when_document_known(mock_store, mock_provider, mock_chunker):
    mock_store.document_exists.return_value = True
    result = await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker)
    assert result.already_existed is True


async def test_ingest_skips_chunking_when_document_already_exists(mock_store, mock_provider, mock_chunker):
    mock_store.document_exists.return_value = True
    await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker)
    mock_chunker.achunk.assert_not_called()


async def test_ingest_skips_embedding_when_document_already_exists(mock_store, mock_provider, mock_chunker):
    mock_store.document_exists.return_value = True
    await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker)
    mock_provider.embed.assert_not_called()


# ---------------------------------------------------------------------------
# ingest — new document
# ---------------------------------------------------------------------------

async def test_ingest_returns_not_already_existed_for_new_doc(mock_store, mock_provider, mock_chunker):
    result = await ingest(b"new content", "doc.txt", mock_store, mock_provider, mock_chunker)
    assert result.already_existed is False


async def test_ingest_returns_correct_chunk_count(mock_store, mock_provider, mock_chunker):
    mock_chunker.achunk.return_value = ["a", "b", "c"]
    mock_provider.embed.return_value = [[0.1] * 384] * 3
    result = await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker)
    assert result.chunk_count == 3


async def test_ingest_returns_provider_name(mock_store, mock_provider, mock_chunker):
    result = await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker)
    assert result.provider == "Local all-MiniLM-L6-v2"


async def test_ingest_returns_document_id(mock_store, mock_provider, mock_chunker):
    content = b"some content"
    result = await ingest(content, "doc.txt", mock_store, mock_provider, mock_chunker)
    assert result.document_id == compute_document_id(content)


async def test_ingest_chunk_ids_are_prefixed_with_document_id(mock_store, mock_provider, mock_chunker):
    content = b"content"
    doc_id = compute_document_id(content)
    await ingest(content, "doc.txt", mock_store, mock_provider, mock_chunker)
    chunks_stored = mock_store.bulk_upsert.call_args[0][0]
    assert all(c.chunk_id.startswith(doc_id) for c in chunks_stored)


async def test_ingest_metadata_includes_filename(mock_store, mock_provider, mock_chunker):
    await ingest(b"content", "report.txt", mock_store, mock_provider, mock_chunker)
    chunks_stored = mock_store.bulk_upsert.call_args[0][0]
    assert all(c.metadata["filename"] == "report.txt" for c in chunks_stored)


async def test_ingest_retries_embed_on_transient_failure(mock_store, mock_provider, mock_chunker):
    """Embed should be retried up to 3 times before succeeding."""
    call_count = 0
    def flaky_embed(texts):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise ConnectionError("transient")
        return [[0.1] * 384, [0.2] * 384]

    mock_provider.embed.side_effect = flaky_embed
    result = await ingest(b"content", "doc.txt", mock_store, mock_provider, mock_chunker)
    assert call_count == 3
    assert result.chunk_count == 2
