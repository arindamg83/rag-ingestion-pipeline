"""Tests for vector_store.py — index management, bulk upsert, and health check."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from vector_store import ChunkVector, VectorStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_client():
    client = MagicMock()
    client.indices = MagicMock()
    client.indices.exists = AsyncMock(return_value=False)
    client.indices.create = AsyncMock(return_value={"acknowledged": True})
    client.search = AsyncMock(return_value={"hits": {"total": {"value": 0}}})
    client.bulk = AsyncMock(return_value={"errors": False, "items": []})
    client.ping = AsyncMock(return_value=True)
    return client


@pytest.fixture
def store(mock_client):
    return VectorStore(client=mock_client, index_name="embeddings-384", dims=384)


def make_chunk(**overrides) -> ChunkVector:
    defaults = dict(
        chunk_id="doc-abc123-0",
        document_id="abc123",
        text="The cat sat on the mat.",
        vector=[0.1] * 384,
        metadata={"filename": "test.txt", "page": 1},
    )
    return ChunkVector(**{**defaults, **overrides})


# ---------------------------------------------------------------------------
# ensure_index
# ---------------------------------------------------------------------------

async def test_ensure_index_creates_index_when_not_exists(store, mock_client):
    mock_client.indices.exists.return_value = False
    await store.ensure_index()
    mock_client.indices.create.assert_called_once()


async def test_ensure_index_skips_create_when_already_exists(store, mock_client):
    mock_client.indices.exists.return_value = True
    await store.ensure_index()
    mock_client.indices.create.assert_not_called()


async def test_ensure_index_enables_knn(store, mock_client):
    await store.ensure_index()
    _, kwargs = mock_client.indices.create.call_args
    body = kwargs["body"]
    assert body["settings"]["index"]["knn"] is True


async def test_ensure_index_sets_correct_dimensions(store, mock_client):
    await store.ensure_index()
    _, kwargs = mock_client.indices.create.call_args
    body = kwargs["body"]
    assert body["mappings"]["properties"]["vector"]["dimension"] == 384


async def test_ensure_index_uses_hnsw_method(store, mock_client):
    await store.ensure_index()
    _, kwargs = mock_client.indices.create.call_args
    body = kwargs["body"]
    method = body["mappings"]["properties"]["vector"]["method"]
    assert method["name"] == "hnsw"


async def test_ensure_index_uses_cosine_similarity(store, mock_client):
    await store.ensure_index()
    _, kwargs = mock_client.indices.create.call_args
    body = kwargs["body"]
    method = body["mappings"]["properties"]["vector"]["method"]
    assert method["space_type"] == "cosinesimil"


async def test_ensure_index_sets_two_replicas(store, mock_client):
    """HA requirement: at least 2 replica shards."""
    await store.ensure_index()
    _, kwargs = mock_client.indices.create.call_args
    body = kwargs["body"]
    assert body["settings"]["index"]["number_of_replicas"] >= 2


async def test_ensure_index_maps_document_id_as_keyword(store, mock_client):
    await store.ensure_index()
    _, kwargs = mock_client.indices.create.call_args
    body = kwargs["body"]
    assert body["mappings"]["properties"]["document_id"]["type"] == "keyword"


# ---------------------------------------------------------------------------
# document_exists
# ---------------------------------------------------------------------------

async def test_document_exists_returns_false_when_not_found(store, mock_client):
    mock_client.search.return_value = {"hits": {"total": {"value": 0}}}
    assert await store.document_exists("abc123") is False


async def test_document_exists_returns_true_when_found(store, mock_client):
    mock_client.search.return_value = {"hits": {"total": {"value": 3}}}
    assert await store.document_exists("abc123") is True


async def test_document_exists_queries_by_document_id(store, mock_client):
    mock_client.search.return_value = {"hits": {"total": {"value": 0}}}
    await store.document_exists("abc123")
    _, kwargs = mock_client.search.call_args
    query = kwargs["body"]["query"]
    assert query == {"term": {"document_id": "abc123"}}


# ---------------------------------------------------------------------------
# bulk_upsert
# ---------------------------------------------------------------------------

async def test_bulk_upsert_returns_chunk_count(store, mock_client):
    chunks = [make_chunk(chunk_id=f"doc-0-{i}") for i in range(3)]
    count = await store.bulk_upsert(chunks)
    assert count == 3


async def test_bulk_upsert_uses_chunk_id_as_opensearch_id(store, mock_client):
    chunk = make_chunk(chunk_id="doc-abc-0")
    await store.bulk_upsert([chunk])
    body = mock_client.bulk.call_args[1]["body"]
    action = body[0]  # first item is the action header
    assert action["index"]["_id"] == "doc-abc-0"


async def test_bulk_upsert_includes_vector_in_document(store, mock_client):
    vector = [0.5] * 384
    chunk = make_chunk(vector=vector)
    await store.bulk_upsert([chunk])
    body = mock_client.bulk.call_args[1]["body"]
    doc = body[1]  # second item is the document body
    assert doc["vector"] == vector


async def test_bulk_upsert_raises_on_opensearch_errors(store, mock_client):
    mock_client.bulk.return_value = {
        "errors": True,
        "items": [
            {"index": {"_id": "doc-0", "error": {"reason": "disk full"}}},
        ],
    }
    with pytest.raises(RuntimeError, match="bulk upsert"):
        await store.bulk_upsert([make_chunk()])


# ---------------------------------------------------------------------------
# health
# ---------------------------------------------------------------------------

async def test_health_returns_true_when_reachable(store, mock_client):
    mock_client.ping.return_value = True
    assert await store.health() is True


async def test_health_returns_false_when_unreachable(store, mock_client):
    mock_client.ping.side_effect = Exception("connection refused")
    assert await store.health() is False
