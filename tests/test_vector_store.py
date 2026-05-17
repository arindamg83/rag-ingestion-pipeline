"""Tests for vector_store.py — index management, bulk upsert, and health check."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from rag_pipeline.vector_store import ChunkVector, VectorStore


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
    client.count = AsyncMock(return_value={"count": 0})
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


# ---------------------------------------------------------------------------
# count_documents
# ---------------------------------------------------------------------------

async def test_count_documents_returns_count_from_response(store, mock_client):
    mock_client.count.return_value = {"count": 42}
    assert await store.count_documents() == 42
    mock_client.count.assert_called_once_with(index="embeddings-384")


async def test_count_documents_returns_zero_when_field_missing(store, mock_client):
    mock_client.count.return_value = {}
    assert await store.count_documents() == 0


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

async def test_search_returns_results_ordered_by_score(store, mock_client):
    """Search should return results ordered by descending relevance score."""
    mock_client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_score": 0.95,
                    "_source": {
                        "chunk_id": "doc1-0",
                        "document_id": "doc1",
                        "text": "highly relevant",
                        "metadata": {"filename": "file1.txt"},
                    },
                },
                {
                    "_score": 0.75,
                    "_source": {
                        "chunk_id": "doc2-0",
                        "document_id": "doc2",
                        "text": "less relevant",
                        "metadata": {"filename": "file2.txt"},
                    },
                },
            ]
        }
    }

    query_embedding = [0.1] * 384
    results = await store.search(query_embedding, k=2)

    assert len(results) == 2
    assert results[0].score == 0.95
    assert results[0].text == "highly relevant"
    assert results[1].score == 0.75
    assert results[1].text == "less relevant"


async def test_search_uses_knn_query(store, mock_client):
    """Search should use k-NN query with the provided embedding."""
    mock_client.search.return_value = {"hits": {"hits": []}}

    query_embedding = [0.2] * 384
    await store.search(query_embedding, k=5)

    _, kwargs = mock_client.search.call_args
    body = kwargs["body"]
    assert "knn" in body["query"]
    assert body["query"]["knn"]["vector"]["vector"] == query_embedding
    assert body["query"]["knn"]["vector"]["k"] == 5


async def test_search_returns_empty_list_when_no_results(store, mock_client):
    """Search should return empty list when index has no matching documents."""
    mock_client.search.return_value = {"hits": {"hits": []}}

    query_embedding = [0.1] * 384
    results = await store.search(query_embedding, k=5)

    assert results == []


async def test_search_raises_on_dimension_mismatch(store, mock_client):
    """Search should raise ValueError if query embedding dimensions don't match index."""
    wrong_dims_embedding = [0.1] * 512  # index expects 384

    with pytest.raises(ValueError, match="384"):
        await store.search(wrong_dims_embedding, k=5)


async def test_search_respects_k_parameter(store, mock_client):
    """Search should request exactly k results."""
    mock_client.search.return_value = {"hits": {"hits": []}}

    query_embedding = [0.1] * 384
    await store.search(query_embedding, k=10)

    _, kwargs = mock_client.search.call_args
    body = kwargs["body"]
    assert body["size"] == 10


async def test_search_includes_metadata_in_results(store, mock_client):
    """Search results should include metadata from stored chunks."""
    mock_client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_score": 0.9,
                    "_source": {
                        "chunk_id": "doc-0",
                        "document_id": "doc",
                        "text": "test",
                        "metadata": {"filename": "test.pdf", "page": 5},
                    },
                }
            ]
        }
    }

    query_embedding = [0.1] * 384
    results = await store.search(query_embedding, k=1)

    assert results[0].metadata == {"filename": "test.pdf", "page": 5}


async def test_search_with_metadata_filter(store, mock_client):
    """Search should apply metadata filters when provided."""
    mock_client.search.return_value = {"hits": {"hits": []}}

    query_embedding = [0.1] * 384
    filter = {"filename": "important.pdf"}
    await store.search(query_embedding, k=5, filter=filter)

    _, kwargs = mock_client.search.call_args
    body = kwargs["body"]

    # Should wrap k-NN in a bool query with filter
    assert "bool" in body["query"]
    assert "must" in body["query"]["bool"]
    assert "filter" in body["query"]["bool"]

    # Filter should target metadata.filename
    filters = body["query"]["bool"]["filter"]
    assert any(
        "metadata.filename" in f.get("term", {}) and f["term"]["metadata.filename"] == "important.pdf"
        for f in filters
    )


async def test_search_handles_missing_metadata_gracefully(store, mock_client):
    """Search should handle chunks without metadata field."""
    mock_client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_score": 0.8,
                    "_source": {
                        "chunk_id": "doc-0",
                        "document_id": "doc",
                        "text": "no metadata",
                        # metadata field is missing
                    },
                }
            ]
        }
    }

    query_embedding = [0.1] * 384
    results = await store.search(query_embedding, k=1)

    assert results[0].metadata == {}  # Should default to empty dict


async def test_search_bm25_uses_match_query(store, mock_client):
    """search_bm25 issues a `match` query on the analyzed text field."""
    mock_client.search.return_value = {"hits": {"hits": []}}

    await store.search_bm25("apollo descent", k=5)

    body = mock_client.search.call_args.kwargs["body"]
    assert body["query"] == {"match": {"text": "apollo descent"}}
    assert body["size"] == 5


async def test_search_bm25_with_metadata_filter(store, mock_client):
    """search_bm25 mirrors search's filter handling so HybridRetriever stays consistent."""
    mock_client.search.return_value = {"hits": {"hits": []}}

    await store.search_bm25("apollo", k=5, filter={"filename": "report.pdf"})

    body = mock_client.search.call_args.kwargs["body"]
    assert "bool" in body["query"]
    assert body["query"]["bool"]["must"] == [{"match": {"text": "apollo"}}]
    assert any(
        f.get("term", {}).get("metadata.filename") == "report.pdf"
        for f in body["query"]["bool"]["filter"]
    )
