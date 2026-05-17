"""Tests for POST /query endpoint in app.py."""

import pytest
from httpx import ASGITransport, AsyncClient
from unittest.mock import AsyncMock

from rag_pipeline.app import create_app
from rag_pipeline.llm_providers.base import LLMUsage
from rag_pipeline.rag import RAGResponse
from rag_pipeline.vector_store import SearchResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_rag_orchestrator():
    """Mock RAG orchestrator that returns successful responses."""
    rag = AsyncMock()
    rag.query.return_value = RAGResponse(
        query="What is Paris?",
        answer="Paris is the capital of France and its largest city.",
        sources=[
            SearchResult(
                chunk_id="doc1-0",
                document_id="doc1",
                text="Paris is the capital of France.",
                score=0.95,
                metadata={"filename": "geography.txt", "page": 1},
            ),
            SearchResult(
                chunk_id="doc2-0",
                document_id="doc2",
                text="Paris is the largest city in France.",
                score=0.87,
                metadata={"filename": "cities.txt", "page": 12},
            ),
        ],
        model="claude-sonnet-4-5",
        usage=LLMUsage(tokens_input=200, tokens_output=30, model="claude-sonnet-4-5"),
    )
    return rag


@pytest.fixture
def mock_store():
    """Mock vector store for health checks."""
    store = AsyncMock()
    store.health.return_value = True
    return store


@pytest.fixture
def mock_queue():
    """Mock queue for ingestion endpoints."""
    return AsyncMock()


@pytest.fixture
def app(mock_queue, mock_store, mock_rag_orchestrator):
    """FastAPI app with mocked dependencies."""
    return create_app(
        queue=mock_queue,
        store=mock_store,
        rag_orchestrator=mock_rag_orchestrator,
    )


@pytest.fixture
async def client(app):
    """Async HTTP client for testing."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


# ---------------------------------------------------------------------------
# Successful queries
# ---------------------------------------------------------------------------

async def test_query_returns_200(client):
    """POST /query should return 200 on successful query."""
    response = await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )
    assert response.status_code == 200


async def test_query_returns_answer_field(client):
    """Response should include the LLM-generated answer."""
    response = await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )
    data = response.json()
    assert data["answer"] == "Paris is the capital of France and its largest city."


async def test_query_returns_query_field(client):
    """Response should echo the original query."""
    response = await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )
    data = response.json()
    assert data["query"] == "What is Paris?"


async def test_query_returns_model_field(client):
    """Response should include the LLM model used."""
    response = await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )
    data = response.json()
    assert data["model"] == "claude-sonnet-4-5"


async def test_query_returns_usage_field(client):
    """Response should include token usage so agents can track cost without
    bypassing the service boundary."""
    response = await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )
    data = response.json()
    assert "usage" in data
    assert data["usage"]["tokens_input"] == 200
    assert data["usage"]["tokens_output"] == 30
    assert data["usage"]["model"] == "claude-sonnet-4-5"


async def test_query_returns_sources_list(client):
    """Response should include list of source chunks."""
    response = await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )
    data = response.json()
    assert "sources" in data
    assert isinstance(data["sources"], list)
    assert len(data["sources"]) == 2


async def test_query_source_format(client):
    """Each source should have text, score, metadata, and chunk_id fields."""
    response = await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )
    data = response.json()
    source = data["sources"][0]

    assert "text" in source
    assert "score" in source
    assert "metadata" in source
    assert "chunk_id" in source

    assert source["text"] == "Paris is the capital of France."
    assert source["score"] == 0.95
    assert source["metadata"] == {"filename": "geography.txt", "page": 1}
    assert source["chunk_id"] == "doc1-0"


async def test_query_calls_rag_orchestrator(client, mock_rag_orchestrator):
    """Endpoint should call RAG orchestrator with request parameters."""
    await client.post(
        "/query",
        json={"query": "What is Paris?", "k": 10, "max_tokens": 2048},
    )

    mock_rag_orchestrator.query.assert_called_once_with(
        query="What is Paris?",
        k=10,
        max_tokens=2048,
    )


async def test_query_uses_default_k_value(client, mock_rag_orchestrator):
    """Endpoint should use k=10 as default if not provided."""
    await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )

    call_kwargs = mock_rag_orchestrator.query.call_args[1]
    assert call_kwargs["k"] == 10


async def test_query_uses_default_max_tokens(client, mock_rag_orchestrator):
    """Endpoint should use max_tokens=1024 as default if not provided."""
    await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )

    call_kwargs = mock_rag_orchestrator.query.call_args[1]
    assert call_kwargs["max_tokens"] == 1024


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

async def test_query_returns_400_on_empty_query(client):
    """Endpoint should return 422 if query is empty string (Pydantic validation)."""
    response = await client.post(
        "/query",
        json={"query": ""},
    )
    assert response.status_code == 422


async def test_query_returns_422_on_missing_query(client):
    """Endpoint should return 422 if query field is missing."""
    response = await client.post(
        "/query",
        json={},
    )
    assert response.status_code == 422


async def test_query_returns_422_on_invalid_k(client):
    """Endpoint should return 422 if k is out of valid range."""
    # k must be >= 1
    response = await client.post(
        "/query",
        json={"query": "What is Paris?", "k": 0},
    )
    assert response.status_code == 422

    # k must be <= 20
    response = await client.post(
        "/query",
        json={"query": "What is Paris?", "k": 25},
    )
    assert response.status_code == 422


async def test_query_returns_422_on_invalid_max_tokens(client):
    """Endpoint should return 422 if max_tokens is out of valid range."""
    # max_tokens must be >= 1
    response = await client.post(
        "/query",
        json={"query": "What is Paris?", "max_tokens": 0},
    )
    assert response.status_code == 422

    # max_tokens must be <= 4096
    response = await client.post(
        "/query",
        json={"query": "What is Paris?", "max_tokens": 5000},
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

async def test_query_returns_400_on_value_error(client, mock_rag_orchestrator):
    """Endpoint should return 400 if RAG orchestrator raises ValueError."""
    mock_rag_orchestrator.query.side_effect = ValueError("Invalid query parameter")

    response = await client.post(
        "/query",
        json={"query": "test"},
    )

    assert response.status_code == 400
    assert "Invalid query parameter" in response.json()["detail"]


async def test_query_returns_500_on_runtime_error(client, mock_rag_orchestrator):
    """Endpoint should return 500 if RAG orchestrator raises RuntimeError."""
    mock_rag_orchestrator.query.side_effect = RuntimeError("OpenSearch connection failed")

    response = await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )

    assert response.status_code == 500
    assert "RAG query failed" in response.json()["detail"]


async def test_query_returns_500_on_unexpected_error(client, mock_rag_orchestrator):
    """Endpoint should return 500 if RAG orchestrator raises unexpected exception."""
    mock_rag_orchestrator.query.side_effect = Exception("Unexpected error")

    response = await client.post(
        "/query",
        json={"query": "What is Paris?"},
    )

    assert response.status_code == 500
    assert "RAG query failed" in response.json()["detail"]


# ---------------------------------------------------------------------------
# Empty results
# ---------------------------------------------------------------------------

async def test_query_with_no_results(client, mock_rag_orchestrator):
    """Endpoint should return valid response even when no documents are found."""
    mock_rag_orchestrator.query.return_value = RAGResponse(
        query="What is the meaning of life?",
        answer="No relevant documents found in the knowledge base.",
        sources=[],
        model="claude-sonnet-4-5",
        usage=LLMUsage(tokens_input=0, tokens_output=0, model="claude-sonnet-4-5"),
    )

    response = await client.post(
        "/query",
        json={"query": "What is the meaning of life?"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "No relevant documents found in the knowledge base."
    assert data["sources"] == []


# ---------------------------------------------------------------------------
# Integration test with realistic flow
# ---------------------------------------------------------------------------

async def test_query_integration_with_multiple_sources(client, mock_rag_orchestrator):
    """Integration test: query with realistic multi-source response."""
    mock_rag_orchestrator.query.return_value = RAGResponse(
        query="How does RAG work?",
        answer=(
            "RAG (Retrieval Augmented Generation) works by first retrieving relevant "
            "documents from a knowledge base [1], then using those documents as context "
            "for an LLM to generate a grounded response [2]."
        ),
        sources=[
            SearchResult(
                chunk_id="rag-paper-0",
                document_id="paper-123",
                text="RAG retrieves documents using vector similarity search.",
                score=0.92,
                metadata={"filename": "rag_paper.pdf", "page": 3, "author": "Lewis et al."},
            ),
            SearchResult(
                chunk_id="rag-paper-1",
                document_id="paper-123",
                text="The retrieved context is injected into the LLM prompt.",
                score=0.88,
                metadata={"filename": "rag_paper.pdf", "page": 4, "author": "Lewis et al."},
            ),
            SearchResult(
                chunk_id="blog-post-0",
                document_id="blog-456",
                text="RAG helps reduce hallucination by grounding responses in source material.",
                score=0.85,
                metadata={"filename": "blog.txt", "url": "https://example.com/rag"},
            ),
        ],
        model="claude-sonnet-4-5",
        usage=LLMUsage(tokens_input=350, tokens_output=80, model="claude-sonnet-4-5"),
    )

    response = await client.post(
        "/query",
        json={"query": "How does RAG work?", "k": 3, "max_tokens": 512},
    )

    assert response.status_code == 200
    data = response.json()

    # Verify response structure
    assert data["query"] == "How does RAG work?"
    assert "Retrieval Augmented Generation" in data["answer"]
    assert len(data["sources"]) == 3
    assert data["model"] == "claude-sonnet-4-5"

    # Verify sources contain expected metadata
    assert data["sources"][0]["metadata"]["author"] == "Lewis et al."
    assert data["sources"][0]["score"] == 0.92
    assert data["sources"][2]["metadata"]["url"] == "https://example.com/rag"

    # Verify RAG orchestrator was called with correct parameters
    mock_rag_orchestrator.query.assert_called_once_with(
        query="How does RAG work?",
        k=3,
        max_tokens=512,
    )
