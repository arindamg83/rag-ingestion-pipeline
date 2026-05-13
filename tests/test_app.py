"""Tests for app.py — FastAPI endpoints: /ingest, /ingest/{job_id}, /health."""

import pytest
from httpx import ASGITransport, AsyncClient
from unittest.mock import AsyncMock

from rag_pipeline.app import create_app
from rag_pipeline.queue import JobResult, JobStatus


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_queue():
    queue = AsyncMock()
    queue.enqueue.return_value = "job-123"
    queue.get_status.return_value = JobResult(
        status=JobStatus.COMPLETE,
        document_id="abc",
        chunk_count=5,
        provider="Local all-MiniLM-L6-v2",
    )
    return queue


@pytest.fixture
def mock_store():
    store = AsyncMock()
    store.health.return_value = True
    return store


@pytest.fixture
def app(mock_queue, mock_store):
    return create_app(queue=mock_queue, store=mock_store)


@pytest.fixture
async def client(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


# ---------------------------------------------------------------------------
# POST /ingest
# ---------------------------------------------------------------------------

async def test_ingest_returns_202(client):
    response = await client.post(
        "/ingest",
        files={"file": ("doc.txt", b"Hello world", "text/plain")},
    )
    assert response.status_code == 202


async def test_ingest_returns_job_id(client):
    response = await client.post(
        "/ingest",
        files={"file": ("doc.txt", b"Hello world", "text/plain")},
    )
    assert response.json()["job_id"] == "job-123"


async def test_ingest_calls_enqueue_with_file_content(client, mock_queue):
    await client.post(
        "/ingest",
        files={"file": ("report.txt", b"the content", "text/plain")},
    )
    mock_queue.enqueue.assert_called_once_with(b"the content", "report.txt")


async def test_ingest_without_file_returns_422(client):
    response = await client.post("/ingest")
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /ingest/{job_id}
# ---------------------------------------------------------------------------

async def test_get_job_status_returns_200(client):
    response = await client.get("/ingest/job-123")
    assert response.status_code == 200


async def test_get_job_status_returns_status_field(client):
    response = await client.get("/ingest/job-123")
    assert response.json()["status"] == "complete"


async def test_get_job_status_returns_chunk_count(client):
    response = await client.get("/ingest/job-123")
    assert response.json()["chunk_count"] == 5


async def test_get_job_status_returns_404_for_unknown_job(client, mock_queue):
    mock_queue.get_status.return_value = None
    response = await client.get("/ingest/nonexistent")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

async def test_health_returns_200(client):
    response = await client.get("/health")
    assert response.status_code == 200


async def test_health_reports_opensearch_ok(client):
    response = await client.get("/health")
    assert response.json()["opensearch"] == "ok"


async def test_health_reports_opensearch_error_when_unreachable(client, mock_store):
    mock_store.health.return_value = False
    response = await client.get("/health")
    assert response.json()["opensearch"] == "error"


async def test_health_returns_200_even_when_degraded(client, mock_store):
    """Health endpoint should always respond — callers inspect the body for status."""
    mock_store.health.return_value = False
    response = await client.get("/health")
    assert response.status_code == 200
