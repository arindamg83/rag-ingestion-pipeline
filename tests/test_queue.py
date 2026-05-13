"""Tests for queue.py — job lifecycle, status tracking, and error handling."""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from rag_pipeline.config import Settings
from rag_pipeline.queue import JobStatus, LocalQueue


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_settings():
    return Settings()


@pytest.fixture
def mock_store():
    return AsyncMock()


@pytest.fixture
def mock_provider():
    return MagicMock()


@pytest.fixture
def mock_chunker():
    return AsyncMock()


@pytest.fixture
def queue(mock_store, mock_provider, mock_chunker, mock_settings):
    return LocalQueue(store=mock_store, provider=mock_provider, chunker=mock_chunker, settings=mock_settings)


# ---------------------------------------------------------------------------
# enqueue
# ---------------------------------------------------------------------------

async def test_enqueue_returns_a_job_id(queue):
    job_id = await queue.enqueue(b"content", "doc.txt")
    assert isinstance(job_id, str)
    assert len(job_id) > 0


async def test_enqueue_returns_unique_ids(queue):
    id1 = await queue.enqueue(b"content", "a.txt")
    id2 = await queue.enqueue(b"content", "b.txt")
    assert id1 != id2


# ---------------------------------------------------------------------------
# get_status
# ---------------------------------------------------------------------------

async def test_get_status_returns_none_for_unknown_job(queue):
    assert await queue.get_status("nonexistent") is None


async def test_get_status_returns_queued_immediately_after_enqueue(queue):
    async def slow_ingest(*_args, **_kwargs):
        await asyncio.sleep(10)

    with patch("rag_pipeline.queue.ingest", new=slow_ingest):
        job_id = await queue.enqueue(b"content", "doc.txt")
        result = await queue.get_status(job_id)
    assert result.status in (JobStatus.QUEUED, JobStatus.PROCESSING)


async def test_get_status_returns_complete_after_successful_processing(queue):
    from rag_pipeline.pipeline import IngestionResult
    mock_result = IngestionResult(
        document_id="abc123",
        chunk_count=3,
        provider="Local all-MiniLM-L6-v2",
        already_existed=False,
    )
    with patch("rag_pipeline.queue.ingest", new=AsyncMock(return_value=mock_result)):
        job_id = await queue.enqueue(b"content", "doc.txt")
        await asyncio.sleep(0.05)  # let the background task run
        result = await queue.get_status(job_id)
    assert result.status == JobStatus.COMPLETE
    assert result.chunk_count == 3
    assert result.provider == "Local all-MiniLM-L6-v2"


async def test_get_status_returns_failed_when_pipeline_raises(queue):
    with patch("rag_pipeline.queue.ingest", new=AsyncMock(side_effect=RuntimeError("disk full"))):
        job_id = await queue.enqueue(b"content", "doc.txt")
        await asyncio.sleep(0.05)
        result = await queue.get_status(job_id)
    assert result.status == JobStatus.FAILED
    assert "disk full" in result.error


async def test_complete_result_includes_document_id(queue):
    from rag_pipeline.pipeline import IngestionResult
    mock_result = IngestionResult(
        document_id="deadbeef",
        chunk_count=1,
        provider="OpenAI",
        already_existed=False,
    )
    with patch("rag_pipeline.queue.ingest", new=AsyncMock(return_value=mock_result)):
        job_id = await queue.enqueue(b"content", "doc.txt")
        await asyncio.sleep(0.05)
        result = await queue.get_status(job_id)
    assert result.document_id == "deadbeef"
