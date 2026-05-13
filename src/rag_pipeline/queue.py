"""Async job queue for document ingestion.

LocalQueue runs jobs as asyncio background tasks — suitable for local
development and single-instance deployments.

For production, swap LocalQueue for SQSQueue (same interface, backed by
AWS SQS). The FastAPI app only depends on the enqueue/get_status interface,
so the swap is transparent.
"""

import asyncio
import uuid
from dataclasses import dataclass
from enum import Enum

from rag_pipeline.chunkers.base import BaseChunker
from rag_pipeline.config import Settings
from rag_pipeline.embedding_providers.base import EmbeddingProvider
from rag_pipeline.pipeline import IngestionResult, ingest
from rag_pipeline.vector_store import VectorStore


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class JobResult:
    """Current state of an ingestion job.

    Args:
        status: Lifecycle stage of the job.
        document_id: SHA-256 of the source document. Set on completion.
        chunk_count: Number of chunks stored. Set on completion.
        provider: Embedding provider name. Set on completion.
        error: Error message. Set on failure.
    """

    status: JobStatus
    document_id: str | None = None
    chunk_count: int | None = None
    provider: str | None = None
    error: str | None = None


class LocalQueue:
    """In-process job queue backed by asyncio tasks.

    Suitable for local development. Each enqueued job becomes a background
    asyncio task that runs the full ingestion pipeline.

    Args:
        store: Initialised VectorStore for vector writes.
        provider: Embedding provider to generate vectors.
        chunker: Chunking strategy for splitting document text.
        settings: Configuration settings for loaders (audio, image).
    """

    def __init__(
        self,
        store: VectorStore,
        provider: EmbeddingProvider,
        chunker: BaseChunker,
        settings: Settings,
    ) -> None:
        self._store = store
        self._provider = provider
        self._chunker = chunker
        self._settings = settings
        self._jobs: dict[str, JobResult] = {}

    async def enqueue(self, content: bytes, filename: str) -> str:
        """Accept a document and schedule ingestion as a background task.

        Args:
            content: Raw file bytes.
            filename: Original filename (used for extension and metadata).

        Returns:
            A unique job_id string for polling via get_status().
        """
        job_id = str(uuid.uuid4())
        self._jobs[job_id] = JobResult(status=JobStatus.QUEUED)
        asyncio.create_task(self._process(job_id, content, filename))
        return job_id

    async def get_status(self, job_id: str) -> JobResult | None:
        """Return the current state of a job, or None if not found.

        Args:
            job_id: ID returned by enqueue().
        """
        return self._jobs.get(job_id)

    async def _process(self, job_id: str, content: bytes, filename: str) -> None:
        self._jobs[job_id] = JobResult(status=JobStatus.PROCESSING)
        try:
            result: IngestionResult = await ingest(
                content, filename, self._store, self._provider, self._chunker, self._settings
            )
            self._jobs[job_id] = JobResult(
                status=JobStatus.COMPLETE,
                document_id=result.document_id,
                chunk_count=result.chunk_count,
                provider=result.provider,
            )
        except Exception as exc:
            self._jobs[job_id] = JobResult(
                status=JobStatus.FAILED,
                error=str(exc),
            )
