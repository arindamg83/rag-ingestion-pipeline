"""Core ingestion pipeline: load → chunk → embed → store.

Each step is a discrete async function. The embed step uses tenacity for
retry/fallback so transient provider errors do not fail the job.
"""

import asyncio
import hashlib
import io
import logging
from dataclasses import dataclass

import pypdf
from tenacity import retry, stop_after_attempt, wait_exponential

from chunkers.base import BaseChunker
from cost_estimation import log_cost_estimate
from embedding_providers.base import EmbeddingProvider
from vector_store import ChunkVector, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Outcome of a single document ingestion run.

    Args:
        document_id: SHA-256 of the source document bytes.
        chunk_count: Number of chunks stored. Zero if already_existed is True.
        provider: Human-readable provider name (e.g. ``Local all-MiniLM-L6-v2``).
        already_existed: True if the document was already indexed — no work done.
    """

    document_id: str
    chunk_count: int
    provider: str
    already_existed: bool


def compute_document_id(content: bytes) -> str:
    """Return the SHA-256 hex digest of raw file bytes.

    Used as a deterministic, content-addressed document identifier for
    idempotency checks before embedding.

    Args:
        content: Raw bytes of the uploaded file.
    """
    return hashlib.sha256(content).hexdigest()


def load_document(content: bytes, filename: str) -> str:
    """Extract plain text from file bytes.

    Supports PDF (via pypdf), plain text, and CSV. Unknown extensions are
    treated as plain text with UTF-8 decoding.

    Args:
        content: Raw file bytes.
        filename: Original filename — used to determine file type by extension.
    """
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"
    if ext == "pdf":
        reader = pypdf.PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return content.decode("utf-8", errors="replace")


async def ingest(
    content: bytes,
    filename: str,
    store: VectorStore,
    provider: EmbeddingProvider,
    chunker: BaseChunker,
) -> IngestionResult:
    """Run the full ingestion pipeline for a single document.

    Pipeline steps:
        1. Compute SHA-256 document_id from raw bytes.
        2. Check OpenSearch — return early if already indexed (idempotent).
        3. Extract text from file bytes.
        4. Chunk text using the configured strategy.
        5. Embed chunks with retry/backoff on transient provider errors.
        6. Bulk-upsert ChunkVectors into OpenSearch.

    Args:
        content: Raw bytes of the uploaded document.
        filename: Original filename (used for extension detection and metadata).
        store: Initialised VectorStore to check existence and write vectors.
        provider: Embedding provider to generate vectors.
        chunker: Chunking strategy to split extracted text.

    Returns:
        IngestionResult with document_id, chunk_count, provider name, and
        a flag indicating whether the document was already present.
    """
    document_id = compute_document_id(content)

    if await store.document_exists(document_id):
        return IngestionResult(
            document_id=document_id,
            chunk_count=0,
            provider=provider.provider_name,
            already_existed=True,
        )

    text = load_document(content, filename)
    chunks = await chunker.achunk(text)

    # Log cost estimate before embedding
    log_cost_estimate(chunks, provider.provider_name, operation="chunk embedding")

    vectors = await _embed_with_retry(provider, chunks)

    chunk_vectors = [
        ChunkVector(
            chunk_id=f"{document_id}-{i}",
            document_id=document_id,
            text=chunk,
            vector=vector,
            metadata={"filename": filename, "chunk_index": i},
        )
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]

    await store.bulk_upsert(chunk_vectors)

    return IngestionResult(
        document_id=document_id,
        chunk_count=len(chunk_vectors),
        provider=provider.provider_name,
        already_existed=False,
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
async def _embed_with_retry(
    provider: EmbeddingProvider,
    texts: list[str],
) -> list[list[float]]:
    """Call provider.embed in a thread pool with up to 3 retries on failure.

    Runs the sync embed() call via asyncio.to_thread to avoid blocking the
    event loop. Tenacity retries with exponential backoff on any exception.

    Args:
        provider: Embedding provider with a sync embed() method.
        texts: List of text chunks to embed.
    """
    return await asyncio.to_thread(provider.embed, texts)
