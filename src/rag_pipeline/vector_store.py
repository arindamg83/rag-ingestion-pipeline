"""OpenSearch vector store — index management, bulk upsert, and health check.

Uses the raw opensearch-py AsyncOpenSearch client for full control over
HNSW settings, bulk indexing, and error handling. Never use LangChain's
OpenSearchVectorSearch wrapper here.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any

from opensearchpy._async.client import AsyncOpenSearch


@dataclass
class ChunkVector:
    """A document chunk paired with its embedding vector.

    Args:
        chunk_id: Unique identifier for this chunk (e.g. ``{document_id}-{index}``).
        document_id: SHA-256 of the source document. Used for idempotency checks.
        text: The raw text of this chunk.
        vector: Embedding vector. Length must match the index dimensions.
        metadata: Arbitrary key/value pairs (filename, page number, etc.).
    """

    chunk_id: str
    document_id: str
    text: str
    vector: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """A search result with relevance score.

    Args:
        chunk_id: Unique identifier for this chunk.
        document_id: SHA-256 of the source document.
        text: The raw text of this chunk.
        score: Relevance score (higher is better). Range depends on similarity metric.
        metadata: Arbitrary key/value pairs (filename, page number, etc.).
    """

    chunk_id: str
    document_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _hit_to_search_result(source: dict[str, Any], score: float) -> SearchResult:
    """Unpack an OpenSearch `_source` dict + score into a SearchResult."""
    return SearchResult(
        chunk_id=source["chunk_id"],
        document_id=source["document_id"],
        text=source["text"],
        score=score,
        metadata=source.get("metadata", {}),
    )


class VectorStore:
    """Wraps AsyncOpenSearch with index management, upsert, and search.

    Args:
        client: An initialised AsyncOpenSearch instance.
        index_name: Target index (e.g. ``embeddings-1536``).
        dims: Embedding dimensions — must match the provider in use.
    """

    def __init__(self, client: AsyncOpenSearch, index_name: str, dims: int) -> None:
        self._client = client
        self._index_name = index_name
        self._dims = dims

    async def ensure_index(self) -> None:
        """Create the k-NN index if it does not already exist.

        Idempotent — safe to call on every startup. Uses HNSW with cosine
        similarity and 2 replica shards for high availability.
        """
        exists = await self._client.indices.exists(index=self._index_name)
        if exists:
            return

        body = {
            "settings": {
                "index": {
                    "knn": True,
                    "number_of_shards": 1,
                    "number_of_replicas": 2,
                }
            },
            "mappings": {
                "properties": {
                    "vector": {
                        "type": "knn_vector",
                        "dimension": self._dims,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "nmslib",
                        },
                    },
                    "chunk_id": {"type": "keyword"},
                    "document_id": {"type": "keyword"},
                    "text": {"type": "text"},
                    "metadata": {"type": "object", "enabled": True},
                }
            },
        }
        await self._client.indices.create(index=self._index_name, body=body)

    async def document_exists(self, document_id: str) -> bool:
        """Return True if any chunk for this document is already indexed.

        Used before embedding to avoid redundant API calls on re-ingestion.

        Args:
            document_id: SHA-256 of the source document content.
        """
        response = await self._client.search(
            index=self._index_name,
            body={"query": {"term": {"document_id": document_id}}, "size": 1},
            _source=False,
        )
        return response["hits"]["total"]["value"] > 0

    async def bulk_upsert(self, chunks: list[ChunkVector]) -> int:
        """Index chunks using upsert semantics (create or replace by chunk_id).

        Args:
            chunks: List of chunks with their embedding vectors.

        Returns:
            Number of chunks successfully indexed.

        Raises:
            RuntimeError: If OpenSearch reports any item-level errors.
        """
        # Batch upserts to stay under OpenSearch's coordinating-bytes limit
        # (~50 MB default). A 1536-dim float32 vector serializes to ~15 KB of
        # JSON, so 500 chunks per request keeps each call under ~10 MB.
        total = 0
        for start in range(0, len(chunks), 500):
            batch = chunks[start : start + 500]
            body: list[dict[str, Any]] = []
            for chunk in batch:
                body.append({"index": {"_index": self._index_name, "_id": chunk.chunk_id}})
                body.append({
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "text": chunk.text,
                    "vector": chunk.vector,
                    "metadata": chunk.metadata,
                })

            response = await self._client.bulk(body=body)

            if response["errors"]:
                failed = [
                    item["index"]
                    for item in response["items"]
                    if "error" in item.get("index", {})
                ]
                raise RuntimeError(f"bulk upsert failed for {len(failed)} item(s): {failed}")
            total += len(batch)

        return total

    async def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search for the k most similar chunks to the query embedding.

        Uses k-NN search with HNSW index and cosine similarity.

        Args:
            query_embedding: Embedding vector for the query. Must have length self._dims.
            k: Number of results to return. Defaults to 5.
            filter: Optional metadata filter (e.g., {"filename": "doc.pdf"}).

        Returns:
            List of SearchResult objects, ordered by descending relevance score.

        Raises:
            ValueError: If query_embedding dimensions don't match index dimensions.
            RuntimeError: If OpenSearch returns an error.
        """
        if len(query_embedding) != self._dims:
            raise ValueError(
                f"Query embedding has {len(query_embedding)} dimensions, "
                f"but index expects {self._dims}"
            )

        # Build k-NN query body
        body: dict[str, Any] = {
            "size": k,
            "_source": ["chunk_id", "document_id", "text", "metadata"],
            "query": {
                "knn": {
                    "vector": {
                        "vector": query_embedding,
                        "k": k,
                    }
                }
            },
        }

        # Add metadata filter if provided
        if filter:
            body["query"] = {
                "bool": {
                    "must": [body["query"]],
                    "filter": [{"term": {f"metadata.{key}": value}} for key, value in filter.items()],
                }
            }

        response = await self._client.search(index=self._index_name, body=body)
        return [
            _hit_to_search_result(hit["_source"], hit["_score"])
            for hit in response["hits"]["hits"]
        ]

    async def search_hybrid(
        self,
        query_text: str,
        query_embedding: list[float],
        k: int = 10,
    ) -> list[SearchResult]:
        """Fuse dense kNN and BM25 keyword search via Reciprocal Rank Fusion.

        Dense embeddings rank by semantic similarity; BM25 ranks by exact term
        match. RRF combines them by rank position (not raw score), avoiding the
        normalization problem of mixing cosine similarity with BM25 scores.

        Targets the failure pattern where dense retrieval grabs
        topically-adjacent-but-wrong chunks (e.g. "steerable antenna" for
        a question about "landing radar antenna position"). BM25 prefers the
        chunk with the exact lexical match.
        """
        if len(query_embedding) != self._dims:
            raise ValueError(
                f"Query embedding has {len(query_embedding)} dimensions, "
                f"but index expects {self._dims}"
            )

        candidate_size = max(2 * k, 20)
        dense_body: dict[str, Any] = {
            "size": candidate_size,
            "_source": ["chunk_id", "document_id", "text", "metadata"],
            "query": {
                "knn": {"vector": {"vector": query_embedding, "k": candidate_size}}
            },
        }
        bm25_body: dict[str, Any] = {
            "size": candidate_size,
            "_source": ["chunk_id", "document_id", "text", "metadata"],
            "query": {"match": {"text": query_text}},
        }

        dense_resp, bm25_resp = await asyncio.gather(
            self._client.search(index=self._index_name, body=dense_body),
            self._client.search(index=self._index_name, body=bm25_body),
        )

        # Equal-weight RRF (k_const=60) — the v1.3-tuned experiment showed
        # down-weighting BM25 (0.7/0.3) was worse than 1:1 on this corpus.
        rrf_k = 60
        scores: dict[str, float] = {}
        sources: dict[str, dict[str, Any]] = {}
        for hits in (dense_resp["hits"]["hits"], bm25_resp["hits"]["hits"]):
            for rank, hit in enumerate(hits):
                source = hit["_source"]
                cid = source["chunk_id"]
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
                sources.setdefault(cid, source)

        ranked = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:k]
        return [
            _hit_to_search_result(sources[cid], scores[cid])
            for cid in ranked
        ]

    async def health(self) -> bool:
        """Return True if OpenSearch is reachable, False otherwise."""
        try:
            return await self._client.ping()
        except Exception:
            return False

    async def count_documents(self) -> int:
        """Return the total number of indexed chunks in this index.

        Uses the OpenSearch ``_count`` API. Returns 0 if the index is empty or
        the count field is missing from the response.
        """
        response = await self._client.count(index=self._index_name)
        return int(response.get("count", 0))
