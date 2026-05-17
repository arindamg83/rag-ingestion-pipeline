"""Integration tests — exercise real components against a live OpenSearch.

Skipped by default. Run explicitly with:

    docker-compose up -d
    pytest tests/test_integration.py -m integration -v

These tests are the safety net that mocked unit tests cannot provide:
- Real `LocalProvider` (sentence-transformers) → real embedding shapes & dims
- Real `VectorStore` against `localhost:9200` → real index, real k-NN ranking
- Real `RAGOrchestrator` (LLM mocked, since LLM calls cost money/keys)

If OpenSearch is unreachable, every test in this module is skipped — they do
not fail. Network-down should not turn a unit-test run red.
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest

# Mark every test in this file as an integration test.
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def opensearch_available() -> bool:
    """Detect whether the local OpenSearch service responds. Skip module if not."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(
            "http://localhost:9200/_cluster/health", timeout=2
        ) as r:
            return r.status == 200
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        return False


@pytest.fixture(scope="module", autouse=True)
def _require_opensearch(opensearch_available):
    if not opensearch_available:
        pytest.skip(
            "Integration tests require OpenSearch on localhost:9200. "
            "Run `docker-compose up -d` and retry."
        )


@pytest.fixture(scope="module")
def embedding_provider():
    """Real local embedding provider — no API key needed."""
    from rag_pipeline.embedding_providers.local_provider import LocalProvider

    return LocalProvider(model_name="all-MiniLM-L6-v2", expected_dimensions=384)


@pytest.fixture
async def vector_store(embedding_provider):
    """Real VectorStore against local OpenSearch. Uses a unique index per test."""
    from opensearchpy._async.client import AsyncOpenSearch

    from rag_pipeline.vector_store import VectorStore

    index_name = f"test-integration-{uuid.uuid4().hex[:8]}"
    client = AsyncOpenSearch(hosts=["http://localhost:9200"])
    store = VectorStore(client=client, index_name=index_name, dims=384)
    await store.ensure_index()
    yield store
    # Cleanup — drop the test index so we do not pile them up.
    try:
        await client.indices.delete(index=index_name)
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Test 1: Real embed → real vector store → real search returns relevant chunks
# ---------------------------------------------------------------------------

async def test_search_finds_semantically_similar_chunks(vector_store, embedding_provider):
    """End-to-end: ingest 3 documents, query for one, verify the right one ranks first.

    This catches embedding/vector-store dimension mismatches and HNSW config bugs
    that mocked unit tests cannot detect.
    """
    from rag_pipeline.vector_store import ChunkVector

    docs = [
        ("paris", "The Eiffel Tower is located in Paris, France. It is a famous landmark."),
        ("tokyo", "Tokyo is the capital of Japan, known for its bustling Shibuya district."),
        ("amazon", "The Amazon rainforest spans across multiple South American countries."),
    ]

    chunks = []
    for doc_id, text in docs:
        vec = embedding_provider.embed([text])[0]
        chunks.append(
            ChunkVector(
                chunk_id=f"{doc_id}-0",
                document_id=doc_id,
                text=text,
                vector=vec,
                metadata={"filename": f"{doc_id}.txt"},
            )
        )

    await vector_store.bulk_upsert(chunks)
    # Refresh so newly indexed docs are visible to search immediately.
    await vector_store._client.indices.refresh(index=vector_store._index_name)

    # Query about Paris — top hit should be the Paris doc.
    query_vec = embedding_provider.embed(["What landmark is in Paris?"])[0]
    results = await vector_store.search(query_vec, k=3)

    assert len(results) == 3
    assert results[0].document_id == "paris"
    # Scores should be descending.
    assert results[0].score >= results[1].score >= results[2].score


# ---------------------------------------------------------------------------
# Test 2: RAGOrchestrator end-to-end with real embed + search, mocked LLM
# ---------------------------------------------------------------------------

async def test_rag_orchestrator_end_to_end(vector_store, embedding_provider):
    """Real embedding + real vector search, with a mock LLM (so no API key needed).

    Verifies that:
    - Query embeddings have correct shape (would crash if mock returned wrong shape)
    - Retrieved sources are passed correctly to the prompt
    - RAGResponse contains the source attribution
    """
    from rag_pipeline.rag import RAGOrchestrator
    from rag_pipeline.vector_store import ChunkVector

    # Ingest a single fact.
    text = "The boiling point of water at sea level is 100 degrees Celsius."
    vec = embedding_provider.embed([text])[0]
    await vector_store.bulk_upsert(
        [
            ChunkVector(
                chunk_id="phys-0",
                document_id="phys",
                text=text,
                vector=vec,
                metadata={"filename": "physics.txt"},
            )
        ]
    )
    await vector_store._client.indices.refresh(index=vector_store._index_name)

    # Mock LLM — verify it receives the retrieved context, then return a canned answer.
    from rag_pipeline.llm_providers.base import LLMUsage

    llm = MagicMock()
    llm.model = "test-llm"
    llm.generate_with_usage.return_value = (
        "Water boils at 100°C [1].",
        LLMUsage(tokens_input=50, tokens_output=10, model="test-llm"),
    )

    from rag_pipeline.retrievers.dense import DenseRetriever

    rag = RAGOrchestrator(
        retriever=DenseRetriever(embedding_provider, vector_store),
        llm_provider=llm,
    )

    response = await rag.query("At what temperature does water boil?", k=1)

    assert response.answer == "Water boils at 100°C [1]."
    assert len(response.sources) == 1
    assert response.sources[0].document_id == "phys"
    # The LLM saw the actual retrieved text in its prompt — not a mock placeholder.
    prompt_arg = llm.generate_with_usage.call_args[0][0]
    assert "boiling point of water" in prompt_arg.lower()


# ---------------------------------------------------------------------------
# Test 3: Returns "no results" path when nothing matches
# ---------------------------------------------------------------------------

async def test_rag_query_returns_no_results_message_for_empty_index(
    vector_store, embedding_provider
):
    """When the index is empty, the orchestrator should short-circuit with a
    friendly message and never call the LLM (saves cost and avoids hallucinations)."""
    from rag_pipeline.rag import NO_RESULTS_MESSAGE, RAGOrchestrator

    llm = MagicMock()
    llm.model = "test-llm"

    from rag_pipeline.retrievers.dense import DenseRetriever

    rag = RAGOrchestrator(
        retriever=DenseRetriever(embedding_provider, vector_store),
        llm_provider=llm,
    )

    response = await rag.query("any question at all", k=5)

    assert response.answer == NO_RESULTS_MESSAGE
    assert response.sources == []
    llm.generate.assert_not_called()


# ---------------------------------------------------------------------------
# Test 4: Idempotent upsert via SHA-256 dedup
# ---------------------------------------------------------------------------

async def test_bulk_upsert_overwrites_same_chunk_id(vector_store, embedding_provider):
    """Re-upserting with the same chunk_id should overwrite, not duplicate."""
    from rag_pipeline.vector_store import ChunkVector

    vec = embedding_provider.embed(["hello world"])[0]
    chunk_v1 = ChunkVector(
        chunk_id="dedup-test-0",
        document_id="dedup-test",
        text="hello world",
        vector=vec,
        metadata={"version": 1},
    )
    chunk_v2 = ChunkVector(
        chunk_id="dedup-test-0",  # same chunk_id
        document_id="dedup-test",
        text="hello world",
        vector=vec,
        metadata={"version": 2},
    )

    await vector_store.bulk_upsert([chunk_v1])
    await vector_store.bulk_upsert([chunk_v2])
    await vector_store._client.indices.refresh(index=vector_store._index_name)

    results = await vector_store.search(vec, k=10)
    assert len(results) == 1
    assert results[0].metadata["version"] == 2  # latest version wins


# ---------------------------------------------------------------------------
# Test 5: Streaming yields prelude then content (real components)
# ---------------------------------------------------------------------------

async def test_rag_stream_yields_prelude_then_content(vector_store, embedding_provider):
    """Stream should yield exactly one RAGStreamPrelude then content chunks.

    Uses a stub LLM whose stream() yields known chunks — verifies the orchestrator
    composes prelude + chunks correctly with real retrieval underneath.
    """
    from rag_pipeline.rag import RAGOrchestrator, RAGStreamPrelude
    from rag_pipeline.vector_store import ChunkVector

    text = "Mount Everest is the tallest mountain on Earth at 8,849 meters."
    vec = embedding_provider.embed([text])[0]
    await vector_store.bulk_upsert(
        [
            ChunkVector(
                chunk_id="geo-0",
                document_id="geo",
                text=text,
                vector=vec,
                metadata={"filename": "geography.txt"},
            )
        ]
    )
    await vector_store._client.indices.refresh(index=vector_store._index_name)

    class StubLLM:
        model = "stub"

        def generate(self, prompt: str, max_tokens: int = 1024) -> str:
            return ""

        async def stream(self, prompt, max_tokens=1024):
            for word in ["Mount", " Everest", " is", " tall."]:
                yield word

    from rag_pipeline.retrievers.dense import DenseRetriever

    rag = RAGOrchestrator(
        retriever=DenseRetriever(embedding_provider, vector_store),
        llm_provider=StubLLM(),
    )

    items = [item async for item in rag.stream("How tall is Everest?", k=1)]

    assert isinstance(items[0], RAGStreamPrelude)
    assert items[0].sources[0].document_id == "geo"
    assert items[1:] == ["Mount", " Everest", " is", " tall."]


# ---------------------------------------------------------------------------
# Test 6: HybridRetriever against real OpenSearch (BM25 + dense + RRF)
# ---------------------------------------------------------------------------

async def test_hybrid_retriever_against_real_index(vector_store, embedding_provider):
    """End-to-end: ingest several chunks, run HybridRetriever, assert it merges
    BM25 + dense hits.

    Defends against OpenSearch query-syntax drift: if the bool/should/
    match_phrase contract or the analyzed `text` field changes, this test
    catches it where unit tests with mocks cannot.
    """
    from rag_pipeline.retrievers.hybrid import HybridRetriever
    from rag_pipeline.vector_store import ChunkVector

    # Three chunks: one a clear exact-term match for "BM25", one semantically
    # near "vector search", and one unrelated. BM25 should surface the first;
    # dense should surface the second; hybrid should produce a useful union.
    chunks = [
        ("bm25-0", "BM25 is a sparse keyword retrieval algorithm using TF-IDF."),
        ("dense-0", "Embedding vectors enable similarity search across documents."),
        ("unrel-0", "Quokkas are small marsupials native to Western Australia."),
    ]
    vectors = embedding_provider.embed([c[1] for c in chunks])
    await vector_store.bulk_upsert(
        [
            ChunkVector(
                chunk_id=cid,
                document_id=cid.split("-")[0],
                text=text,
                vector=vec,
                metadata={},
            )
            for (cid, text), vec in zip(chunks, vectors)
        ]
    )
    await vector_store._client.indices.refresh(index=vector_store._index_name)

    retriever = HybridRetriever(embedding_provider, vector_store)
    results = await retriever.search("BM25 keyword search algorithm", k=3)

    ids = [r.chunk_id for r in results]
    # bm25-0 is the exact-term match and must appear (the property dense alone
    # would not guarantee on a corpus this small).
    assert "bm25-0" in ids
    # Unrelated content must NOT lead.
    assert ids[0] != "unrel-0"
    # All returned scores are fused RRF scores (small positive numbers).
    for r in results:
        assert 0 < r.score < 1
