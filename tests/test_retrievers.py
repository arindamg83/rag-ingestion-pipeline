"""Tests for the Retriever abstraction and its dense/hybrid implementations.

Two test layers:
- Mock-based unit tests for each retriever and the RRF math (this file).
- Real-OpenSearch integration tests (in test_integration.py).
"""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock

from rag_pipeline.retrievers import build_retriever
from rag_pipeline.retrievers.dense import DenseRetriever
from rag_pipeline.retrievers.hybrid import HybridRetriever, _rrf_fuse
from rag_pipeline.vector_store import SearchResult


def _result(chunk_id: str, score: float = 1.0, text: str = "x") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id, document_id=chunk_id.split("-")[0],
        text=text, score=score, metadata={},
    )


@pytest.fixture
def mock_embedding_provider():
    p = MagicMock()
    p.embed.return_value = [[0.1] * 8]
    return p


# ---------------------------------------------------------------------------
# DenseRetriever
# ---------------------------------------------------------------------------

async def test_dense_embeds_then_searches(mock_embedding_provider):
    """DenseRetriever embeds the query then calls vector_store.search."""
    store = AsyncMock()
    store.search.return_value = [_result("doc1-0")]

    retriever = DenseRetriever(mock_embedding_provider, store)
    results = await retriever.search("hello", k=3)

    mock_embedding_provider.embed.assert_called_once_with(["hello"])
    args, kwargs = store.search.call_args
    assert args[0] == [0.1] * 8  # embedding passed positionally
    assert kwargs["k"] == 3
    assert results[0].chunk_id == "doc1-0"


async def test_dense_propagates_search_error(mock_embedding_provider):
    """Underlying search errors propagate (caller wraps them)."""
    store = AsyncMock()
    store.search.side_effect = ConnectionError("OpenSearch down")

    retriever = DenseRetriever(mock_embedding_provider, store)
    with pytest.raises(ConnectionError):
        await retriever.search("q", k=5)


# ---------------------------------------------------------------------------
# HybridRetriever — orchestration
# ---------------------------------------------------------------------------

async def test_hybrid_runs_dense_and_bm25_in_parallel(mock_embedding_provider):
    """HybridRetriever fires dense + BM25 via asyncio.gather (parallel)."""
    store = AsyncMock()
    store.search.return_value = [_result("d-0"), _result("d-1")]
    store.search_bm25.return_value = [_result("b-0"), _result("b-1")]

    retriever = HybridRetriever(mock_embedding_provider, store)
    await retriever.search("query text", k=5)

    store.search.assert_called_once()
    store.search_bm25.assert_called_once()
    # candidate_size = max(2*k, 20) = 20 for k=5
    assert store.search.call_args.kwargs["k"] == 20
    assert store.search_bm25.call_args.kwargs["k"] == 20
    # BM25 receives the raw query text, not the embedding
    assert store.search_bm25.call_args.args[0] == "query text"


async def test_hybrid_oversamples_when_k_is_large(mock_embedding_provider):
    """For k > 10, candidate_size grows to 2*k (not capped)."""
    store = AsyncMock()
    store.search.return_value = []
    store.search_bm25.return_value = []

    retriever = HybridRetriever(mock_embedding_provider, store)
    await retriever.search("q", k=15)

    assert store.search.call_args.kwargs["k"] == 30  # 2*15
    assert store.search_bm25.call_args.kwargs["k"] == 30


# ---------------------------------------------------------------------------
# RRF math
# ---------------------------------------------------------------------------

def test_rrf_fuses_two_disjoint_lists():
    """Disjoint lists merge; rank 1 in each list scores highest."""
    a = [_result("a-0"), _result("a-1")]
    b = [_result("b-0"), _result("b-1")]

    fused = _rrf_fuse(a, b, k=4)
    ids = [r.chunk_id for r in fused]
    # All four returned, a-0 and b-0 (rank 1 each) tied at top
    assert set(ids) == {"a-0", "a-1", "b-0", "b-1"}
    # Tied items keep stable insertion order from dense-first iteration
    assert ids[:2] in (["a-0", "b-0"], ["b-0", "a-0"])


def test_rrf_overlapping_items_score_higher_than_singletons():
    """A chunk in both lists beats a chunk in only one — RRF's point."""
    a = [_result("shared"), _result("a-only")]
    b = [_result("shared"), _result("b-only")]

    fused = _rrf_fuse(a, b, k=3)
    assert fused[0].chunk_id == "shared"  # in both -> highest fused score


def test_rrf_truncates_to_k():
    """Output length = k, not len(input)."""
    a = [_result(f"a-{i}") for i in range(5)]
    b = [_result(f"b-{i}") for i in range(5)]

    fused = _rrf_fuse(a, b, k=3)
    assert len(fused) == 3


def test_rrf_uses_fused_score_not_input_score():
    """SearchResult.score in output reflects the fused score, not the input list's score.

    Downstream consumers ranking by score must see the fusion verdict.
    """
    a = [_result("only-a", score=0.99)]
    b = [_result("only-a", score=0.01)]

    fused = _rrf_fuse(a, b, k=1)
    # Both at rank 0: 2 * 1/(60+1) = 0.0327...
    assert fused[0].score == pytest.approx(2.0 / 61, rel=1e-6)


def test_rrf_empty_inputs():
    """Empty inputs return empty output without raising."""
    assert _rrf_fuse([], [], k=5) == []
    assert _rrf_fuse([_result("a")], [], k=5)[0].chunk_id == "a"


# ---------------------------------------------------------------------------
# build_retriever factory
# ---------------------------------------------------------------------------

def test_build_retriever_dense(mock_embedding_provider):
    r = build_retriever("dense", mock_embedding_provider, AsyncMock())
    assert isinstance(r, DenseRetriever)


def test_build_retriever_hybrid(mock_embedding_provider):
    r = build_retriever("hybrid", mock_embedding_provider, AsyncMock())
    assert isinstance(r, HybridRetriever)


def test_build_retriever_unknown_raises(mock_embedding_provider):
    with pytest.raises(ValueError, match="Unknown retrieval_mode"):
        build_retriever("magic", mock_embedding_provider, AsyncMock())  # type: ignore[arg-type]
