"""Tests for rag.py — RAG orchestrator query and streaming flow.

Tests the public contract of RAGOrchestrator (`query()` and `stream()`).
Internal helpers like `_format_context` and `_build_prompt` are intentionally
not tested directly — their behaviour is covered through the public methods.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from rag_pipeline.llm_providers.base import LLMUsage
from rag_pipeline.rag import NO_RESULTS_MESSAGE, RAGOrchestrator, RAGResponse, RAGStreamPrelude
from rag_pipeline.vector_store import SearchResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_retriever():
    """Mock retriever returning two scored results by default.

    The orchestrator depends on the Retriever abstraction (not on the embedding
    provider or vector store directly), so tests inject a single mock here.
    """
    retriever = AsyncMock()
    retriever.search.return_value = [
        SearchResult(
            chunk_id="doc1-0",
            document_id="doc1",
            text="The capital of France is Paris.",
            score=0.95,
            metadata={"filename": "geography.txt", "page": 1},
        ),
        SearchResult(
            chunk_id="doc2-0",
            document_id="doc2",
            text="Paris is known for the Eiffel Tower.",
            score=0.87,
            metadata={"filename": "tourism.txt", "page": 3},
        ),
    ]
    return retriever


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider for synchronous generation.

    generate_with_usage() is what RAGOrchestrator actually calls — it returns
    a (text, LLMUsage) tuple so cost can be tracked end-to-end.
    """
    provider = MagicMock()
    provider.model = "claude-sonnet-4-5"
    provider.generate_with_usage.return_value = (
        "Paris is the capital of France [1][2].",
        LLMUsage(tokens_input=120, tokens_output=15, model="claude-sonnet-4-5"),
    )
    return provider


@pytest.fixture
def orchestrator(mock_retriever, mock_llm_provider):
    return RAGOrchestrator(
        retriever=mock_retriever,
        llm_provider=mock_llm_provider,
    )


# ---------------------------------------------------------------------------
# query() — happy path
# ---------------------------------------------------------------------------

async def test_query_returns_rag_response_with_sources(orchestrator):
    """A successful query yields a RAGResponse populated from all three providers."""
    result = await orchestrator.query("What is the capital of France?")

    assert isinstance(result, RAGResponse)
    assert result.query == "What is the capital of France?"
    assert result.answer == "Paris is the capital of France [1][2]."
    assert len(result.sources) == 2
    assert result.sources[0].text == "The capital of France is Paris."
    assert result.model == "claude-sonnet-4-5"


async def test_query_returns_usage_metadata(orchestrator):
    """Token usage from the LLM call surfaces in the RAGResponse so agents
    can track costs without bypassing the service boundary."""
    result = await orchestrator.query("What is the capital of France?")

    assert result.usage.tokens_input == 120
    assert result.usage.tokens_output == 15
    assert result.usage.model == "claude-sonnet-4-5"


async def test_query_returns_zero_usage_when_no_results(orchestrator, mock_retriever):
    """When no documents match, no LLM call is made — usage is zero, not None."""
    mock_retriever.search.return_value = []

    result = await orchestrator.query("nothing matches this")

    assert result.usage.tokens_input == 0
    assert result.usage.tokens_output == 0
    assert result.usage.model == "claude-sonnet-4-5"


async def test_query_passes_k_to_retriever(orchestrator, mock_retriever):
    """The `k` parameter is forwarded to the retriever unchanged."""
    await orchestrator.query("test", k=7)

    _, kwargs = mock_retriever.search.call_args
    assert kwargs["k"] == 7


async def test_query_passes_max_tokens_to_llm(orchestrator, mock_llm_provider):
    """The `max_tokens` parameter reaches the LLM provider."""
    await orchestrator.query("test", max_tokens=512)

    # generate_with_usage() is invoked via asyncio.to_thread(func, prompt, max_tokens) — positional.
    args = mock_llm_provider.generate_with_usage.call_args[0]
    assert 512 in args  # max_tokens is the second positional argument


async def test_query_prompt_contains_query_and_context(orchestrator, mock_llm_provider):
    """The LLM receives a prompt that contains both the query and retrieved context.

    Asserts on structural properties (query text, retrieved chunks, source numbering)
    rather than the exact prompt template — so prompt tuning does not break tests.
    """
    await orchestrator.query("Where is Paris?")

    prompt = mock_llm_provider.generate_with_usage.call_args[0][0]
    assert "Where is Paris?" in prompt
    assert "The capital of France is Paris." in prompt
    assert "Paris is known for the Eiffel Tower." in prompt
    # Source numbering is a contract — clients see [1], [2] in answers.
    assert "[1]" in prompt
    assert "[2]" in prompt


# ---------------------------------------------------------------------------
# query() — input validation
# ---------------------------------------------------------------------------

async def test_query_rejects_empty_string(orchestrator):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        await orchestrator.query("")


async def test_query_rejects_whitespace_only(orchestrator):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        await orchestrator.query("   \n\t  ")


async def test_query_rejects_zero_k(orchestrator):
    with pytest.raises(ValueError, match="k must be positive"):
        await orchestrator.query("test", k=0)


async def test_query_rejects_negative_k(orchestrator):
    with pytest.raises(ValueError, match="k must be positive"):
        await orchestrator.query("test", k=-5)


# ---------------------------------------------------------------------------
# query() — error handling
# ---------------------------------------------------------------------------

async def test_query_wraps_retrieval_failure(orchestrator, mock_retriever):
    """Retriever errors surface as RuntimeError naming the failed step.

    The retriever encapsulates both the embedding step and the index search,
    so any failure inside (embedding API down, OpenSearch down, RRF bug)
    bubbles up through the same wrap-and-raise here.
    """
    mock_retriever.search.side_effect = ConnectionError("OpenSearch down")

    with pytest.raises(RuntimeError, match="Failed to retrieve from index"):
        await orchestrator.query("test")


async def test_query_wraps_llm_generation_failure(orchestrator, mock_llm_provider):
    mock_llm_provider.generate_with_usage.side_effect = RuntimeError("Rate limit exceeded")

    with pytest.raises(RuntimeError, match="Failed to generate LLM response"):
        await orchestrator.query("test")


# ---------------------------------------------------------------------------
# query() — empty results
# ---------------------------------------------------------------------------

async def test_query_returns_no_results_message_when_search_empty(orchestrator, mock_retriever):
    mock_retriever.search.return_value = []

    result = await orchestrator.query("nothing matches this")

    assert result.answer == NO_RESULTS_MESSAGE
    assert result.sources == []
    assert result.model == "claude-sonnet-4-5"


async def test_query_skips_llm_when_no_results(
    orchestrator, mock_retriever, mock_llm_provider
):
    """No results → no LLM call. Saves cost and avoids hallucinations."""
    mock_retriever.search.return_value = []

    await orchestrator.query("nothing matches this")

    mock_llm_provider.generate_with_usage.assert_not_called()


# ---------------------------------------------------------------------------
# stream() — happy path
# ---------------------------------------------------------------------------

async def test_stream_yields_prelude_then_chunks(orchestrator, mock_llm_provider):
    """Stream emits a single prelude (sources + model) followed by content chunks."""

    async def fake_stream(prompt, max_tokens):
        for word in ["Paris", " is", " the", " capital."]:
            yield word

    mock_llm_provider.stream = fake_stream

    items = []
    async for item in orchestrator.stream("Where is Paris?"):
        items.append(item)

    # First item is always the prelude
    assert isinstance(items[0], RAGStreamPrelude)
    assert items[0].model == "claude-sonnet-4-5"
    assert len(items[0].sources) == 2

    # Remaining items are str chunks
    chunks = [i for i in items[1:] if isinstance(i, str)]
    assert chunks == ["Paris", " is", " the", " capital."]


async def test_stream_emits_no_results_message_when_search_empty(
    orchestrator, mock_retriever, mock_llm_provider
):
    """When no documents match, prelude has empty sources and a single info chunk follows."""
    mock_retriever.search.return_value = []
    mock_llm_provider.stream = MagicMock()  # should not be called

    items = []
    async for item in orchestrator.stream("nothing matches this"):
        items.append(item)

    assert len(items) == 2
    assert isinstance(items[0], RAGStreamPrelude)
    assert items[0].sources == []
    assert items[1] == NO_RESULTS_MESSAGE
    mock_llm_provider.stream.assert_not_called()


# ---------------------------------------------------------------------------
# stream() — input validation (mirrors query())
# ---------------------------------------------------------------------------

async def test_stream_rejects_empty_query(orchestrator):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        async for _ in orchestrator.stream(""):
            pass


async def test_stream_rejects_invalid_k(orchestrator):
    with pytest.raises(ValueError, match="k must be positive"):
        async for _ in orchestrator.stream("test", k=0):
            pass
