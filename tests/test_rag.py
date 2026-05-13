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
def mock_embedding_provider():
    """Mock embedding provider that returns a fixed embedding vector.

    Returns a list-of-lists shaped like real providers — `embed(["q"])` returns
    `[[...384 floats...]]`, so `result[0]` is the actual embedding.
    """
    provider = MagicMock()
    provider.embed.return_value = [[0.1] * 384]
    return provider


@pytest.fixture
def mock_vector_store():
    """Mock vector store returning two scored results by default."""
    store = AsyncMock()
    store.search.return_value = [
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
    return store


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
def orchestrator(mock_embedding_provider, mock_vector_store, mock_llm_provider):
    return RAGOrchestrator(
        embedding_provider=mock_embedding_provider,
        vector_store=mock_vector_store,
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


async def test_query_returns_zero_usage_when_no_results(orchestrator, mock_vector_store):
    """When no documents match, no LLM call is made — usage is zero, not None."""
    mock_vector_store.search.return_value = []

    result = await orchestrator.query("nothing matches this")

    assert result.usage.tokens_input == 0
    assert result.usage.tokens_output == 0
    assert result.usage.model == "claude-sonnet-4-5"


async def test_query_passes_k_to_vector_store(orchestrator, mock_vector_store):
    """The `k` parameter is forwarded to the vector store unchanged."""
    await orchestrator.query("test", k=7)

    _, kwargs = mock_vector_store.search.call_args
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

async def test_query_wraps_embedding_failure(orchestrator, mock_embedding_provider):
    """Embedding errors surface as RuntimeError naming the failed step."""
    mock_embedding_provider.embed.side_effect = ConnectionError("API unreachable")

    with pytest.raises(RuntimeError, match="Failed to embed query"):
        await orchestrator.query("test")


async def test_query_wraps_search_failure(orchestrator, mock_vector_store):
    mock_vector_store.search.side_effect = Exception("OpenSearch down")

    with pytest.raises(RuntimeError, match="Failed to search vector store"):
        await orchestrator.query("test")


async def test_query_wraps_llm_generation_failure(orchestrator, mock_llm_provider):
    mock_llm_provider.generate_with_usage.side_effect = RuntimeError("Rate limit exceeded")

    with pytest.raises(RuntimeError, match="Failed to generate LLM response"):
        await orchestrator.query("test")


# ---------------------------------------------------------------------------
# query() — empty results
# ---------------------------------------------------------------------------

async def test_query_returns_no_results_message_when_search_empty(orchestrator, mock_vector_store):
    mock_vector_store.search.return_value = []

    result = await orchestrator.query("nothing matches this")

    assert result.answer == NO_RESULTS_MESSAGE
    assert result.sources == []
    assert result.model == "claude-sonnet-4-5"


async def test_query_skips_llm_when_no_results(
    orchestrator, mock_vector_store, mock_llm_provider
):
    """No results → no LLM call. Saves cost and avoids hallucinations."""
    mock_vector_store.search.return_value = []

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
    orchestrator, mock_vector_store, mock_llm_provider
):
    """When no documents match, prelude has empty sources and a single info chunk follows."""
    mock_vector_store.search.return_value = []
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
