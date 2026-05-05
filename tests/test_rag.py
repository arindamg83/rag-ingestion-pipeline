"""Tests for rag.py — RAG orchestrator query flow."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from rag import RAGOrchestrator, RAGResponse
from vector_store import SearchResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_embedding_provider():
    """Mock embedding provider that returns fixed embeddings."""
    provider = MagicMock()
    provider.embed.return_value = [[0.1] * 384]
    return provider


@pytest.fixture
def mock_vector_store():
    """Mock vector store with search capability."""
    store = AsyncMock()
    # Default: return some search results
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
    """Mock LLM provider that returns generated responses."""
    provider = MagicMock()
    provider.model = "claude-sonnet-4-5"
    provider.generate.return_value = "Paris is the capital of France, known for landmarks like the Eiffel Tower [1][2]."
    return provider


@pytest.fixture
def orchestrator(mock_embedding_provider, mock_vector_store, mock_llm_provider):
    """RAG orchestrator with all dependencies mocked."""
    return RAGOrchestrator(
        embedding_provider=mock_embedding_provider,
        vector_store=mock_vector_store,
        llm_provider=mock_llm_provider,
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

async def test_query_returns_answer_with_sources(orchestrator):
    """Query should return RAGResponse with answer and source chunks."""
    result = await orchestrator.query("What is the capital of France?")

    assert isinstance(result, RAGResponse)
    assert result.query == "What is the capital of France?"
    assert result.answer == "Paris is the capital of France, known for landmarks like the Eiffel Tower [1][2]."
    assert len(result.sources) == 2
    assert result.model == "claude-sonnet-4-5"


async def test_query_embeds_user_query(orchestrator, mock_embedding_provider):
    """Query should embed the user's question using the embedding provider."""
    await orchestrator.query("What is Paris?")

    mock_embedding_provider.embed.assert_called_once_with(["What is Paris?"])


async def test_query_searches_with_embedding(orchestrator, mock_vector_store):
    """Query should use the embedded query to search the vector store."""
    await orchestrator.query("What is Paris?", k=3)

    mock_vector_store.search.assert_called_once()
    call_args = mock_vector_store.search.call_args
    query_embedding = call_args[0][0]
    k_value = call_args[1]["k"]

    assert query_embedding == [0.1] * 384
    assert k_value == 3


async def test_query_generates_llm_response_with_context(orchestrator, mock_llm_provider):
    """Query should build a prompt with context and call the LLM."""
    await orchestrator.query("What is Paris?", max_tokens=512)

    mock_llm_provider.generate.assert_called_once()
    prompt = mock_llm_provider.generate.call_args[0][0]
    max_tokens = mock_llm_provider.generate.call_args[1]["max_tokens"]

    # Prompt should include the user's question
    assert "What is Paris?" in prompt
    # Prompt should include context from search results
    assert "The capital of France is Paris." in prompt
    assert "Paris is known for the Eiffel Tower." in prompt
    assert max_tokens == 512


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

async def test_query_raises_on_empty_query(orchestrator):
    """Query should raise ValueError if query is empty."""
    with pytest.raises(ValueError, match="Query cannot be empty"):
        await orchestrator.query("")


async def test_query_raises_on_whitespace_only_query(orchestrator):
    """Query should raise ValueError if query is only whitespace."""
    with pytest.raises(ValueError, match="Query cannot be empty"):
        await orchestrator.query("   \n\t  ")


async def test_query_raises_on_zero_k(orchestrator):
    """Query should raise ValueError if k is 0."""
    with pytest.raises(ValueError, match="k must be positive"):
        await orchestrator.query("What is Paris?", k=0)


async def test_query_raises_on_negative_k(orchestrator):
    """Query should raise ValueError if k is negative."""
    with pytest.raises(ValueError, match="k must be positive"):
        await orchestrator.query("What is Paris?", k=-5)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

async def test_query_raises_on_embedding_failure(orchestrator, mock_embedding_provider):
    """Query should raise RuntimeError if embedding fails."""
    mock_embedding_provider.embed.side_effect = ConnectionError("API unreachable")

    with pytest.raises(RuntimeError, match="Failed to embed query"):
        await orchestrator.query("What is Paris?")


async def test_query_raises_on_search_failure(orchestrator, mock_vector_store):
    """Query should raise RuntimeError if vector store search fails."""
    mock_vector_store.search.side_effect = Exception("OpenSearch down")

    with pytest.raises(RuntimeError, match="Failed to search vector store"):
        await orchestrator.query("What is Paris?")


async def test_query_raises_on_llm_generation_failure(orchestrator, mock_llm_provider):
    """Query should raise RuntimeError if LLM generation fails."""
    mock_llm_provider.generate.side_effect = RuntimeError("Rate limit exceeded")

    with pytest.raises(RuntimeError, match="Failed to generate LLM response"):
        await orchestrator.query("What is Paris?")


# ---------------------------------------------------------------------------
# Empty results
# ---------------------------------------------------------------------------

async def test_query_returns_no_results_message_when_search_empty(orchestrator, mock_vector_store):
    """Query should return a default message if no documents are found."""
    mock_vector_store.search.return_value = []

    result = await orchestrator.query("What is the meaning of life?")

    assert result.answer == "No relevant documents found in the knowledge base."
    assert result.sources == []
    assert result.query == "What is the meaning of life?"
    assert result.model == "claude-sonnet-4-5"


async def test_query_does_not_call_llm_when_no_results(orchestrator, mock_vector_store, mock_llm_provider):
    """Query should skip LLM generation if search returns no results."""
    mock_vector_store.search.return_value = []

    await orchestrator.query("What is the meaning of life?")

    mock_llm_provider.generate.assert_not_called()


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------

async def test_format_context_numbers_chunks(orchestrator):
    """Context should number chunks starting from 1."""
    results = [
        SearchResult(
            chunk_id="doc1-0",
            document_id="doc1",
            text="First chunk",
            score=0.9,
            metadata={"filename": "file1.txt"},
        ),
        SearchResult(
            chunk_id="doc2-0",
            document_id="doc2",
            text="Second chunk",
            score=0.8,
            metadata={"filename": "file2.txt"},
        ),
    ]

    context = orchestrator._format_context(results)

    assert "[1]" in context
    assert "[2]" in context
    assert "First chunk" in context
    assert "Second chunk" in context


async def test_format_context_includes_metadata(orchestrator):
    """Context should include metadata fields like filename and page."""
    results = [
        SearchResult(
            chunk_id="doc1-0",
            document_id="doc1",
            text="Test content",
            score=0.95,
            metadata={"filename": "test.pdf", "page": 5},
        ),
    ]

    context = orchestrator._format_context(results)

    assert "filename=test.pdf" in context
    assert "page=5" in context


async def test_format_context_includes_score(orchestrator):
    """Context should include relevance scores."""
    results = [
        SearchResult(
            chunk_id="doc1-0",
            document_id="doc1",
            text="Test content",
            score=0.876,
            metadata={},
        ),
    ]

    context = orchestrator._format_context(results)

    assert "score: 0.876" in context


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

async def test_build_prompt_includes_instruction(orchestrator):
    """Prompt should include instructions to answer from context."""
    prompt = orchestrator._build_prompt("What is Paris?", "Context here")

    assert "Answer the following question using only the context provided below" in prompt
    assert "If the context doesn't contain enough information" in prompt


async def test_build_prompt_includes_citation_instruction(orchestrator):
    """Prompt should instruct the LLM to cite source numbers."""
    prompt = orchestrator._build_prompt("What is Paris?", "Context here")

    assert "Cite the source numbers [1], [2]" in prompt


async def test_build_prompt_includes_query_and_context(orchestrator):
    """Prompt should include both the user query and the formatted context."""
    query = "What is the capital of France?"
    context = "[1] Paris is the capital."

    prompt = orchestrator._build_prompt(query, context)

    assert query in prompt
    assert context in prompt
