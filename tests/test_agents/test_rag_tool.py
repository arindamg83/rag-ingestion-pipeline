"""Tests for the LangChain RAG tool.

HTTP calls to /query are mocked with respx so tests run offline and fast.
"""

import httpx
import pytest
import respx

from rag_pipeline.agents.tools.rag_tool import UsageTracker, build_rag_tool


def _mock_query_response(answer: str = "Paris is the capital of France.", **overrides):
    """Build a realistic /query response body. Overrides win over defaults."""
    body = {
        "query": "What is Paris?",
        "answer": answer,
        "sources": [
            {
                "text": "Paris is the capital of France.",
                "score": 0.95,
                "metadata": {"filename": "geo.txt", "page": 1},
                "chunk_id": "doc1-0",
            }
        ],
        "model": "claude-sonnet-4-5",
        "usage": {"tokens_input": 120, "tokens_output": 15, "model": "claude-sonnet-4-5"},
    }
    body.update(overrides)
    return body


@pytest.mark.asyncio
@respx.mock
async def test_tool_calls_query_endpoint_with_correct_params():
    """The tool must POST to /query with the agent-supplied query/k."""
    route = respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    tracker = UsageTracker()
    tool = build_rag_tool("http://test", tracker)
    await tool.ainvoke({"query": "What is Paris?", "k": 7})

    assert route.called
    request_body = respx.calls.last.request.content
    assert b'"query":"What is Paris?"' in request_body
    assert b'"k":7' in request_body


@pytest.mark.asyncio
@respx.mock
async def test_tool_records_usage_in_tracker():
    """Each /query call must append a record to the shared UsageTracker so the
    caller can compute end-to-end cost without bypassing the service boundary."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(
            200,
            json=_mock_query_response(
                usage={"tokens_input": 250, "tokens_output": 40, "model": "claude-sonnet-4-5"}
            ),
        )
    )

    tracker = UsageTracker()
    tool = build_rag_tool("http://test", tracker)
    await tool.ainvoke({"query": "anything"})

    assert tracker.call_count == 1
    assert tracker.calls[0].tokens_input == 250
    assert tracker.calls[0].tokens_output == 40
    assert tracker.calls[0].model == "claude-sonnet-4-5"


@pytest.mark.asyncio
@respx.mock
async def test_tool_accumulates_usage_across_multiple_calls():
    """The tracker sums across calls so the agent's iteration cost is visible."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(
            200,
            json=_mock_query_response(
                usage={"tokens_input": 100, "tokens_output": 20, "model": "claude-sonnet-4-5"}
            ),
        )
    )

    tracker = UsageTracker()
    tool = build_rag_tool("http://test", tracker)
    await tool.ainvoke({"query": "q1"})
    await tool.ainvoke({"query": "q2"})
    await tool.ainvoke({"query": "q3"})

    assert tracker.call_count == 3
    assert tracker.total_tokens_input == 300
    assert tracker.total_tokens_output == 60


@pytest.mark.asyncio
@respx.mock
async def test_tool_output_includes_answer_and_citations():
    """The string returned to the agent must include the answer text and at
    least a compact citation summary — the agent uses these to reason about
    coverage."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    tracker = UsageTracker()
    tool = build_rag_tool("http://test", tracker)
    output = await tool.ainvoke({"query": "What is Paris?"})

    assert "Paris is the capital of France." in output
    assert "[1]" in output
    assert "geo.txt" in output


@pytest.mark.asyncio
@respx.mock
async def test_tool_handles_zero_sources():
    """No-result responses should still produce valid tool output, not crash."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(
            200,
            json=_mock_query_response(
                answer="No relevant documents found in the knowledge base.",
                sources=[],
                usage={"tokens_input": 0, "tokens_output": 0, "model": "claude-sonnet-4-5"},
            ),
        )
    )

    tracker = UsageTracker()
    tool = build_rag_tool("http://test", tracker)
    output = await tool.ainvoke({"query": "nothing matches this"})

    assert "No relevant documents" in output
    assert tracker.calls[0].sources_count == 0


@pytest.mark.asyncio
@respx.mock
async def test_tool_uses_default_k_when_not_specified():
    """k defaults to 5 if the agent doesn't supply it."""
    route = respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    tracker = UsageTracker()
    tool = build_rag_tool("http://test", tracker)
    await tool.ainvoke({"query": "test"})

    assert route.called
    assert b'"k":5' in respx.calls.last.request.content


@pytest.mark.asyncio
@respx.mock
async def test_tool_raises_on_query_endpoint_error():
    """If /query returns an error, the tool surfaces it rather than silently
    succeeding with bogus data. Agents should fail loudly, not hallucinate
    based on an empty result."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(500, json={"detail": "server exploded"})
    )

    tracker = UsageTracker()
    tool = build_rag_tool("http://test", tracker)
    with pytest.raises(httpx.HTTPStatusError):
        await tool.ainvoke({"query": "test"})
    assert tracker.call_count == 0  # failed call should not pollute the tracker
