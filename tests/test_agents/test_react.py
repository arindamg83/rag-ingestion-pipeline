"""Tests for the ReAct agent.

Both sides of the agent loop are mocked so the test is fast and deterministic:
- The agent's LLM (ChatAnthropic) is replaced with a fake that returns a
  preprogrammed sequence of AIMessages (including tool calls).
- The /query HTTP endpoint is mocked with respx.

This validates the agent's wiring — message flow, usage capture, cost math —
without spending real API tokens or requiring a running server.
"""

from collections.abc import Iterable

import httpx
import pytest
import respx
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from rag_pipeline.agents.react import ReActAgent


# ---------------------------------------------------------------------------
# Fake LLM with bind_tools support
# ---------------------------------------------------------------------------

class FakeChatWithTools(FakeMessagesListChatModel):
    """Fake chat model that accepts bind_tools() as a no-op.

    The preprogrammed message list already encodes the tool-call sequence we
    want the agent to follow; we just need bind_tools to not raise.
    """

    def bind_tools(self, tools, **kwargs):
        # The agent calls .bind_tools(); we don't need to do anything because
        # the tool-call AIMessages are already in our `responses` list.
        return self


def _ai_tool_call(query: str, k: int = 5, tokens_input: int = 50, tokens_output: int = 20) -> AIMessage:
    """Build an AIMessage that asks the agent to call search_knowledge_base."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": f"call_{abs(hash(query)) % 10_000}",
                "name": "search_knowledge_base",
                "args": {"query": query, "k": k},
            }
        ],
        usage_metadata={
            "input_tokens": tokens_input,
            "output_tokens": tokens_output,
            "total_tokens": tokens_input + tokens_output,
        },
    )


def _ai_final_answer(text: str, tokens_input: int = 200, tokens_output: int = 30) -> AIMessage:
    """Build an AIMessage with no tool calls — terminates the ReAct loop."""
    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": tokens_input,
            "output_tokens": tokens_output,
            "total_tokens": tokens_input + tokens_output,
        },
    )


def _agent_with_scripted_llm(responses: Iterable[AIMessage]) -> ReActAgent:
    """Build a ReActAgent whose LLM is the scripted fake — proper DI now,
    no monkey-patching after construction."""
    return ReActAgent(
        llm=FakeChatWithTools(responses=list(responses)),
        model="claude-sonnet-4-5",
        base_url="http://test",
    )


def _mock_query_response(
    answer: str,
    tokens_input: int = 100,
    tokens_output: int = 25,
) -> dict:
    """Build a realistic /query response body."""
    return {
        "query": "ignored",
        "answer": answer,
        "sources": [
            {
                "text": "Some source text",
                "score": 0.9,
                "metadata": {"filename": "doc.txt", "page": 1},
                "chunk_id": "doc-0",
            }
        ],
        "model": "claude-sonnet-4-5",
        "usage": {
            "tokens_input": tokens_input,
            "tokens_output": tokens_output,
            "model": "claude-sonnet-4-5",
        },
    }


# ---------------------------------------------------------------------------
# Happy-path: single tool call, then final answer
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_react_returns_final_answer_after_one_search():
    """A simple question: the agent searches once, then synthesises an answer."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response("Paris is the capital."))
    )

    agent = _agent_with_scripted_llm([
        _ai_tool_call(query="Capital of France"),
        _ai_final_answer("The capital of France is Paris [1]."),
    ])

    result = await agent.run("What is the capital of France?")

    assert result.answer == "The capital of France is Paris [1]."
    assert result.iterations == 1


@pytest.mark.asyncio
@respx.mock
async def test_react_records_one_rag_call_per_tool_invocation():
    """Each tool call must land in the tracker so cost accounting matches the
    number of /query invocations."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response("ok"))
    )

    agent = _agent_with_scripted_llm([
        _ai_tool_call(query="search 1"),
        _ai_tool_call(query="search 2"),
        _ai_tool_call(query="search 3"),
        _ai_final_answer("Synthesised answer."),
    ])

    result = await agent.run("Multi-hop question?")

    assert result.iterations == 3
    assert len(result.rag_calls) == 3
    assert [c.query for c in result.rag_calls] == ["search 1", "search 2", "search 3"]


# ---------------------------------------------------------------------------
# Cost accounting
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_react_extracts_agent_llm_usage_from_messages():
    """Token counts from AIMessage.usage_metadata must roll up into agent_usage."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response("ok"))
    )

    agent = _agent_with_scripted_llm([
        _ai_tool_call(query="q1", tokens_input=50, tokens_output=10),
        _ai_final_answer("done", tokens_input=200, tokens_output=30),
    ])

    result = await agent.run("any")

    assert result.agent_usage.tokens_input == 250  # 50 + 200
    assert result.agent_usage.tokens_output == 40  # 10 + 30
    assert result.agent_usage.calls == 2


@pytest.mark.asyncio
@respx.mock
async def test_react_total_cost_includes_agent_and_tool():
    """Total cost is the sum of agent LLM cost and /query LLM cost. If either
    is missed, the comparison study undercounts and the leaderboard is wrong."""
    # /query call: 1000 input + 500 output @ Sonnet pricing
    # = 1000/1M * 3 + 500/1M * 15 = 0.003 + 0.0075 = 0.0105
    respx.post("http://test/query").mock(
        return_value=httpx.Response(
            200,
            json=_mock_query_response("Paris", tokens_input=1000, tokens_output=500),
        )
    )

    agent = _agent_with_scripted_llm([
        # Agent: 100 input + 50 output @ Sonnet
        # = 100/1M * 3 + 50/1M * 15 = 0.0003 + 0.00075 = 0.00105
        _ai_tool_call(query="capital of France", tokens_input=100, tokens_output=50),
        # Agent: 200 input + 30 output @ Sonnet
        # = 200/1M * 3 + 30/1M * 15 = 0.0006 + 0.00045 = 0.00105
        _ai_final_answer("Paris", tokens_input=200, tokens_output=30),
    ])

    result = await agent.run("capital of France?")

    # Agent total: 300/1M * 3 + 80/1M * 15 = 0.0009 + 0.0012 = 0.0021
    # Tool total: 0.0105
    # Grand total: 0.0126
    assert result.cost_usd == pytest.approx(0.0126, rel=1e-6)


# ---------------------------------------------------------------------------
# Inputs and edge cases
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_react_rejects_empty_question():
    agent = _agent_with_scripted_llm([_ai_final_answer("ignored")])
    with pytest.raises(ValueError, match="Question cannot be empty"):
        await agent.run("")


@pytest.mark.asyncio
async def test_react_rejects_whitespace_question():
    agent = _agent_with_scripted_llm([_ai_final_answer("ignored")])
    with pytest.raises(ValueError, match="Question cannot be empty"):
        await agent.run("   \n\t  ")


@pytest.mark.asyncio
@respx.mock
async def test_react_zero_tool_calls_returns_direct_answer():
    """If the LLM answers without searching, that's still a valid result —
    don't force a tool call. (Whether this is desirable behaviour is a prompt
    question, not an agent question.)"""
    agent = _agent_with_scripted_llm([
        _ai_final_answer("Two plus two is four."),
    ])

    result = await agent.run("What is 2+2?")

    assert result.answer == "Two plus two is four."
    assert result.iterations == 0
    assert result.agent_usage.calls == 1


@pytest.mark.asyncio
@respx.mock
async def test_react_captures_latency():
    """Latency must be populated; the comparison study compares p50/p95."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response("ok"))
    )

    agent = _agent_with_scripted_llm([
        _ai_tool_call(query="q"),
        _ai_final_answer("answer"),
    ])

    result = await agent.run("test")

    assert result.latency_seconds > 0
