"""Tests for the Multi-Agent Collaboration system.

The system uses three role-specialised LLMs:
- researcher_llm (free-text query formulation)
- critic_llm (structured output: CriticVerdict)
- synthesizer_llm (free-text final answer)

Tests override these attributes directly with scripted fakes — same approach
as test_plan_and_execute.py.
"""

from collections.abc import Iterable
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage

from rag_pipeline.agents.multi_agent import CriticVerdict, MultiAgentSystem


# ---------------------------------------------------------------------------
# Construction-only LLM stub
# ---------------------------------------------------------------------------

class StubChatModel:
    """Minimal stub that satisfies the agent constructor.

    Tests replace `_researcher_llm`, `_critic_llm`, `_synthesizer_llm` with
    scripted fakes before running the agent.
    """

    def with_structured_output(self, schema, **kwargs):
        return self

    async def ainvoke(self, *args, **kwargs):
        raise RuntimeError(
            "StubChatModel should be replaced before running the agent."
        )


# ---------------------------------------------------------------------------
# Scripted fakes
# ---------------------------------------------------------------------------

class ScriptedFreeTextLLM:
    """Yields a preprogrammed sequence of AIMessages.

    Used for the researcher and synthesizer (which receive `BaseMessage`,
    not `{parsed, raw}`)."""

    def __init__(self, responses: Iterable[AIMessage]):
        self._responses = list(responses)
        self._index = 0

    async def ainvoke(self, _input: Any, **_kwargs: Any) -> AIMessage:
        if self._index >= len(self._responses):
            raise RuntimeError(
                f"ScriptedFreeTextLLM exhausted: {self._index} calls made, "
                f"only {len(self._responses)} responses scripted."
            )
        response = self._responses[self._index]
        self._index += 1
        return response


class ScriptedStructuredLLM:
    """Yields {parsed, raw} dicts matching `with_structured_output(...,include_raw=True)`."""

    def __init__(self, responses: Iterable[dict[str, Any]]):
        self._responses = list(responses)
        self._index = 0

    async def ainvoke(self, _input: Any, **_kwargs: Any) -> dict[str, Any]:
        if self._index >= len(self._responses):
            raise RuntimeError(
                f"ScriptedStructuredLLM exhausted: {self._index} calls made, "
                f"only {len(self._responses)} responses scripted."
            )
        response = self._responses[self._index]
        self._index += 1
        return response


def _ai(content: str, tokens_input: int = 100, tokens_output: int = 30) -> AIMessage:
    return AIMessage(
        content=content,
        usage_metadata={
            "input_tokens": tokens_input,
            "output_tokens": tokens_output,
            "total_tokens": tokens_input + tokens_output,
        },
    )


def _critic(
    action: str,
    rationale: str,
    follow_up: str | None = None,
    tokens_input: int = 150,
    tokens_output: int = 30,
) -> dict:
    return {
        "parsed": CriticVerdict(action=action, rationale=rationale, follow_up_query=follow_up),
        "raw": AIMessage(
            content="",
            usage_metadata={
                "input_tokens": tokens_input,
                "output_tokens": tokens_output,
                "total_tokens": tokens_input + tokens_output,
            },
        ),
    }


def _mock_query_response(answer: str = "research finding") -> dict:
    return {
        "query": "ignored",
        "answer": answer,
        "sources": [{"text": "src", "score": 0.9, "metadata": {}, "chunk_id": "c-0"}],
        "model": "claude-sonnet-4-5",
        "usage": {"tokens_input": 80, "tokens_output": 20, "model": "claude-sonnet-4-5"},
    }


def _agent(
    researcher_responses: list[AIMessage],
    critic_responses: list[dict],
    synthesizer_responses: list[AIMessage],
) -> MultiAgentSystem:
    agent = MultiAgentSystem(
        llm=StubChatModel(),
        model="claude-sonnet-4-5",
        base_url="http://test",
    )
    agent._researcher_llm = ScriptedFreeTextLLM(researcher_responses)
    agent._critic_llm = ScriptedStructuredLLM(critic_responses)
    agent._synthesizer_llm = ScriptedFreeTextLLM(synthesizer_responses)
    return agent


# ---------------------------------------------------------------------------
# Happy path: one research pass, critic approves, synthesize
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_multi_agent_single_pass_to_synthesis():
    """Researcher formulates query → RAG returns → critic says 'synthesize'
    → synthesizer writes the answer."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response("Paris is the capital."))
    )

    agent = _agent(
        researcher_responses=[_ai("What is the capital of France?")],
        critic_responses=[_critic("synthesize", "findings cover the question fully")],
        synthesizer_responses=[_ai("The capital of France is Paris [1].")],
    )

    result = await agent.run("What is the capital of France?")

    assert result.answer == "The capital of France is Paris [1]."
    assert result.iterations == 1  # one /query call
    assert result.revisions == 0  # critic approved on first pass
    assert len(result.research_findings) == 1


# ---------------------------------------------------------------------------
# Critic-driven revision loop
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_multi_agent_critic_requests_revision():
    """Critic says 'revise' with a follow_up_query → researcher uses it
    directly (no second LLM call to reformulate) → critic approves → synthesize."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    agent = _agent(
        # Researcher only gets called once — first-pass query formulation.
        # On revision, the critic's follow_up_query is used directly.
        researcher_responses=[_ai("Apollo 11 lunar landing date")],
        critic_responses=[
            _critic("revise", "no info about return phase", follow_up="Apollo 11 return phase"),
            _critic("synthesize", "now covers landing and return"),
        ],
        synthesizer_responses=[_ai("Apollo 11 landed July 20, 1969 [1] and returned July 24 [2].")],
    )

    result = await agent.run("Tell me about Apollo 11.")

    assert result.iterations == 2  # initial + one revision
    assert result.revisions == 1
    # Verify the critic's follow_up_query was used for the second RAG call.
    assert result.research_findings[1]["query"] == "Apollo 11 return phase"


@pytest.mark.asyncio
@respx.mock
async def test_multi_agent_revision_cap_forces_synthesis():
    """If the critic never says 'synthesize', the system synthesizes anyway
    once max_revisions is exceeded. Avoids endless adversarial loops."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    agent = _agent(
        researcher_responses=[_ai("first query")],  # only one initial LLM call
        critic_responses=[
            _critic("revise", "gap", follow_up="more 1"),
            _critic("revise", "still gaps", follow_up="more 2"),
            _critic("revise", "yet more gaps", follow_up="more 3"),
        ],
        synthesizer_responses=[_ai("Best-effort answer based on partial findings.")],
    )
    agent.max_revisions = 2  # bypass the default; force the cap after 2 revisions

    result = await agent.run("Question?")

    # After 2 revisions + cap-forced synthesis: revisions=3 (cap hit), 3 rag calls
    assert result.revisions >= agent.max_revisions
    assert "Best-effort" in result.answer


# ---------------------------------------------------------------------------
# Cost accounting — must cover all three roles + every /query call
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_multi_agent_cost_includes_all_three_roles_and_rag():
    """Three roles each cost LLM tokens; the /query call costs too. Missing
    any of the four streams would silently undercount the architecture's cost."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(
            200,
            json={
                **_mock_query_response(),
                "usage": {
                    "tokens_input": 500,
                    "tokens_output": 200,
                    "model": "claude-sonnet-4-5",
                },
            },
        )
    )

    agent = _agent(
        # Researcher: 80 in + 20 out = 80/1M*3 + 20/1M*15 = 0.00024 + 0.0003 = 0.00054
        researcher_responses=[_ai("research query", tokens_input=80, tokens_output=20)],
        # Critic: 150 in + 30 out = 150/1M*3 + 30/1M*15 = 0.00045 + 0.00045 = 0.0009
        critic_responses=[_critic("synthesize", "looks good", tokens_input=150, tokens_output=30)],
        # Synthesizer: 300 in + 100 out = 300/1M*3 + 100/1M*15 = 0.0009 + 0.0015 = 0.0024
        synthesizer_responses=[_ai("Final answer.", tokens_input=300, tokens_output=100)],
    )

    result = await agent.run("any question")

    # /query LLM: 500 in + 200 out = 500/1M*3 + 200/1M*15 = 0.0015 + 0.003 = 0.0045
    # Agent total: 0.00054 + 0.0009 + 0.0024 = 0.00384
    # Grand total: 0.0045 + 0.00384 = 0.00834
    assert result.cost_usd == pytest.approx(0.00834, rel=1e-6)
    assert result.agent_usage.calls == 3  # researcher + critic + synthesizer


@pytest.mark.asyncio
@respx.mock
async def test_multi_agent_captures_latency():
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    agent = _agent(
        researcher_responses=[_ai("q")],
        critic_responses=[_critic("synthesize", "ok")],
        synthesizer_responses=[_ai("answer")],
    )

    result = await agent.run("test")

    assert result.latency_seconds > 0


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_multi_agent_rejects_empty_question():
    agent = _agent(
        researcher_responses=[_ai("unused")],
        critic_responses=[_critic("synthesize", "unused")],
        synthesizer_responses=[_ai("unused")],
    )
    with pytest.raises(ValueError, match="Question cannot be empty"):
        await agent.run("")


@pytest.mark.asyncio
async def test_multi_agent_rejects_whitespace_question():
    agent = _agent(
        researcher_responses=[_ai("unused")],
        critic_responses=[_critic("synthesize", "unused")],
        synthesizer_responses=[_ai("unused")],
    )
    with pytest.raises(ValueError, match="Question cannot be empty"):
        await agent.run("   \n\t  ")
