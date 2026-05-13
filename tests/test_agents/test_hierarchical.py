"""Tests for the Hierarchical (Manager-Worker) agent.

Each worker has a distinct shape — different LLM calls, different number of
/query calls — so the tests verify the dispatch path for each worker type
independently. The shared fixtures script the manager's classification and
each worker's LLM responses.
"""

from collections.abc import Iterable
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage

from rag_pipeline.agents.hierarchical import BroadQueries, HierarchicalAgent, ManagerDecision


# ---------------------------------------------------------------------------
# Construction-only LLM stub
# ---------------------------------------------------------------------------

class StubChatModel:
    """Minimal stub that satisfies the agent constructor.

    Tests replace `_manager_llm`, `_broad_query_llm`, `_deep_refine_llm`,
    `_synthesizer_llm` with scripted fakes before running the agent.
    """

    def with_structured_output(self, schema, **kwargs):
        return self

    async def ainvoke(self, *args, **kwargs):
        raise RuntimeError(
            "StubChatModel should be replaced before running the agent."
        )


# ---------------------------------------------------------------------------
# Scripted fakes (mirrors test_plan_and_execute / test_multi_agent helpers)
# ---------------------------------------------------------------------------

class ScriptedFreeTextLLM:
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


def _ai(content: str, tokens_input: int = 80, tokens_output: int = 20) -> AIMessage:
    return AIMessage(
        content=content,
        usage_metadata={
            "input_tokens": tokens_input,
            "output_tokens": tokens_output,
            "total_tokens": tokens_input + tokens_output,
        },
    )


def _manager_decision(
    worker: str, rationale: str = "test", tokens_input: int = 100, tokens_output: int = 30
) -> dict:
    return {
        "parsed": ManagerDecision(worker=worker, rationale=rationale),
        "raw": AIMessage(
            content="",
            usage_metadata={
                "input_tokens": tokens_input,
                "output_tokens": tokens_output,
                "total_tokens": tokens_input + tokens_output,
            },
        ),
    }


def _broad_queries(
    queries: list[str], tokens_input: int = 100, tokens_output: int = 40
) -> dict:
    return {
        "parsed": BroadQueries(queries=queries),
        "raw": AIMessage(
            content="",
            usage_metadata={
                "input_tokens": tokens_input,
                "output_tokens": tokens_output,
                "total_tokens": tokens_input + tokens_output,
            },
        ),
    }


def _mock_query_response(answer: str = "finding") -> dict:
    return {
        "query": "ignored",
        "answer": answer,
        "sources": [{"text": "src", "score": 0.9, "metadata": {}, "chunk_id": "c-0"}],
        "model": "claude-sonnet-4-5",
        "usage": {"tokens_input": 80, "tokens_output": 20, "model": "claude-sonnet-4-5"},
    }


def _agent(
    *,
    manager_responses: list[dict],
    broad_query_responses: list[dict] | None = None,
    deep_refine_responses: list[AIMessage] | None = None,
    synthesizer_responses: list[AIMessage],
) -> HierarchicalAgent:
    agent = HierarchicalAgent(
        llm=StubChatModel(),
        model="claude-sonnet-4-5",
        base_url="http://test",
    )
    agent._manager_llm = ScriptedStructuredLLM(manager_responses)
    if broad_query_responses is not None:
        agent._broad_query_llm = ScriptedStructuredLLM(broad_query_responses)
    if deep_refine_responses is not None:
        agent._deep_refine_llm = ScriptedFreeTextLLM(deep_refine_responses)
    agent._synthesizer_llm = ScriptedFreeTextLLM(synthesizer_responses)
    return agent


# ---------------------------------------------------------------------------
# Shallow worker dispatch
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_hierarchical_routes_to_shallow_for_narrow_question():
    """Narrow factual question → shallow worker → exactly 1 RAG call."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response("July 20, 1969."))
    )

    agent = _agent(
        manager_responses=[_manager_decision("shallow", "single fact lookup")],
        synthesizer_responses=[_ai("Apollo 11 landed on July 20, 1969 [1].")],
    )

    result = await agent.run("When did Apollo 11 land?")

    assert result.worker_used == "shallow"
    assert result.iterations == 1
    assert "July 20, 1969" in result.answer


# ---------------------------------------------------------------------------
# Broad worker dispatch
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_hierarchical_routes_to_broad_for_multifaceted_question():
    """Multi-faceted question → broad worker → parallel RAG calls (one per query)."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    agent = _agent(
        manager_responses=[_manager_decision("broad", "multi-faceted")],
        broad_query_responses=[
            _broad_queries(["crew names", "mission objectives", "landing site"])
        ],
        synthesizer_responses=[_ai("Apollo 11 covered crew, objectives, and landing site.")],
    )

    result = await agent.run("Describe Apollo 11 in depth.")

    assert result.worker_used == "broad"
    # Broad worker fans out one /query per generated query.
    assert result.iterations == 3
    queries = [f["query"] for f in result.research_findings]
    assert queries == ["crew names", "mission objectives", "landing site"]


@pytest.mark.asyncio
@respx.mock
async def test_hierarchical_broad_worker_caps_fanout():
    """Even if the LLM generates >BROAD_WORKER_FANOUT queries, the worker caps it.
    Prevents pathological fanout if the prompt gets misused."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    agent = _agent(
        manager_responses=[_manager_decision("broad")],
        broad_query_responses=[
            _broad_queries(["q1", "q2", "q3", "q4", "q5", "q6"])
        ],
        synthesizer_responses=[_ai("Final answer.")],
    )

    result = await agent.run("Broad question?")

    # BROAD_WORKER_FANOUT is 3 — extra queries are dropped, not executed.
    assert result.iterations == 3


# ---------------------------------------------------------------------------
# Deep worker dispatch
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_hierarchical_routes_to_deep_for_refinement_question():
    """Question requiring sequential refinement → deep worker → 2 RAG calls,
    second informed by first."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response("partial info"))
    )

    agent = _agent(
        manager_responses=[_manager_decision("deep", "needs refinement")],
        deep_refine_responses=[_ai("Apollo 11 navigation specifics")],
        synthesizer_responses=[_ai("Detailed comparison answer.")],
    )

    result = await agent.run("Compare navigation systems of Apollo 11 stages.")

    assert result.worker_used == "deep"
    # Deep worker makes exactly 2 RAG calls (initial + refined).
    assert result.iterations == 2
    assert result.research_findings[1]["query"] == "Apollo 11 navigation specifics"


# ---------------------------------------------------------------------------
# Cost accounting
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_hierarchical_cost_accounts_for_manager_worker_and_synthesizer():
    """Cost must include: manager LLM + worker LLM(s) + every /query + synthesizer LLM.
    Tested with the broad worker which exercises all four cost streams."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(
            200,
            json={
                **_mock_query_response(),
                "usage": {
                    "tokens_input": 200,
                    "tokens_output": 50,
                    "model": "claude-sonnet-4-5",
                },
            },
        )
    )

    agent = _agent(
        # Manager: 100 in + 30 out = 100/1M*3 + 30/1M*15 = 0.0003 + 0.00045 = 0.00075
        manager_responses=[_manager_decision("broad", tokens_input=100, tokens_output=30)],
        # Broad query LLM: 150 in + 50 out = 150/1M*3 + 50/1M*15 = 0.00045 + 0.00075 = 0.0012
        broad_query_responses=[
            _broad_queries(["q1", "q2"], tokens_input=150, tokens_output=50)
        ],
        # Synthesizer: 400 in + 80 out = 400/1M*3 + 80/1M*15 = 0.0012 + 0.0012 = 0.0024
        synthesizer_responses=[_ai("Answer.", tokens_input=400, tokens_output=80)],
    )

    result = await agent.run("Broad question?")

    # 2 /query calls × (200 in + 50 out) per call
    # Per /query: 200/1M*3 + 50/1M*15 = 0.0006 + 0.00075 = 0.001350
    # 2 calls: 0.00270
    # Agent total: 0.00075 + 0.0012 + 0.0024 = 0.00435
    # Grand total: 0.00270 + 0.00435 = 0.00705
    assert result.cost_usd == pytest.approx(0.00705, rel=1e-6)
    # Calls counted: manager + broad-query-llm + synthesizer = 3 agent calls
    assert result.agent_usage.calls == 3


@pytest.mark.asyncio
@respx.mock
async def test_hierarchical_captures_latency():
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    agent = _agent(
        manager_responses=[_manager_decision("shallow")],
        synthesizer_responses=[_ai("answer")],
    )

    result = await agent.run("test")

    assert result.latency_seconds > 0


# ---------------------------------------------------------------------------
# Defensive routing
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_hierarchical_unknown_worker_falls_back_to_shallow():
    """If the manager somehow returns a bogus worker name, the agent defaults
    to shallow rather than crashing. Defense-in-depth for prompt drift."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    agent = _agent(
        manager_responses=[_manager_decision("not_a_real_worker", "drift")],
        synthesizer_responses=[_ai("Fallback answer.")],
    )

    result = await agent.run("test")

    assert result.worker_used == "shallow"
    assert result.iterations == 1


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_hierarchical_rejects_empty_question():
    agent = _agent(
        manager_responses=[_manager_decision("shallow")],
        synthesizer_responses=[_ai("unused")],
    )
    with pytest.raises(ValueError, match="Question cannot be empty"):
        await agent.run("")


@pytest.mark.asyncio
async def test_hierarchical_rejects_whitespace_question():
    agent = _agent(
        manager_responses=[_manager_decision("shallow")],
        synthesizer_responses=[_ai("unused")],
    )
    with pytest.raises(ValueError, match="Question cannot be empty"):
        await agent.run("   \n\t  ")
