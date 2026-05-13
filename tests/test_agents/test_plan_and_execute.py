"""Tests for the Plan-and-Execute agent.

The agent's planner/replanner use `with_structured_output(Schema)`, which
returns a Runnable that emits `{"parsed": Schema(...), "raw": AIMessage}`.
We replace those runnables with a scripted fake so tests stay deterministic
and offline. The /query HTTP boundary is mocked with respx, same as ReAct.
"""

from collections.abc import Iterable
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage

from rag_pipeline.agents.plan_and_execute import (
    Plan,
    PlanExecuteAgent,
    ReplanDecision,
)


# ---------------------------------------------------------------------------
# Construction-only LLM stub
# ---------------------------------------------------------------------------

class StubChatModel:
    """Minimal stub that satisfies the agent constructor.

    The agent's __init__ calls `self._llm.with_structured_output(Schema, ...)`
    twice (planner + replanner). This stub makes those calls succeed; tests
    then replace `agent._planner_llm` / `agent._replanner_llm` with scripted
    fakes BEFORE running the agent. The stub's own ainvoke is never called.
    """

    def with_structured_output(self, schema, **kwargs):
        return self

    async def ainvoke(self, *args, **kwargs):
        raise RuntimeError(
            "StubChatModel should be replaced before running the agent; "
            "tests must override agent._planner_llm and agent._replanner_llm."
        )


# ---------------------------------------------------------------------------
# Fake structured-output runnable
# ---------------------------------------------------------------------------

class ScriptedStructuredLLM:
    """Yields a preprogrammed sequence of {parsed, raw} responses.

    Matches the shape of `llm.with_structured_output(Schema, include_raw=True)`
    so the agent's `await self._planner_llm.ainvoke(...)` works unchanged.
    """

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


def _scripted_plan(steps: list[str], tokens_input: int = 100, tokens_output: int = 50) -> dict:
    """Build a scripted planner response: Plan + AIMessage with usage."""
    return {
        "parsed": Plan(steps=steps),
        "raw": AIMessage(
            content="",
            usage_metadata={
                "input_tokens": tokens_input,
                "output_tokens": tokens_output,
                "total_tokens": tokens_input + tokens_output,
            },
        ),
    }


def _scripted_replan_finish(
    answer: str,
    tokens_input: int = 200,
    tokens_output: int = 50,
) -> dict:
    """Build a scripted replanner response that terminates the loop."""
    return {
        "parsed": ReplanDecision(
            action="finish",
            final_answer=answer,
            remaining_steps=[],
        ),
        "raw": AIMessage(
            content="",
            usage_metadata={
                "input_tokens": tokens_input,
                "output_tokens": tokens_output,
                "total_tokens": tokens_input + tokens_output,
            },
        ),
    }


def _scripted_replan_continue(
    remaining_steps: list[str],
    tokens_input: int = 200,
    tokens_output: int = 50,
) -> dict:
    """Build a scripted replanner response that extends the plan."""
    return {
        "parsed": ReplanDecision(
            action="continue",
            final_answer=None,
            remaining_steps=remaining_steps,
        ),
        "raw": AIMessage(
            content="",
            usage_metadata={
                "input_tokens": tokens_input,
                "output_tokens": tokens_output,
                "total_tokens": tokens_input + tokens_output,
            },
        ),
    }


def _agent(planner_responses: list[dict], replanner_responses: list[dict]) -> PlanExecuteAgent:
    """Build a PlanExecuteAgent with scripted planner + replanner.

    StubChatModel satisfies the constructor; the scripted fakes replace
    the planner / replanner runnables before the graph runs.
    """
    agent = PlanExecuteAgent(
        llm=StubChatModel(),
        model="claude-sonnet-4-5",
        base_url="http://test",
    )
    agent._planner_llm = ScriptedStructuredLLM(planner_responses)
    agent._replanner_llm = ScriptedStructuredLLM(replanner_responses)
    return agent


def _mock_query_response(answer: str = "found something") -> dict:
    """Realistic /query response shape."""
    return {
        "query": "ignored",
        "answer": answer,
        "sources": [
            {
                "text": "src text",
                "score": 0.9,
                "metadata": {"filename": "doc.txt", "page": 1},
                "chunk_id": "doc-0",
            }
        ],
        "model": "claude-sonnet-4-5",
        "usage": {"tokens_input": 100, "tokens_output": 25, "model": "claude-sonnet-4-5"},
    }


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_plan_execute_runs_planned_steps_then_finishes():
    """3-step plan + immediate finish: tool is called once per step, final
    answer comes from the replanner."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response("step result"))
    )

    agent = _agent(
        planner_responses=[
            _scripted_plan(["What is X?", "What is Y?", "How are X and Y related?"])
        ],
        replanner_responses=[_scripted_replan_finish("X and Y are related by Z [1].")],
    )

    result = await agent.run("How are X and Y related?")

    assert result.answer == "X and Y are related by Z [1]."
    assert result.iterations == 3  # one /query per planned step
    assert len(result.plan_executed) == 3
    assert [s["step"] for s in result.plan_executed] == [
        "What is X?",
        "What is Y?",
        "How are X and Y related?",
    ]


@pytest.mark.asyncio
@respx.mock
async def test_plan_execute_replan_extends_the_plan():
    """When the replanner says 'continue' with more steps, those steps execute
    before the next replan."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    agent = _agent(
        planner_responses=[_scripted_plan(["Initial step"])],
        replanner_responses=[
            _scripted_replan_continue(["Follow-up step 1", "Follow-up step 2"]),
            _scripted_replan_finish("Final synthesis [1]."),
        ],
    )

    result = await agent.run("Multi-stage question?")

    assert result.iterations == 3  # 1 initial + 2 follow-up
    assert result.replans == 2  # one continue, one finish
    assert [s["step"] for s in result.plan_executed] == [
        "Initial step",
        "Follow-up step 1",
        "Follow-up step 2",
    ]


# ---------------------------------------------------------------------------
# Cost accounting
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_plan_execute_cost_includes_planner_replanner_and_rag():
    """Total cost must sum: planner LLM + replanner LLM(s) + each /query LLM.
    Missing any layer would silently undercount in the comparison study."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(
            200,
            json={
                **_mock_query_response(),
                "usage": {
                    "tokens_input": 1000,
                    "tokens_output": 500,
                    "model": "claude-sonnet-4-5",
                },
            },
        )
    )

    agent = _agent(
        # Planner: 200 input + 100 output @ Sonnet (3/15 per 1M)
        # = 200/1M*3 + 100/1M*15 = 0.0006 + 0.0015 = 0.0021
        planner_responses=[_scripted_plan(["only step"], tokens_input=200, tokens_output=100)],
        # Replanner: 300 input + 50 output
        # = 300/1M*3 + 50/1M*15 = 0.0009 + 0.00075 = 0.001650
        replanner_responses=[
            _scripted_replan_finish("done", tokens_input=300, tokens_output=50),
        ],
    )

    result = await agent.run("anything")

    # /query LLM: 1000 input + 500 output @ Sonnet
    # = 1000/1M*3 + 500/1M*15 = 0.003 + 0.0075 = 0.0105
    # Agent total: 0.0021 + 0.001650 = 0.003750
    # Grand total: 0.0105 + 0.003750 = 0.014250
    assert result.cost_usd == pytest.approx(0.014250, rel=1e-6)
    assert result.agent_usage.calls == 2  # planner + replanner


@pytest.mark.asyncio
@respx.mock
async def test_plan_execute_captures_latency():
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    agent = _agent(
        planner_responses=[_scripted_plan(["q"])],
        replanner_responses=[_scripted_replan_finish("ans")],
    )

    result = await agent.run("test")

    assert result.latency_seconds > 0


# ---------------------------------------------------------------------------
# Safety: replan cap
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@respx.mock
async def test_plan_execute_hits_replan_cap_and_returns_partial_answer():
    """If the replanner never says 'finish', the agent must terminate at
    max_replans rather than loop forever. A partial answer is better than a
    hung graph."""
    respx.post("http://test/query").mock(
        return_value=httpx.Response(200, json=_mock_query_response())
    )

    agent = _agent(
        planner_responses=[_scripted_plan(["step 1"])],
        # Always say "continue" — the cap should fire.
        replanner_responses=[
            _scripted_replan_continue(["more 1"]),
            _scripted_replan_continue(["more 2"]),
            _scripted_replan_continue(["more 3"]),
        ],
    )
    agent.max_replans = 3

    result = await agent.run("never-ending question")

    # Partial answer fallback should mention the cap.
    assert "replan cap" in result.answer.lower()
    assert result.replans >= 3


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_plan_execute_rejects_empty_question():
    agent = _agent(
        planner_responses=[_scripted_plan(["unused"])],
        replanner_responses=[_scripted_replan_finish("unused")],
    )
    with pytest.raises(ValueError, match="Question cannot be empty"):
        await agent.run("")


@pytest.mark.asyncio
async def test_plan_execute_rejects_whitespace_question():
    agent = _agent(
        planner_responses=[_scripted_plan(["unused"])],
        replanner_responses=[_scripted_replan_finish("unused")],
    )
    with pytest.raises(ValueError, match="Question cannot be empty"):
        await agent.run("   \n\t  ")
