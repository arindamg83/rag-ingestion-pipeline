"""Tests for the POST /agent/query endpoint.

The agent dispatch is mocked via monkeypatching `_run_agent` — these tests
verify the HTTP contract (request/response schema, status codes), not the
agent's internal behaviour (that's covered by tests/test_agents/).
"""

from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from rag_pipeline import app as app_module
from rag_pipeline.agents.plan_and_execute import PlanExecuteResult
from rag_pipeline.agents.react import AgentLLMUsage, ReActResult
from rag_pipeline.agents.tools.rag_tool import RAGCallRecord
from rag_pipeline.app import create_app


@pytest.fixture
def mock_store():
    store = AsyncMock()
    store.health.return_value = True
    return store


@pytest.fixture
def mock_queue():
    return AsyncMock()


@pytest.fixture
def mock_rag_orchestrator():
    """Required by create_app but unused by /agent/query (the agent calls /query
    over HTTP, not directly into the orchestrator)."""
    return AsyncMock()


@pytest.fixture
def app(mock_queue, mock_store, mock_rag_orchestrator):
    return create_app(
        queue=mock_queue,
        store=mock_store,
        rag_orchestrator=mock_rag_orchestrator,
    )


@pytest.fixture
async def client(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


def _react_result_stub(answer: str = "Paris is the capital.", iterations: int = 1) -> ReActResult:
    """Build a plausible ReActResult so the endpoint serialiser can be tested
    without running a real agent loop."""
    return ReActResult(
        question="What is the capital of France?",
        answer=answer,
        messages=[],  # not serialised — internal trace only
        rag_calls=[
            RAGCallRecord(
                query="capital of France",
                k=5,
                answer="Paris",
                sources_count=3,
                tokens_input=120,
                tokens_output=15,
                model="claude-sonnet-4-5",
            )
        ] * iterations,
        agent_usage=AgentLLMUsage(tokens_input=250, tokens_output=40, calls=2),
        cost_usd=0.0126,
        latency_seconds=2.34,
    )


@pytest.mark.asyncio
async def test_agent_query_returns_200(client, monkeypatch):
    monkeypatch.setattr(app_module, "_run_agent", AsyncMock(return_value=_react_result_stub()))

    response = await client.post(
        "/agent/query",
        json={"question": "What is the capital of France?"},
    )

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_agent_query_serialises_answer_and_cost(client, monkeypatch):
    """Response must surface the metrics needed for the comparison study —
    cost, latency, iteration count."""
    monkeypatch.setattr(app_module, "_run_agent", AsyncMock(return_value=_react_result_stub()))

    response = await client.post(
        "/agent/query",
        json={"question": "What is the capital of France?"},
    )

    data = response.json()
    assert data["answer"] == "Paris is the capital."
    assert data["architecture"] == "react"
    assert data["iterations"] == 1
    assert data["cost_usd"] == pytest.approx(0.0126)
    assert data["latency_seconds"] == pytest.approx(2.34)
    assert data["agent_tokens_input"] == 250
    assert data["agent_tokens_output"] == 40


@pytest.mark.asyncio
async def test_agent_query_surfaces_rag_call_trace(client, monkeypatch):
    """Each /query call the agent makes should appear in the response so
    callers can audit the agent's reasoning path."""
    monkeypatch.setattr(
        app_module, "_run_agent", AsyncMock(return_value=_react_result_stub(iterations=3))
    )

    response = await client.post(
        "/agent/query",
        json={"question": "Multi-hop question?"},
    )

    data = response.json()
    assert len(data["rag_calls"]) == 3
    assert all(c["sources_count"] == 3 for c in data["rag_calls"])
    assert all(c["tokens_input"] == 120 for c in data["rag_calls"])


@pytest.mark.asyncio
async def test_agent_query_defaults_to_react(client, monkeypatch):
    """When `architecture` is omitted, the endpoint defaults to react."""
    mock_run = AsyncMock(return_value=_react_result_stub())
    monkeypatch.setattr(app_module, "_run_agent", mock_run)

    await client.post("/agent/query", json={"question": "test"})

    kwargs = mock_run.call_args.kwargs
    assert kwargs["architecture"] == "react"


@pytest.mark.asyncio
async def test_agent_query_rejects_empty_question(client):
    """Pydantic enforces min_length=1 on question — empty strings → 422."""
    response = await client.post("/agent/query", json={"question": ""})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_agent_query_rejects_unknown_architecture(client):
    """Unknown architecture → 422 (rejected by Pydantic Literal validation)."""
    response = await client.post(
        "/agent/query",
        json={"question": "What is X?", "architecture": "made_up_pattern"},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_agent_query_returns_500_when_agent_crashes(client, monkeypatch):
    """RuntimeError from the agent should surface as 500 with detail, not 200
    with a silent failure."""
    monkeypatch.setattr(
        app_module,
        "_run_agent",
        AsyncMock(side_effect=RuntimeError("LLM rate limit")),
    )

    response = await client.post("/agent/query", json={"question": "test"})

    assert response.status_code == 500
    assert "Agent run failed" in response.json()["detail"]
    assert "LLM rate limit" in response.json()["detail"]


@pytest.mark.asyncio
async def test_agent_query_routes_plan_execute_architecture(client, monkeypatch):
    """Selecting `plan_execute` must reach the PlanExecuteAgent dispatch.

    Verifies the endpoint generalises across architectures and serialises a
    PlanExecuteResult correctly (same surface as ReActResult).
    """
    pe_result = PlanExecuteResult(
        question="How does Apollo 11 navigate?",
        answer="Apollo 11 used inertial guidance + ground tracking [1][2].",
        plan_executed=[
            {"step": "Inertial guidance", "observation": "..."},
            {"step": "Ground tracking", "observation": "..."},
        ],
        rag_calls=[
            RAGCallRecord(
                query="Inertial guidance",
                k=5,
                answer="ans",
                sources_count=2,
                tokens_input=100,
                tokens_output=20,
                model="claude-sonnet-4-5",
            ),
            RAGCallRecord(
                query="Ground tracking",
                k=5,
                answer="ans",
                sources_count=3,
                tokens_input=120,
                tokens_output=25,
                model="claude-sonnet-4-5",
            ),
        ],
        agent_usage=AgentLLMUsage(tokens_input=400, tokens_output=80, calls=2),
        cost_usd=0.005,
        latency_seconds=3.1,
        replans=0,
    )
    monkeypatch.setattr(app_module, "_run_agent", AsyncMock(return_value=pe_result))

    response = await client.post(
        "/agent/query",
        json={"question": "How does Apollo 11 navigate?", "architecture": "plan_execute"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["architecture"] == "plan_execute"
    assert data["iterations"] == 2
    assert len(data["rag_calls"]) == 2


@pytest.mark.asyncio
async def test_agent_query_query_param_overrides_body(client, monkeypatch):
    """`?architecture=...` query string must dispatch to that architecture.

    Regression test for a silent-fallback-to-react bug: prior to this test,
    the endpoint only parsed architecture from the JSON body, so the curl
    examples in CLAUDE.md (`?architecture=plan_execute`) and the agents
    walkthrough notebook were silently running ReAct every time despite
    appearing to compare four architectures.
    """
    captured_arch: list[str] = []

    async def fake_run_agent(*, question, architecture, base_url, cfg):  # noqa: ARG001
        captured_arch.append(architecture)
        return _react_result_stub()

    monkeypatch.setattr(app_module, "_run_agent", fake_run_agent)

    # Query param says plan_execute; body has no architecture → defaults to react.
    # The query param must win.
    response = await client.post(
        "/agent/query?architecture=plan_execute",
        json={"question": "test"},
    )

    assert response.status_code == 200
    assert captured_arch == ["plan_execute"], (
        f"Query param should route to plan_execute, but dispatched to {captured_arch}"
    )
    assert response.json()["architecture"] == "plan_execute"


@pytest.mark.asyncio
async def test_agent_query_returns_400_on_value_error(client, monkeypatch):
    """ValueError from the agent (e.g., bad input) → 400 not 500."""
    monkeypatch.setattr(
        app_module,
        "_run_agent",
        AsyncMock(side_effect=ValueError("Question cannot be empty")),
    )

    response = await client.post("/agent/query", json={"question": "valid"})

    assert response.status_code == 400
