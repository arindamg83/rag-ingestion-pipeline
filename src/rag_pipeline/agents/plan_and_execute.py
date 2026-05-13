"""Production Plan-and-Execute agent for RAG.

Contrast with ReAct:
- ReAct is *reactive*: think → act → observe, deciding the next step from the
  last observation. Good when the search space is fuzzy and exploratory.
- Plan-and-Execute is *deliberative*: commit to a plan up front, execute it
  step by step, and only revise when execution reveals the plan was wrong.
  Good when the question decomposes cleanly into sub-tasks.

This implementation uses a raw `StateGraph` (rather than the prebuilt
`create_agent`) to make the state machine — planner → executor → replanner —
explicit. That's the point of choosing this pattern in a comparison study:
the graph topology *is* the artifact you're showcasing.

Cost accounting matches ReAct: agent LLM tokens (planner + replanner calls,
extracted from `AIMessage.usage_metadata`) plus per-step /query tokens
(accumulated in `UsageTracker`). End-to-end attribution, no silent gaps.
"""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from rag_pipeline.agents.cost import compute_cost
from rag_pipeline.agents.tools.rag_tool import RAGCallRecord, UsageTracker, build_rag_tool


# Caps the number of replan iterations. Plan execution counts separately —
# each step in the original plan executes once before replanning. We bound
# replan iterations to prevent runaway loops on degenerate inputs.
DEFAULT_MAX_REPLANS = 3


class Plan(BaseModel):
    """A list of focused search steps that, together, answer the question.

    Each step should be answerable by a single knowledge-base search.
    """

    steps: list[str] = Field(
        ...,
        description="Ordered list of search steps. Each step is a focused, atomic question.",
    )


class ReplanDecision(BaseModel):
    """The replanner's choice after each batch of executed steps.

    Either we have enough information to answer (set `final_answer`), or we
    need more searches (set `remaining_steps` to extend the plan).
    """

    action: str = Field(
        ...,
        description="One of: 'finish' (we can answer now) or 'continue' (need more searches).",
    )
    final_answer: str | None = Field(
        None,
        description="The grounded final answer. Required when action='finish'.",
    )
    remaining_steps: list[str] = Field(
        default_factory=list,
        description="Additional search steps to append. Used when action='continue'.",
    )


class PlanExecuteState(TypedDict, total=False):
    """LangGraph state passed between nodes.

    `total=False` because nodes return partial state updates that LangGraph
    merges with what's already there.

    `agent_messages` is `Annotated[..., operator.add]` so each node's contribution
    is appended, not replaced — otherwise the replanner's message would
    overwrite the planner's and we'd undercount agent LLM cost.
    """

    question: str
    plan: list[str]  # remaining (unexecuted) steps
    past_steps: list[dict]  # [{"step": str, "observation": str}, ...]
    final_answer: str | None
    agent_messages: Annotated[list[BaseMessage], operator.add]
    replan_count: int


@dataclass
class AgentLLMUsage:
    """Aggregated token usage from planner + replanner LLM calls."""

    tokens_input: int = 0
    tokens_output: int = 0
    calls: int = 0


@dataclass
class PlanExecuteResult:
    """End-to-end result of one Plan-and-Execute run."""

    question: str
    answer: str
    plan_executed: list[dict]  # [{"step": ..., "observation": ...}, ...]
    rag_calls: list[RAGCallRecord]
    agent_usage: AgentLLMUsage
    cost_usd: float
    latency_seconds: float
    replans: int

    @property
    def iterations(self) -> int:
        """Number of /query calls — one per executed plan step."""
        return len(self.rag_calls)


PLANNER_SYSTEM_PROMPT = """You are a research planner.

Given a user question, produce an ordered plan of 1-5 atomic search steps. Each step should be a focused question that can be answered with a single knowledge-base lookup. Do not combine multiple sub-questions into one step.

Rules:
- Smaller plans (1-2 steps) are better for narrow questions.
- Larger plans (3-5 steps) are appropriate when the question requires synthesis across multiple facts.
- Order steps logically — earlier steps should not depend on later steps.
- Each step must be self-contained and concrete.
"""


REPLANNER_SYSTEM_PROMPT = """You are reviewing the progress of a research task.

You will see the original question, the planned steps, and the observations from steps executed so far.

Decide one of two things:
1. We have enough information to answer the question. Set action='finish' and produce the final_answer, grounded only in the observations. Cite source numbers ([1], [2], etc.) when supported by the observations.
2. We need more information. Set action='continue' and provide remaining_steps — additional searches that will fill the gaps. Do NOT repeat steps already executed.

Bias toward finishing. Only continue when there is a specific missing piece you can articulate.
"""


class PlanExecuteAgent:
    """Plan-and-Execute agent that decomposes questions into search plans.

    Usage:
        agent = PlanExecuteAgent(base_url="http://localhost:8000")
        result = await agent.run("How did Apollo 11 navigate to the Moon?")
        print(result.answer)
        for i, step in enumerate(result.plan_executed, 1):
            print(f"  Step {i}: {step['step']}")
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        model: str = "claude-sonnet-4-5",
        max_replans: int = DEFAULT_MAX_REPLANS,
        api_key: str | None = None,
    ):
        """Initialize the agent.

        Args:
            base_url: Root URL of the RAG API.
            model: Anthropic Claude model identifier.
            max_replans: Hard cap on replan iterations. The graph terminates
                once exceeded, using whatever was gathered so far.
            api_key: Anthropic API key. If None, langchain-anthropic falls back
                to `os.environ['ANTHROPIC_API_KEY']`. Pass this explicitly when
                the key is in pydantic Settings but not exported to the shell.
        """
        self.base_url = base_url
        self.model = model
        self.max_replans = max_replans
        llm_kwargs: dict = {"model": model}
        if api_key is not None:
            llm_kwargs["api_key"] = api_key
        self._llm = ChatAnthropic(**llm_kwargs)
        # Built at init so tests can override these attributes directly with a
        # fake whose `ainvoke` returns a preprogrammed {"parsed", "raw"} dict.
        self._planner_llm = self._llm.with_structured_output(Plan, include_raw=True)
        self._replanner_llm = self._llm.with_structured_output(
            ReplanDecision, include_raw=True
        )

    async def run(self, question: str) -> PlanExecuteResult:
        """Run the agent end-to-end on one question.

        Args:
            question: The user's research question.

        Returns:
            PlanExecuteResult with answer, executed plan, and metrics.

        Raises:
            ValueError: If the question is empty.
            RuntimeError: If the graph terminates without producing an answer.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        tracker = UsageTracker()
        rag_tool = build_rag_tool(self.base_url, tracker)
        graph = self._build_graph(rag_tool)

        initial_state: PlanExecuteState = {
            "question": question,
            "plan": [],
            "past_steps": [],
            "final_answer": None,
            "agent_messages": [],
            "replan_count": 0,
        }

        start = time.time()
        # Allow enough graph steps for: plan + N execute + N replan, with margin.
        recursion_limit = (self.max_replans + 1) * 4 + 10
        final_state = await graph.ainvoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
        latency = time.time() - start

        if not final_state.get("final_answer"):
            raise RuntimeError(
                "Plan-and-Execute terminated without producing an answer. "
                "Check max_replans and the LLM's replan output."
            )

        agent_usage = _aggregate_agent_usage(final_state.get("agent_messages", []))
        cost_usd = _compute_total_cost(agent_usage, tracker.calls, self.model)

        return PlanExecuteResult(
            question=question,
            answer=final_state["final_answer"],
            plan_executed=final_state.get("past_steps", []),
            rag_calls=tracker.calls,
            agent_usage=agent_usage,
            cost_usd=cost_usd,
            latency_seconds=latency,
            replans=final_state.get("replan_count", 0),
        )

    def _build_graph(self, rag_tool) -> StateGraph:
        """Build the planner → executor → replanner state machine."""
        workflow = StateGraph(PlanExecuteState)
        workflow.add_node("plan", self._make_plan_node())
        workflow.add_node("execute", self._make_execute_node(rag_tool))
        workflow.add_node("replan", self._make_replan_node())

        workflow.set_entry_point("plan")
        workflow.add_edge("plan", "execute")
        workflow.add_conditional_edges(
            "execute",
            self._route_after_execute,
            {"replan": "replan", "execute": "execute"},
        )
        workflow.add_conditional_edges(
            "replan",
            self._route_after_replan,
            {"execute": "execute", "finish": END},
        )
        return workflow.compile()

    def _make_plan_node(self):
        """Build the planner node closure (uses self._planner_llm — overridable in tests)."""

        async def plan_node(state: PlanExecuteState) -> dict:
            response = await self._planner_llm.ainvoke(
                [
                    SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                    HumanMessage(content=f"Question: {state['question']}"),
                ]
            )
            plan: Plan = response["parsed"]
            raw_message: AIMessage = response["raw"]
            return {
                "plan": list(plan.steps),
                "agent_messages": [raw_message],
            }

        return plan_node

    def _make_execute_node(self, rag_tool):
        """Build the executor node closure (captures the bound RAG tool)."""

        async def execute_node(state: PlanExecuteState) -> dict:
            current_step = state["plan"][0]
            # Use the step description directly as the search query. A more
            # elaborate version could LLM-rewrite it; this is simpler and the
            # planner already produced focused steps.
            observation = await rag_tool.ainvoke({"query": current_step, "k": 5})

            return {
                "plan": state["plan"][1:],
                "past_steps": state["past_steps"] + [
                    {"step": current_step, "observation": observation}
                ],
            }

        return execute_node

    def _make_replan_node(self):
        """Build the replanner node closure (uses self._replanner_llm — overridable in tests).

        Also enforces the replan cap. The conditional-edge function cannot
        mutate state, so the safety fallback (force-finish on cap) has to
        happen in a node.
        """

        async def replan_node(state: PlanExecuteState) -> dict:
            past_summary = "\n\n".join(
                f"Step {i + 1}: {entry['step']}\n  Observation: {entry['observation']}"
                for i, entry in enumerate(state["past_steps"])
            )
            response = await self._replanner_llm.ainvoke(
                [
                    SystemMessage(content=REPLANNER_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Original question: {state['question']}\n\n"
                            f"Executed so far:\n{past_summary}"
                        )
                    ),
                ]
            )
            decision: ReplanDecision = response["parsed"]
            raw_message: AIMessage = response["raw"]
            new_count = state.get("replan_count", 0) + 1
            updates: dict = {
                "agent_messages": [raw_message],
                "replan_count": new_count,
            }
            if decision.action == "finish":
                updates["final_answer"] = decision.final_answer or ""
            elif new_count >= self.max_replans:
                # Hit the cap before the LLM said "finish". Force-finish using
                # the observations we have. Better than looping until recursion
                # limit aborts the whole graph.
                updates["final_answer"] = _partial_answer_fallback(state["past_steps"])
            else:
                # Extend the plan with the replanner's additional steps.
                updates["plan"] = state["plan"] + list(decision.remaining_steps)
            return updates

        return replan_node

    def _route_after_execute(self, state: PlanExecuteState) -> str:
        """After executing one step: replan if no steps remain, otherwise execute next."""
        if state["plan"]:
            return "execute"
        return "replan"

    def _route_after_replan(self, state: PlanExecuteState) -> str:
        """After replanning: finish if final_answer is set; otherwise execute
        the next step. The cap and 'continue with empty steps' fallbacks are
        handled inside replan_node so they can mutate state."""
        if state.get("final_answer") is not None:
            return "finish"
        if not state.get("plan"):
            # Replanner said "continue" but didn't supply more steps. The
            # node should have caught this; if we end up here, hard-stop.
            return "finish"
        return "execute"


def _partial_answer_fallback(past_steps: list[dict]) -> str:
    """Format whatever was gathered into a clearly-labelled partial answer.

    Used when the replanner hits the cap without saying 'finish'. The "replan
    cap" marker is intentional — downstream eval/comparison code (and humans
    reviewing traces) can detect this state explicitly.
    """
    findings = "\n".join(
        f"- {entry['step']}: {entry['observation'][:200]}"
        for entry in past_steps
    )
    return (
        "Plan-and-Execute hit the replan cap before reaching a definitive "
        f"answer. Partial findings:\n\n{findings}"
    )


def _aggregate_agent_usage(messages: list[BaseMessage]) -> AgentLLMUsage:
    """Sum token usage across planner and replanner AIMessages."""
    total_input = 0
    total_output = 0
    calls = 0
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        usage = getattr(msg, "usage_metadata", None)
        if not usage:
            continue
        total_input += usage.get("input_tokens", 0)
        total_output += usage.get("output_tokens", 0)
        calls += 1
    return AgentLLMUsage(tokens_input=total_input, tokens_output=total_output, calls=calls)


def _compute_total_cost(
    agent_usage: AgentLLMUsage,
    rag_calls: list[RAGCallRecord],
    agent_model: str,
) -> float:
    """Sum agent LLM cost (planner + replanner) and per-step /query LLM cost."""
    agent_cost = compute_cost(
        agent_usage.tokens_input, agent_usage.tokens_output, agent_model
    )
    rag_cost = sum(
        compute_cost(call.tokens_input, call.tokens_output, call.model)
        for call in rag_calls
    )
    return agent_cost + rag_cost
