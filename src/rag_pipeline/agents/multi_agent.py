"""Production Multi-Agent Collaboration for RAG.

Three role-specialised LLMs hand off through a shared state:

    Researcher  →  Critic  →  Synthesizer
        ↑          │
        └──────────┘  (when critic asks for revision)

Industry references: CrewAI, Microsoft AutoGen, Anthropic's "team-of-agents"
patterns. The core idea is that role-specialised prompts beat a generalist
prompt for the same model — narrower context + sharper instructions reduce
hallucination and let each step play to a different evaluation criterion.

Contrast with the other agents in this study:
- ReAct: one LLM, reactive loop.
- Plan-and-Execute: one LLM, two roles (planner + replanner), deliberative.
- Multi-Agent: three LLMs with distinct personas; collaboration includes
  *adversarial* review (the critic).

Cost accounting matches the others: each role's LLM tokens roll up via
`AIMessage.usage_metadata`, /query tokens through the shared `UsageTracker`.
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


DEFAULT_MAX_REVISIONS = 2


class CriticVerdict(BaseModel):
    """The critic's structured verdict on whether to synthesize or revise."""

    action: str = Field(
        ...,
        description="One of 'synthesize' (findings are sufficient) or 'revise' (gaps remain).",
    )
    rationale: str = Field(
        ...,
        description="Brief justification — used as feedback for the researcher on revisions.",
    )
    follow_up_query: str | None = Field(
        None,
        description="If action='revise', the specific question the researcher should search next.",
    )


class MultiAgentState(TypedDict, total=False):
    """Shared state across the three roles.

    `research_findings` is an accumulating list of per-search records.
    `agent_messages` accumulates AIMessages so cost rolls up across all three
    roles even though each updates only its own contribution.
    `critic_decision` carries the routing verdict from critic_node to the
    conditional-edge function (edges can read state but cannot mutate it).
    """

    question: str
    pending_query: str | None  # query the researcher should run next
    research_findings: Annotated[list[dict], operator.add]
    critic_feedback: str | None  # surfaces revision rationale into the next research pass
    critic_decision: str  # "researcher" or "synthesizer" — set by critic_node
    final_answer: str | None
    revisions: int
    agent_messages: Annotated[list[BaseMessage], operator.add]


@dataclass
class AgentLLMUsage:
    """Aggregated token usage across researcher, critic, and synthesizer."""

    tokens_input: int = 0
    tokens_output: int = 0
    calls: int = 0


@dataclass
class MultiAgentResult:
    """End-to-end result of one Multi-Agent run."""

    question: str
    answer: str
    research_findings: list[dict]
    rag_calls: list[RAGCallRecord]
    agent_usage: AgentLLMUsage
    cost_usd: float
    latency_seconds: float
    revisions: int

    @property
    def iterations(self) -> int:
        """Number of /query calls. One per research pass."""
        return len(self.rag_calls)


RESEARCHER_SYSTEM_PROMPT = """You are a research specialist.

Given a question and (optionally) prior findings + critic feedback, produce ONE focused search query for the knowledge base. The query should target the specific gap the critic identified, or — on the first pass — the most central fact needed to answer the question.

Output the query alone. No preamble. No explanation. Just the search string."""


CRITIC_SYSTEM_PROMPT = """You are a research critic.

You will see the original question and the research findings gathered so far. Decide one of two things:
1. Findings are sufficient. Set action='synthesize'. Provide a brief rationale.
2. A specific, named gap remains. Set action='revise'. Set follow_up_query to the exact next search to run. Explain the gap in rationale.

Be strict but practical. Bias toward 'synthesize' when the findings cover the question even if not perfectly. Only ask for revision when there is a concrete, articulatable missing piece."""


SYNTHESIZER_SYSTEM_PROMPT = """You are a synthesis specialist.

Given the research findings, write a clear, grounded answer to the original question. Rules:
- Cite source numbers ([1], [2], ...) when the finding supports a claim.
- Do not introduce facts that are not in the findings.
- If the findings are incomplete, acknowledge what's missing rather than padding.
- Be concise. The answer should be as long as it needs to be — no longer."""


class MultiAgentSystem:
    """Three-role agent system: Researcher, Critic, Synthesizer.

    Usage:
        agent = MultiAgentSystem(base_url="http://localhost:8000")
        result = await agent.run("What was the role of the LM Pilot on Apollo 11?")
        print(result.answer)
        print(f"Revisions: {result.revisions}, Cost: ${result.cost_usd:.4f}")
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        model: str = "claude-sonnet-4-5",
        max_revisions: int = DEFAULT_MAX_REVISIONS,
        api_key: str | None = None,
    ):
        """Initialize the multi-agent system.

        Args:
            base_url: Root URL of the RAG API.
            model: Anthropic Claude model identifier (all three roles share it
                for cost comparability; in production you might pair a cheaper
                model for the researcher with a more capable one for synthesis).
            max_revisions: Hard cap on critic-driven revision cycles.
            api_key: Anthropic API key. If None, langchain-anthropic falls back
                to `os.environ['ANTHROPIC_API_KEY']`. Pass this explicitly when
                the key is in pydantic Settings but not exported to the shell.
        """
        self.base_url = base_url
        self.model = model
        self.max_revisions = max_revisions
        llm_kwargs: dict = {"model": model}
        if api_key is not None:
            llm_kwargs["api_key"] = api_key
        self._llm = ChatAnthropic(**llm_kwargs)
        # Built at init so tests can override each role's LLM directly.
        self._researcher_llm = self._llm
        self._critic_llm = self._llm.with_structured_output(CriticVerdict, include_raw=True)
        self._synthesizer_llm = self._llm

    async def run(self, question: str) -> MultiAgentResult:
        """Run the three-agent system end-to-end.

        Args:
            question: The user's research question.

        Returns:
            MultiAgentResult with answer, full research trace, and metrics.

        Raises:
            ValueError: If the question is empty.
            RuntimeError: If the graph terminates without producing an answer.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        tracker = UsageTracker()
        rag_tool = build_rag_tool(self.base_url, tracker)
        graph = self._build_graph(rag_tool)

        initial_state: MultiAgentState = {
            "question": question,
            "pending_query": None,
            "research_findings": [],
            "critic_feedback": None,
            "final_answer": None,
            "revisions": 0,
            "agent_messages": [],
        }

        start = time.time()
        # Researcher + critic per revision cycle, plus synthesizer at the end.
        recursion_limit = (self.max_revisions + 1) * 3 + 10
        final_state = await graph.ainvoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
        latency = time.time() - start

        if not final_state.get("final_answer"):
            raise RuntimeError(
                "Multi-Agent system terminated without a final answer. "
                "Check max_revisions and the critic / synthesizer outputs."
            )

        agent_usage = _aggregate_agent_usage(final_state.get("agent_messages", []))
        cost_usd = _compute_total_cost(agent_usage, tracker.calls, self.model)

        return MultiAgentResult(
            question=question,
            answer=final_state["final_answer"],
            research_findings=final_state.get("research_findings", []),
            rag_calls=tracker.calls,
            agent_usage=agent_usage,
            cost_usd=cost_usd,
            latency_seconds=latency,
            revisions=final_state.get("revisions", 0),
        )

    def _build_graph(self, rag_tool) -> StateGraph:
        """Build the Researcher → Critic → (Researcher | Synthesizer) graph."""
        workflow = StateGraph(MultiAgentState)
        workflow.add_node("researcher", self._make_researcher_node(rag_tool))
        workflow.add_node("critic", self._make_critic_node())
        workflow.add_node("synthesizer", self._make_synthesizer_node())

        workflow.set_entry_point("researcher")
        workflow.add_edge("researcher", "critic")
        workflow.add_conditional_edges(
            "critic",
            self._route_after_critic,
            {"researcher": "researcher", "synthesizer": "synthesizer"},
        )
        workflow.add_edge("synthesizer", END)
        return workflow.compile()

    def _make_researcher_node(self, rag_tool):
        """Build the researcher node closure.

        On the first pass, formulates a query from the question. On revisions,
        uses the critic's `follow_up_query` directly (the critic has already
        articulated the gap, no need to re-think it)."""

        async def researcher_node(state: MultiAgentState) -> dict:
            pending = state.get("pending_query")
            agent_msg_update: list[BaseMessage] = []

            if pending is None:
                # First pass: ask the researcher LLM to formulate a query.
                response = await self._researcher_llm.ainvoke(
                    [
                        SystemMessage(content=RESEARCHER_SYSTEM_PROMPT),
                        HumanMessage(content=f"Question: {state['question']}"),
                    ]
                )
                query = _extract_text(response).strip()
                agent_msg_update = [response]
            else:
                query = pending

            observation = await rag_tool.ainvoke({"query": query, "k": 5})
            finding = {"query": query, "observation": observation}

            return {
                "research_findings": [finding],
                "pending_query": None,
                "agent_messages": agent_msg_update,
            }

        return researcher_node

    def _make_critic_node(self):
        """Build the critic node closure."""

        async def critic_node(state: MultiAgentState) -> dict:
            findings_summary = "\n\n".join(
                f"Finding {i + 1}: query={f['query']}\n  Observation: {f['observation']}"
                for i, f in enumerate(state["research_findings"])
            )
            response = await self._critic_llm.ainvoke(
                [
                    SystemMessage(content=CRITIC_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Question: {state['question']}\n\n"
                            f"Findings so far:\n{findings_summary}"
                        )
                    ),
                ]
            )
            verdict: CriticVerdict = response["parsed"]
            raw_message: AIMessage = response["raw"]
            new_revisions = state.get("revisions", 0) + (
                1 if verdict.action == "revise" else 0
            )

            updates: dict = {
                "agent_messages": [raw_message],
                "critic_feedback": verdict.rationale,
                "revisions": new_revisions,
            }
            # Promote to synthesize if the critic is satisfied OR we've hit the cap.
            if verdict.action == "synthesize" or new_revisions > self.max_revisions:
                updates["pending_query"] = None
                updates["critic_decision"] = "synthesizer"
            else:
                updates["pending_query"] = verdict.follow_up_query or state["question"]
                updates["critic_decision"] = "researcher"

            return updates

        return critic_node

    def _make_synthesizer_node(self):
        """Build the synthesizer node closure."""

        async def synthesizer_node(state: MultiAgentState) -> dict:
            findings_block = "\n\n".join(
                f"[Finding {i + 1}] query={f['query']}\n{f['observation']}"
                for i, f in enumerate(state["research_findings"])
            )
            response = await self._synthesizer_llm.ainvoke(
                [
                    SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Original question: {state['question']}\n\n"
                            f"Findings:\n{findings_block}"
                        )
                    ),
                ]
            )
            return {
                "final_answer": _extract_text(response),
                "agent_messages": [response],
            }

        return synthesizer_node

    @staticmethod
    def _route_after_critic(state: MultiAgentState) -> str:
        """Routing decision set by the critic node (stored under `critic_decision`).

        Storing in state and reading here keeps the routing function pure —
        it doesn't re-run the critic, just reads the verdict."""
        decision = state.get("critic_decision", "synthesizer")
        if decision == "researcher":
            return "researcher"
        return "synthesizer"


def _extract_text(message: BaseMessage) -> str:
    """Pull plain text out of an AIMessage, robust to content-block lists."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
    )


def _aggregate_agent_usage(messages: list[BaseMessage]) -> AgentLLMUsage:
    """Sum token usage across researcher, critic, and synthesizer messages."""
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
    """Sum the three roles' LLM cost and each /query call's LLM cost."""
    agent_cost = compute_cost(
        agent_usage.tokens_input, agent_usage.tokens_output, agent_model
    )
    rag_cost = sum(
        compute_cost(call.tokens_input, call.tokens_output, call.model)
        for call in rag_calls
    )
    return agent_cost + rag_cost
