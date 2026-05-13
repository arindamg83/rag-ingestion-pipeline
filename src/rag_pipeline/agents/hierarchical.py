"""Production Hierarchical (Manager-Worker) agent for RAG.

A supervisor LLM classifies the question and delegates to one of three
specialist workers, each with a different research strategy:

    Manager
       │
       ├─→ ShallowWorker  (1 RAG call — narrow factual lookup)
       │
       ├─→ BroadWorker    (N parallel RAG calls — multi-faceted question)
       │
       └─→ DeepWorker     (sequential refinement — query 2 informed by query 1)
                                                                     │
                                                              Synthesizer
                                                                     │
                                                                    END

Industry references: OpenAI Swarm, LangGraph supervisor pattern, AWS Bedrock
Agents collaboration mode. The supervisor pattern's value over a single
generalist agent is that each specialist can run a different cost/quality
strategy — broad questions don't pay for sequential refinement; narrow
factual lookups don't pay for parallel breadth.

Cost accounting attributes tokens to:
- Manager LLM (one classification call)
- Worker LLM calls (zero for shallow; one query-generation call for broad;
  one refinement call for deep)
- /query LLM calls (accumulated via UsageTracker)
- Synthesizer LLM call (one final answer)
"""

from __future__ import annotations

import asyncio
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


# How many parallel queries the BroadWorker fans out.
BROAD_WORKER_FANOUT = 3


class ManagerDecision(BaseModel):
    """The supervisor's routing decision."""

    worker: str = Field(
        ...,
        description=(
            "Which worker to dispatch. One of: 'shallow' (single fact lookup), "
            "'broad' (multi-faceted question), 'deep' (requires refinement)."
        ),
    )
    rationale: str = Field(
        ...,
        description="Brief justification — visible to the user and used for trace review.",
    )


class BroadQueries(BaseModel):
    """Multi-faceted query expansion for the BroadWorker."""

    queries: list[str] = Field(
        ...,
        description=(
            "2-4 distinct, complementary queries that together cover the question. "
            "Each must address a different facet — do not paraphrase the same idea."
        ),
    )


class HierarchicalState(TypedDict, total=False):
    """Shared state across the manager-worker hierarchy."""

    question: str
    worker_type: str  # "shallow", "broad", or "deep" — set by manager
    research_findings: Annotated[list[dict], operator.add]
    final_answer: str | None
    agent_messages: Annotated[list[BaseMessage], operator.add]


@dataclass
class AgentLLMUsage:
    """Aggregated tokens across manager + worker(s) + synthesizer."""

    tokens_input: int = 0
    tokens_output: int = 0
    calls: int = 0


@dataclass
class HierarchicalResult:
    """End-to-end result of one Hierarchical run."""

    question: str
    answer: str
    worker_used: str  # "shallow", "broad", or "deep" — what the manager picked
    research_findings: list[dict]
    rag_calls: list[RAGCallRecord]
    agent_usage: AgentLLMUsage
    cost_usd: float
    latency_seconds: float

    @property
    def iterations(self) -> int:
        """Number of /query calls — varies by worker chosen."""
        return len(self.rag_calls)


MANAGER_SYSTEM_PROMPT = """You are a research supervisor classifying a user question.

Choose exactly one of three workers based on the question's research profile:

- 'shallow': single fact lookup, narrow scope, one clear answer expected.
  Examples: "Who was the CDR on Apollo 11?" "When did Apollo 11 land?"

- 'broad': multi-faceted question requiring coverage across distinct sub-topics.
  Examples: "Describe the Apollo 11 crew and their roles."
            "What were the main scientific objectives of Apollo 11?"

- 'deep': requires sequential refinement — the first search informs the next.
  Examples: "Compare the navigation systems of Apollo 11 and the Lunar Module."
            "How did decisions made before launch affect the landing approach?"

Bias toward 'shallow' when the question has a single concrete answer.
"""


BROAD_QUERY_SYSTEM_PROMPT = """You are expanding a multi-faceted question into 2-4 complementary search queries.

Each query must address a distinct facet of the question. Do NOT paraphrase the same idea — every query should retrieve different information. Keep queries focused and concrete.
"""


DEEP_REFINE_SYSTEM_PROMPT = """You are refining a research query based on what was already found.

You will see the original question, the first search query, and the first observation. Produce ONE follow-up query that fills a specific gap in the first observation. The follow-up should:
- Be concrete and answerable by a single knowledge-base search.
- Target information NOT covered by the first observation.
- Directly help answer the original question.

Output the query alone. No preamble."""


SYNTHESIS_SYSTEM_PROMPT = """You are a synthesis specialist writing the final answer.

You will see the original question, the worker that handled it, and the research findings. Produce a concise, grounded answer. Rules:
- Cite source numbers ([1], [2], ...) when supported by findings.
- Do not introduce facts not in the findings.
- If findings are incomplete, say so rather than padding."""


class HierarchicalAgent:
    """Manager dispatches to specialist workers based on question profile.

    Usage:
        agent = HierarchicalAgent(base_url="http://localhost:8000")
        result = await agent.run("What were Apollo 11's scientific objectives?")
        print(f"Worker chosen: {result.worker_used}")
        print(result.answer)
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        model: str = "claude-sonnet-4-5",
        api_key: str | None = None,
    ):
        """Initialize the hierarchical agent.

        Args:
            base_url: Root URL of the RAG API.
            model: Anthropic Claude model identifier. In production you might
                use a cheaper model for the manager (classification is easy)
                and a stronger one for synthesis.
            api_key: Anthropic API key. If None, langchain-anthropic falls back
                to `os.environ['ANTHROPIC_API_KEY']`. Pass this explicitly when
                the key is in pydantic Settings but not exported to the shell.
        """
        self.base_url = base_url
        self.model = model
        llm_kwargs: dict = {"model": model}
        if api_key is not None:
            llm_kwargs["api_key"] = api_key
        self._llm = ChatAnthropic(**llm_kwargs)
        # Exposed for test override.
        self._manager_llm = self._llm.with_structured_output(
            ManagerDecision, include_raw=True
        )
        self._broad_query_llm = self._llm.with_structured_output(
            BroadQueries, include_raw=True
        )
        self._deep_refine_llm = self._llm
        self._synthesizer_llm = self._llm

    async def run(self, question: str) -> HierarchicalResult:
        """Run the manager-worker hierarchy end-to-end.

        Args:
            question: The user's question.

        Returns:
            HierarchicalResult with the worker chosen, findings, answer, and metrics.

        Raises:
            ValueError: If the question is empty.
            RuntimeError: If the graph terminates without producing an answer.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        tracker = UsageTracker()
        rag_tool = build_rag_tool(self.base_url, tracker)
        graph = self._build_graph(rag_tool)

        initial_state: HierarchicalState = {
            "question": question,
            "worker_type": "",
            "research_findings": [],
            "final_answer": None,
            "agent_messages": [],
        }

        start = time.time()
        final_state = await graph.ainvoke(initial_state, config={"recursion_limit": 20})
        latency = time.time() - start

        if not final_state.get("final_answer"):
            raise RuntimeError(
                "Hierarchical agent terminated without a final answer. "
                "Check the synthesizer output."
            )

        agent_usage = _aggregate_agent_usage(final_state.get("agent_messages", []))
        cost_usd = _compute_total_cost(agent_usage, tracker.calls, self.model)

        return HierarchicalResult(
            question=question,
            answer=final_state["final_answer"],
            worker_used=final_state.get("worker_type", ""),
            research_findings=final_state.get("research_findings", []),
            rag_calls=tracker.calls,
            agent_usage=agent_usage,
            cost_usd=cost_usd,
            latency_seconds=latency,
        )

    def _build_graph(self, rag_tool) -> StateGraph:
        """Build manager → (one of three workers) → synthesizer → END."""
        workflow = StateGraph(HierarchicalState)
        workflow.add_node("manager", self._make_manager_node())
        workflow.add_node("shallow", self._make_shallow_worker_node(rag_tool))
        workflow.add_node("broad", self._make_broad_worker_node(rag_tool))
        workflow.add_node("deep", self._make_deep_worker_node(rag_tool))
        workflow.add_node("synthesizer", self._make_synthesizer_node())

        workflow.set_entry_point("manager")
        workflow.add_conditional_edges(
            "manager",
            self._route_after_manager,
            {"shallow": "shallow", "broad": "broad", "deep": "deep"},
        )
        workflow.add_edge("shallow", "synthesizer")
        workflow.add_edge("broad", "synthesizer")
        workflow.add_edge("deep", "synthesizer")
        workflow.add_edge("synthesizer", END)
        return workflow.compile()

    def _make_manager_node(self):
        """Build the manager (supervisor) closure."""

        async def manager_node(state: HierarchicalState) -> dict:
            response = await self._manager_llm.ainvoke(
                [
                    SystemMessage(content=MANAGER_SYSTEM_PROMPT),
                    HumanMessage(content=f"Question: {state['question']}"),
                ]
            )
            decision: ManagerDecision = response["parsed"]
            raw_message: AIMessage = response["raw"]
            # Defensive: clamp unknown values to a safe default.
            worker = decision.worker if decision.worker in ("shallow", "broad", "deep") else "shallow"
            return {
                "worker_type": worker,
                "agent_messages": [raw_message],
            }

        return manager_node

    def _make_shallow_worker_node(self, rag_tool):
        """Single RAG call using the question itself as the query."""

        async def shallow_node(state: HierarchicalState) -> dict:
            observation = await rag_tool.ainvoke({"query": state["question"], "k": 5})
            return {
                "research_findings": [{"query": state["question"], "observation": observation}],
            }

        return shallow_node

    def _make_broad_worker_node(self, rag_tool):
        """LLM generates 2-4 query variations → parallel RAG calls."""

        async def broad_node(state: HierarchicalState) -> dict:
            response = await self._broad_query_llm.ainvoke(
                [
                    SystemMessage(content=BROAD_QUERY_SYSTEM_PROMPT),
                    HumanMessage(content=f"Question: {state['question']}"),
                ]
            )
            broad: BroadQueries = response["parsed"]
            raw_message: AIMessage = response["raw"]
            queries = broad.queries[:BROAD_WORKER_FANOUT]  # cap fanout

            # Parallel /query calls — this is where the broad worker earns its name.
            observations = await asyncio.gather(
                *[rag_tool.ainvoke({"query": q, "k": 5}) for q in queries]
            )
            findings = [
                {"query": q, "observation": obs} for q, obs in zip(queries, observations)
            ]
            return {
                "research_findings": findings,
                "agent_messages": [raw_message],
            }

        return broad_node

    def _make_deep_worker_node(self, rag_tool):
        """Two sequential RAG calls — second query refined based on first observation."""

        async def deep_node(state: HierarchicalState) -> dict:
            # First pass: search using the question directly.
            first_obs = await rag_tool.ainvoke({"query": state["question"], "k": 5})

            # Refine: LLM produces a focused follow-up based on what's missing.
            refine_response = await self._deep_refine_llm.ainvoke(
                [
                    SystemMessage(content=DEEP_REFINE_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Original question: {state['question']}\n\n"
                            f"First query: {state['question']}\n"
                            f"First observation: {first_obs}"
                        )
                    ),
                ]
            )
            follow_up_query = _extract_text(refine_response).strip()

            second_obs = await rag_tool.ainvoke({"query": follow_up_query, "k": 5})

            return {
                "research_findings": [
                    {"query": state["question"], "observation": first_obs},
                    {"query": follow_up_query, "observation": second_obs},
                ],
                "agent_messages": [refine_response],
            }

        return deep_node

    def _make_synthesizer_node(self):
        """Final answer from accumulated findings."""

        async def synthesizer_node(state: HierarchicalState) -> dict:
            findings_block = "\n\n".join(
                f"[Finding {i + 1}] query={f['query']}\n{f['observation']}"
                for i, f in enumerate(state["research_findings"])
            )
            response = await self._synthesizer_llm.ainvoke(
                [
                    SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Original question: {state['question']}\n"
                            f"Worker used: {state.get('worker_type', '')}\n\n"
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
    def _route_after_manager(state: HierarchicalState) -> str:
        """Read the manager's `worker_type` and route to that node."""
        return state.get("worker_type", "shallow") or "shallow"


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
    """Sum token usage across all role messages."""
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
    """Sum all role LLM cost + /query LLM cost."""
    agent_cost = compute_cost(
        agent_usage.tokens_input, agent_usage.tokens_output, agent_model
    )
    rag_cost = sum(
        compute_cost(call.tokens_input, call.tokens_output, call.model)
        for call in rag_calls
    )
    return agent_cost + rag_cost
