"""Production ReAct agent for RAG.

Implements the ReAct pattern (Yao et al., 2022) using LangChain's
`create_agent` (LangGraph V1+ idiom) and `langchain-anthropic`. The agent
reasons about which knowledge-base searches to run, executes them via a
structured tool, observes the results, and iterates until it can answer
the original question.

Cost accounting is captured end-to-end:
- The agent's own LLM calls (ChatAnthropic) — extracted from message metadata.
- The /query tool's LLM calls — accumulated in a per-run UsageTracker.

This is the first production agent in the comparison study. Its patterns
(LangChain integration, callback-free cost capture, HTTP tool boundary)
become the template for Plan-and-Execute, Multi-Agent, and Hierarchical.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from rag_pipeline.agents.cost import compute_cost
from rag_pipeline.agents.tools.rag_tool import RAGCallRecord, UsageTracker, build_rag_tool


DEFAULT_SYSTEM_PROMPT = """You are a research assistant with access to a knowledge base via the search_knowledge_base tool.

Your goal is to answer the user's question accurately and concisely, grounded in the knowledge base.

Approach:
1. Plan: think about what specific information you need.
2. Search: call search_knowledge_base with a focused query.
3. Reflect: does the result answer the question, or do you need more?
4. Iterate: if needed, search again with refined queries — but stop as soon as you can answer.

Rules:
- Cite source numbers ([1], [2]) when you use information from a search result.
- If the knowledge base does not contain enough information, say so clearly.
- Do not make up facts. Only state what the search results support.
- Be concise. Do not pad answers with unnecessary preamble.
"""


@dataclass
class AgentLLMUsage:
    """Aggregated token usage from the agent's own LLM calls (not the /query tool)."""

    tokens_input: int = 0
    tokens_output: int = 0
    calls: int = 0


@dataclass
class ReActResult:
    """End-to-end result of one ReAct run.

    Captures everything the comparison study needs: answer quality (via final
    text), cost (agent + tool), latency, and a full reasoning trace.
    """

    question: str
    answer: str
    messages: list[BaseMessage]
    rag_calls: list[RAGCallRecord]
    agent_usage: AgentLLMUsage
    cost_usd: float
    latency_seconds: float

    @property
    def iterations(self) -> int:
        """How many times the agent invoked the search tool."""
        return len(self.rag_calls)


class ReActAgent:
    """ReAct agent that answers questions by iteratively searching the knowledge base.

    Usage:
        agent = ReActAgent(base_url="http://localhost:8000")
        result = await agent.run("What happened during Apollo 11?")
        print(result.answer)
        print(f"Cost: ${result.cost_usd:.4f}, Iterations: {result.iterations}")
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        model: str = "claude-sonnet-4-5",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = 5,
        api_key: str | None = None,
    ):
        """Initialize the ReAct agent.

        Args:
            base_url: Root URL of the RAG API.
            model: Anthropic Claude model identifier.
            system_prompt: System prompt that shapes the agent's reasoning.
            max_iterations: Hard limit on agent loop iterations. Guards against
                runaway tool-calling on degenerate inputs. The LangGraph
                recursion_limit is set to ~2x this (one LLM call + one tool
                call per iteration).
            api_key: Anthropic API key. If None, langchain-anthropic falls back
                to `os.environ['ANTHROPIC_API_KEY']`. Pass this explicitly when
                the key only lives in pydantic settings (i.e., a `.env` file
                that wasn't exported into the shell environment).
        """
        self.base_url = base_url
        self.model = model
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        # Only pass api_key when provided — `None` would override env detection.
        llm_kwargs: dict = {"model": model}
        if api_key is not None:
            llm_kwargs["api_key"] = api_key
        self._llm = ChatAnthropic(**llm_kwargs)

    async def run(self, question: str) -> ReActResult:
        """Run the agent end-to-end on one question.

        Args:
            question: User's question.

        Returns:
            A ReActResult with the answer, reasoning trace, and cost/latency metrics.

        Raises:
            ValueError: If the question is empty.
            RuntimeError: If the agent exceeds max_iterations without producing
                an answer.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        tracker = UsageTracker()
        tool = build_rag_tool(self.base_url, tracker)
        agent = create_agent(
            self._llm,
            tools=[tool],
            system_prompt=self.system_prompt,
        )

        initial_state = {"messages": [HumanMessage(content=question)]}
        # Each iteration costs roughly two graph steps (LLM + tool).
        recursion_limit = self.max_iterations * 2 + 1

        start = time.time()
        final_state = await agent.ainvoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
        latency = time.time() - start

        answer = _extract_final_answer(final_state["messages"])
        agent_usage = _aggregate_agent_usage(final_state["messages"])
        cost_usd = _compute_total_cost(agent_usage, tracker.calls, self.model)

        return ReActResult(
            question=question,
            answer=answer,
            messages=final_state["messages"],
            rag_calls=tracker.calls,
            agent_usage=agent_usage,
            cost_usd=cost_usd,
            latency_seconds=latency,
        )


def _extract_final_answer(messages: list[BaseMessage]) -> str:
    """Pull the final assistant text out of the message trace.

    `create_react_agent` ends on an AIMessage with no tool calls — that
    message's content is the answer. Walk backwards for the last such message
    so this is robust to trailing tool messages (shouldn't happen, but cheap
    insurance).
    """
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            content = msg.content
            if isinstance(content, str):
                return content
            # AIMessage.content can be a list of content blocks for some models.
            return "".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            )
    raise RuntimeError(
        "Agent did not produce a final answer — check max_iterations and tool output."
    )


def _aggregate_agent_usage(messages: list[BaseMessage]) -> AgentLLMUsage:
    """Sum token usage across every AIMessage produced by the agent.

    langchain-anthropic attaches `usage_metadata` to each AIMessage with
    `input_tokens` / `output_tokens`. Messages without metadata (e.g., older
    fakes used in tests) contribute zero.
    """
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
    return AgentLLMUsage(
        tokens_input=total_input,
        tokens_output=total_output,
        calls=calls,
    )


def _compute_total_cost(
    agent_usage: AgentLLMUsage,
    rag_calls: list[RAGCallRecord],
    agent_model: str,
) -> float:
    """Sum agent LLM cost and /query tool LLM cost.

    Two cost streams need attribution:
    1. The agent's own ChatAnthropic calls (`agent_model`).
    2. Each /query invocation's internal LLM call (`call.model`).
    """
    agent_cost = compute_cost(
        agent_usage.tokens_input, agent_usage.tokens_output, agent_model
    )
    rag_cost = sum(
        compute_cost(call.tokens_input, call.tokens_output, call.model)
        for call in rag_calls
    )
    return agent_cost + rag_cost
