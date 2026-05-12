"""Baseline agent: simple single-call RAG workflow.

This is the simplest possible agent - just calls /query once and returns the answer.
Establishes baseline metrics for comparison with more complex architectures.
"""

import time
from langgraph.graph import StateGraph, END
import httpx

from agents.base import BaseAgent
from agents.state import AgentState, AgentMetadata


class BaselineAgent(BaseAgent):
    """Baseline agent with single RAG call.

    Architecture: Question → RAG → Answer

    This is the control group for the comparison study. Equivalent to calling
    `/query` directly, but instrumented for cost/latency tracking.
    """

    def __init__(self, base_url: str = "http://localhost:8000"):
        """Initialize baseline agent.

        Args:
            base_url: Base URL of the RAG API (default: localhost:8000)
        """
        self.base_url = base_url.rstrip("/")
        self.graph = self.build_graph()

    def build_graph(self) -> StateGraph:
        """Build the LangGraph workflow.

        Returns:
            Compiled StateGraph with single query node
        """
        workflow = StateGraph(AgentState)
        workflow.add_node("query", self._query_node)
        workflow.set_entry_point("query")
        workflow.add_edge("query", END)
        return workflow.compile()

    async def _query_node(self, state: AgentState) -> AgentState:
        """Query the RAG endpoint once.

        Args:
            state: Current agent state with question

        Returns:
            Updated state with answer, sources, and metadata
        """
        start_time = time.time()

        # Call /query endpoint via HTTP
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{self.base_url}/query",
                json={
                    "query": state["question"],
                    "k": 5,
                    "max_tokens": 1024
                }
            )
            response.raise_for_status()
            data = response.json()

        end_time = time.time()

        # Update metadata
        metadata = state.get("metadata", {})
        if isinstance(metadata, dict):
            metadata.update({
                "llm_calls": 1,
                "rag_calls": 1,
                "start_time": state.get("metadata", {}).get("start_time", start_time),
                "end_time": end_time,
            })

        return {
            **state,
            "answer": data["answer"],
            "sources": data["sources"],
            "metadata": metadata
        }

    async def run(self, question: str) -> AgentState:
        """Execute the baseline agent workflow.

        Args:
            question: User's input question

        Returns:
            Final AgentState with answer, sources, and metadata
        """
        # Initialize state
        initial_state: AgentState = {
            "question": question,
            "answer": "",
            "sources": [],
            "metadata": {
                "llm_calls": 0,
                "rag_calls": 0,
                "start_time": time.time(),
                "end_time": 0.0,
                "tokens_input": 0,
                "tokens_output": 0,
                "cost_usd": 0.0,
            }
        }

        # Invoke graph
        final_state = await self.graph.ainvoke(initial_state)
        return final_state
