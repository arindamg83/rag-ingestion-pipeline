"""Pydantic state models for agent workflows."""

from dataclasses import dataclass
from typing import TypedDict


class AgentState(TypedDict, total=False):
    """Base state schema for all agent workflows.

    Attributes:
        question: User's input question
        answer: Final generated answer
        sources: Retrieved source chunks with metadata
        metadata: Agent execution metadata (cost, latency, LLM calls)
    """
    question: str
    answer: str
    sources: list[dict]
    metadata: dict


@dataclass
class AgentMetadata:
    """Execution metadata captured by all agents.

    Used for cost/latency analysis in comparison study.
    """
    llm_calls: int = 0
    rag_calls: int = 0
    start_time: float = 0.0
    end_time: float = 0.0
    tokens_input: int = 0
    tokens_output: int = 0
    cost_usd: float = 0.0

    @property
    def latency_seconds(self) -> float:
        """Compute latency from start/end timestamps."""
        return self.end_time - self.start_time if self.end_time > 0 else 0.0
