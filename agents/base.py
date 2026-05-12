"""Abstract base class for all agent implementations."""

from abc import ABC, abstractmethod
from langgraph.graph import StateGraph
from agents.state import AgentState


class BaseAgent(ABC):
    """Base class for all LangGraph agent architectures.

    Enforces a common interface across different agent patterns (ReAct,
    Plan-and-Execute, Multi-Agent, Hierarchical). Each agent compiles
    a LangGraph workflow and exposes a `run()` method for execution.
    """

    @abstractmethod
    def build_graph(self) -> StateGraph:
        """Build the LangGraph workflow.

        Returns:
            Compiled StateGraph ready for execution

        Implementation notes:
            - Define nodes (functions that update state)
            - Define edges (transitions between nodes)
            - Set entry point and termination conditions
            - Return workflow.compile()
        """
        ...

    @abstractmethod
    async def run(self, question: str) -> AgentState:
        """Execute the agent workflow on a question.

        Args:
            question: User's input question

        Returns:
            Final AgentState with answer, sources, and metadata

        Implementation notes:
            - Initialize state with question and metadata
            - Invoke the compiled graph
            - Return final state
        """
        ...
