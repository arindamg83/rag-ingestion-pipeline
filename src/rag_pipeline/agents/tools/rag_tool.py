"""LangChain-compatible RAG tool.

Wraps the /query HTTP endpoint as a LangChain tool that agents can invoke.
The tool returns the LLM-generated answer plus a compact source summary;
token usage from the /query call is recorded in a shared `UsageTracker` so
the agent can report end-to-end costs without bypassing the service boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


class RAGQueryInput(BaseModel):
    """Input schema for the RAG search tool.

    The schema is exposed to the LLM so it knows how to call the tool; keep
    descriptions short and concrete — they materially affect tool-use quality.
    """

    query: str = Field(
        ...,
        description="A focused search query. Prefer narrow, factual questions over broad ones.",
    )
    k: int = Field(
        5,
        ge=1,
        le=20,
        description="Number of source chunks to retrieve. Use 3-5 for narrow questions, 8-10 for broad ones.",
    )


@dataclass
class RAGCallRecord:
    """One /query call's record. Used for cost attribution and tracing."""

    query: str
    k: int
    answer: str
    sources_count: int
    tokens_input: int
    tokens_output: int
    model: str


@dataclass
class UsageTracker:
    """Accumulates /query call records across a single agent run.

    Passed by reference to the tool factory so the tool's HTTP call side-effects
    land in a tracker the caller can read after the agent finishes.
    """

    calls: list[RAGCallRecord] = field(default_factory=list)

    @property
    def total_tokens_input(self) -> int:
        return sum(c.tokens_input for c in self.calls)

    @property
    def total_tokens_output(self) -> int:
        return sum(c.tokens_output for c in self.calls)

    @property
    def call_count(self) -> int:
        return len(self.calls)


def build_rag_tool(
    base_url: str,
    usage_tracker: UsageTracker,
    timeout_seconds: float = 30.0,
) -> StructuredTool:
    """Build a LangChain tool that searches the RAG knowledge base.

    The tool calls /query over HTTP — this is the same boundary an external
    agent runtime (LangGraph Cloud, Bedrock Agents) would call. Token usage
    from the /query LLM call is recorded in `usage_tracker` so the caller can
    surface end-to-end costs.

    Args:
        base_url: Root URL of the RAG API (e.g., "http://localhost:8000").
        usage_tracker: Shared tracker that accumulates /query call records.
            Pass a fresh instance per agent run to keep accounting per-question.
        timeout_seconds: HTTP timeout for /query calls.

    Returns:
        A StructuredTool ready to pass to `create_react_agent(tools=[...])`.
    """
    base_url = base_url.rstrip("/")

    async def _search(query: str, k: int = 5) -> str:
        """Search the knowledge base and return a grounded answer with sources."""
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.post(
                f"{base_url}/query",
                json={"query": query, "k": k, "max_tokens": 1024},
            )
            response.raise_for_status()
            data = response.json()

        usage_tracker.calls.append(
            RAGCallRecord(
                query=query,
                k=k,
                answer=data["answer"],
                sources_count=len(data["sources"]),
                tokens_input=data["usage"]["tokens_input"],
                tokens_output=data["usage"]["tokens_output"],
                model=data["usage"]["model"],
            )
        )

        return _format_for_agent(data["answer"], data["sources"])

    return StructuredTool.from_function(
        coroutine=_search,
        name="search_knowledge_base",
        description=(
            "Search the knowledge base for information. Returns a grounded answer "
            "with cited sources. Use this for any factual question that requires "
            "looking up information. Call multiple times with different queries "
            "if you need to gather information from different angles."
        ),
        args_schema=RAGQueryInput,
    )


def _format_for_agent(answer: str, sources: list[dict]) -> str:
    """Format a /query response into a compact string for the agent.

    The LLM sees this as the tool's output. We surface the answer and source
    citations so the agent can reason about coverage and credibility, but skip
    the full chunk text to keep the context window lean.
    """
    citation_lines = []
    for i, source in enumerate(sources, start=1):
        meta = source.get("metadata", {})
        filename = meta.get("filename", "unknown")
        page = meta.get("page")
        page_str = f", p.{page}" if page is not None else ""
        score = source.get("score", 0.0)
        citation_lines.append(f"  [{i}] {filename}{page_str} (score: {score:.2f})")

    if citation_lines:
        return f"{answer}\n\nSources:\n" + "\n".join(citation_lines)
    return f"{answer}\n\n(No sources retrieved.)"
