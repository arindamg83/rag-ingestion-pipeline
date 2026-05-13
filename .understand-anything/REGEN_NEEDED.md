# Knowledge graph needs regeneration

Paths in `knowledge-graph.json` and `domain-graph.json` were mechanically
patched after the `src/rag_pipeline/` refactor and the addition of four agent
architectures. The graphs now navigate correctly, but:

- Node summaries / tags / complexity assessments still reflect the pre-refactor
  state of the codebase (they do not know about `agents/react.py`,
  `agents/plan_and_execute.py`, `agents/multi_agent.py`,
  `agents/hierarchical.py`, or `/agent/query`).
- Edges between agents and the LLM provider / RAG layers are missing.

Regenerate when convenient:

```
/understand-anything:understand --full
```

This rebuilds both graphs from scratch and refreshes summaries.
