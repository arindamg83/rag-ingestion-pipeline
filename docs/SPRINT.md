# Sprint Calendar

Day-by-day execution schedule. Status snapshots go here; the canonical project
status lives in [`CLAUDE.md`](../CLAUDE.md).

This file is allowed to go stale once the sprint ends. CLAUDE.md is not.

---

## Sprint: 2026-05-05 → 2026-05-15

**Goal:** Ship RAG query layer + multi-agent LangGraph for portfolio demo.

### Schedule

| Day | Date | Theme | Status |
|----:|------|-------|--------|
| 1 | 2026-05-05 | Phase 2 — LLM providers + VectorStore.search() | ✓ Done |
| 2 | 2026-05-06 | Phase 2 — RAG orchestrator + `/query` endpoint | ✓ Done |
| 3 | 2026-05-07 | Phase 2 — Multi-provider + streaming + attribution | ✓ Done |
| 4 | 2026-05-08 | Phase 2 — Ship + LinkedIn post #1 | ✓ Done (initial); 2.1 hardening followed |
| 5–6 | 2026-05-09 → 2026-05-10 | Light work / DDIA reading | — |
| 7 | 2026-05-11 | Phase 3 — Multi-stage Dockerfile + docker-compose | — |
| 8 | 2026-05-12 | Phase 3 — Cloud deploy (App Runner / Fly.io) + Loom #1 | — |
| 9 | 2026-05-13 | LangGraph — 2-agent graph (Researcher + Synthesizer) | — |
| 10 | 2026-05-14 | LangGraph — Critic agent + routing + LangSmith review | — |
| 11 | 2026-05-15 | LangGraph — Streamlit demo + Loom #2 + LinkedIn #3 | — |

### Phase 2.1 Hardening (interrupt — done before Phase 3)

After Phase 2 was shipped, an Opus-led review found 4 critical issues:
- LLM provider factory missing — only Anthropic actually worked
- `/query/stream` reaching into `RAGOrchestrator` private attributes
- Sync `generate()` blocking the async event loop
- Zero tests for OpenAI / Bedrock providers

All fixed before resuming Phase 3. Findings + fix log: see git history around
2026-05-05 and the hardening plan in `.claude/plans/`.

### Day 7 (Phase 3 — Docker)

- [ ] Multi-stage Dockerfile (builder + slim runtime)
- [ ] docker-compose.yml: api + opensearch services (extend current dev-only file)
- [ ] README quickstart: `docker-compose up` instructions
- [ ] Smoke test: full stack runs in containers, `/health` returns `ok`

### Day 8 (Phase 3 — Cloud Deploy + Loom Demo)

- [ ] Deploy to App Runner (AWS) or Fly.io (fallback)
- [ ] Provision OpenSearch Serverless cluster, wire `OPENSEARCH_URL`
- [ ] Add AWS SigV4 auth path to VectorStore (managed cluster requires it)
- [ ] Record Loom #1: 2-min demo of `/ingest` + `/query`

### Days 9–11 (LangGraph)

- [ ] Day 9: 2-agent graph — Researcher (calls `/query`) + Synthesizer
- [ ] Day 9: LangSmith tracing setup
- [ ] Day 10: Add Critic agent or Router (RAG vs Tavily/Exa web search)
- [ ] Day 11: Streamlit demo UI + Mermaid architecture diagram
- [ ] Day 11: Record Loom #2; pin GitHub repo

### Risks & Fallbacks

| Risk | Fallback |
|------|----------|
| App Runner blocked on permissions | Fly.io (no AWS account needed) |
| OpenSearch Serverless slow to provision | Use managed OpenSearch cluster |
| LangGraph routing too complex for Day 11 ship | Drop Critic; ship 2-agent chain only |
| Streaming SSE cross-browser flake | Ship sync `/query` only; defer streaming demo |
