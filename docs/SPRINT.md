# Sprint Calendar

> **Archived: 2026-05-15.** Build phase complete; this file is no longer maintained. Kept as a "show your work" record of the day-by-day execution. For current project status, see [`CLAUDE.md`](../CLAUDE.md). For the eval-experiment journal that continues to be maintained, see [`EVAL_EXPERIMENTS.md`](EVAL_EXPERIMENTS.md).

---

## Sprint: 2026-05-05 → 2026-05-15 — ✓ Build phase complete

> **Status (2026-05-13):** Engineering build phase ended. All architecture work shipped (RAG core + four-architecture LangGraph comparison study + calibrated n=30 LLM-judge eval harness). Remaining sprint items (cloud deploy, Streamlit, Loom recordings, LinkedIn) are portfolio activities, not build work — tracked in `CLAUDE.md` "Explicit Deferrals" and being handled separately. See `docs/AGENTS.md` for the comparison-study writeup that became the centerpiece deliverable.

**Goal (original):** Ship RAG query layer + multi-agent LangGraph for portfolio demo.

**What actually shipped (exceeded original scope):**
- Four production agent architectures (not two as planned)
- `/agent/query` endpoint with provider-agnostic dependency injection
- Calibrated n=30 LLM-judge eval harness on Apollo 11 corpus
- Src/ layout refactor (out-of-scope but necessary for maintainability)
- 446 unit tests, ruff-clean across the entire repo
- Regenerated knowledge graph + domain graph + ONBOARDING.md

### Schedule

| Day | Date | Theme | Status |
|----:|------|-------|--------|
| 1 | 2026-05-05 | Phase 2 — LLM providers + VectorStore.search() | ✓ Done |
| 2 | 2026-05-06 | Phase 2 — RAG orchestrator + `/query` endpoint | ✓ Done |
| 3 | 2026-05-07 | Phase 2 — Multi-provider + streaming + attribution | ✓ Done |
| 4 | 2026-05-08 | Phase 2 — Ship + LinkedIn post #1 | ✓ Done (initial); 2.1 hardening followed |
| 5–6 | 2026-05-09 → 2026-05-10 | Light work / DDIA reading | — |
| 7 | 2026-05-11 | Phase 3 — Multi-stage Dockerfile + docker-compose | ✓ Done |
| 7 | 2026-05-11 | **Eval framework v1** (unplanned interrupt) | ✓ Done |
| 8 | 2026-05-12 | Phase 3 — Cloud deploy (App Runner / Fly.io) + Loom #1 | Deferred to portfolio phase |
| 9 | 2026-05-13 | LangGraph — 2-agent graph (Researcher + Synthesizer) | ✓ Done — **scope expanded to 4 architectures** |
| 10 | 2026-05-13 | LangGraph — Critic agent + routing | ✓ Done — **Critic is part of Multi-Agent** |
| 10 | 2026-05-13 | **Agent eval harness (n=30 study)** — unplanned, capstone | ✓ Done |
| 11 | 2026-05-13 | LangGraph — Streamlit demo + Loom #2 + LinkedIn #3 | Deferred to portfolio phase |

### Phase 2.1 Hardening (interrupt — done before Phase 3)

After Phase 2 was shipped, an Opus-led review found 4 critical issues:
- LLM provider factory missing — only Anthropic actually worked
- `/query/stream` reaching into `RAGOrchestrator` private attributes
- Sync `generate()` blocking the async event loop
- Zero tests for OpenAI / Bedrock providers

All fixed before resuming Phase 3. Findings + fix log: see git history around
2026-05-05 and the hardening plan in `.claude/plans/`.

### Day 7 (Phase 3 — Docker) — ✓ Done

- [x] Multi-stage Dockerfile (builder + slim runtime)
- [x] docker-compose.yml: api + opensearch services (later extended with Phoenix sidecar by the eval interrupt below)
- [x] README quickstart: `docker-compose up` instructions
- [x] Smoke test: full stack runs in containers, `/health` returns `ok`

Commit: `36ebb7c feat: Phase 3 Day 7 — multi-stage Dockerfile + extended compose stack`

### Day 7 (interrupt) — Eval framework v1 — ✓ Done

Unplanned interrupt. After Phase 3 Day 7 landed in the morning, the rest of the
day went to building a full RAG eval framework — driven by the LinkedIn /
portfolio thesis that "evals are an error-analysis discipline, not a framework
choice." Builds the credible foundation for the long-form system-design video.

**What shipped (23 commits, ~$2.30 spend):**

- **Apollo 11 multimodal corpus** committed (~99 MB across 4 modalities): NASA mission report PDF, 87 MB Apollo 11 highlights audio, AS11-40-5903 + AS11-44-6642 photos, ALSJ HTML transcripts. SHA-256 byte-stability gate via `fetch_corpus.py`.
- **200 Q&A pairs**: 30 hand-curated with verified `gold_chunk_ids` + 170 synthetic via Ragas TestsetGenerator.
- **50 calibration labels** (25 faithfulness + 25 answer_relevance, ~13/12 positive/negative each).
- **Binary LLM judges** (faithfulness, answer_relevance, task_success) with `gpt-4o-mini`, calibrated to **1.000 / 0.920** vs humans — clears Hamel Husain's 0.90 bar. Suite refuses to run below threshold.
- **Tier 1 deterministic metrics** (`hit_rate@k`, `recall@k`, `MRR`, `context_precision`) + **Tier 2 LLM-judge metrics** wired as pytest tests under `eval_tier1` / `eval_tier2` markers.
- **Phoenix tracing** as docker-compose sidecar; auto-instruments OpenAI/Anthropic/Bedrock via openinference. *(Subsequently — May 14, 2026 — Phoenix was also wired into the production FastAPI app at construction time, with FastAPI + HTTPX instrumentation, so `/agent/query` runs render as a single nested trace. See `docs/architecture.md` "Note on Phoenix tracing".)*
- **Two-tier CI**: extended `tests.yml` for PR-gating Tier 1 (~$0.01/run); new `evals-nightly.yml` for Tier 2 (cron 06:00 UTC + `needs-eval` PR label).
- **Production bugs surfaced and fixed**:
  - Chunked Whisper API transcription for files >24 MB (`loaders/audio.py`) — Whisper's 25 MB cap broke the 87 MB Apollo audio.
  - Empty-text pipeline short-circuit (`pipeline.py`) — photos with no OCR text used to crash `OpenAIProvider.embed([])`.
  - `VectorStore.count_documents()` added for fixture diagnostics.
- **Docs**: `docs/EVAL.md` (methodology), `docs/EVAL_EXPERIMENTS.md` (numbers + interpretation), `CLAUDE.md` extended with eval commands + a new "Eval suite" fragile-area subsection.

**Baseline numbers** (n=30 gold-tagged human Q&A; see `docs/EVAL_EXPERIMENTS.md` v1.0 section):

| Metric | Score |
|---|---|
| hit_rate@5 | 0.567 |
| recall@5 | 0.533 |
| MRR | 0.436 |
| context_precision | 0.434 |
| faithfulness | 0.867 |
| answer_relevance | 0.793 |
| task_success | 0.690 |

Diagnostic: retrieval is the weakest link (hit_rate 0.567); generation stays grounded when context is good (faithfulness 0.867); task_success bottlenecked by retrieval. Exactly the kind of signal the thesis predicts evals deliver.

**Manual action still owed** (not blocking): add `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` to GitHub repo Actions secrets so CI passes.

### Day 8 (Phase 3 — Cloud Deploy + Loom Demo) — **Deferred to portfolio phase**

The build phase is complete; the items below are post-build portfolio activities, not in-flight sprint work. They are tracked as explicit deferrals in `CLAUDE.md` under "Explicit Deferrals".

- ☐ Deploy to App Runner (AWS) or Fly.io (fallback) — deferred (~1 day)
- ☐ Provision OpenSearch Serverless cluster, wire `OPENSEARCH_URL` — deferred (part of cloud deploy)
- ☐ Add AWS SigV4 auth path to VectorStore (managed cluster requires it) — deferred (part of cloud deploy)
- ☐ Record Loom #1: 2-min demo of `/ingest` + `/query` — in progress as portfolio activity, not engineering work

### Days 9–11 (LangGraph) — ✓ Done, scope expanded

> **What actually shipped vs the plan below:** the LangGraph delivery grew well past the originally-planned 2-agent graph. We built **four production architectures** (ReAct, Plan-and-Execute, Multi-Agent Collaboration, Hierarchical Manager-Worker) plus a calibrated **n=30 LLM-judge comparison study**. See `docs/AGENTS.md` for the writeup, the leaderboard, and the predictions-calibrated-against-data table. The Loom demos and Streamlit UI remain as portfolio follow-ups; the engineering deliverable exceeded the original sprint scope.

Original plan (kept for historical record):

- [x] Day 9: 2-agent graph — Researcher (calls `/query`) + Synthesizer → **superseded** by 4-architecture study
Day 9: LangSmith tracing setup → deferred (Phoenix tracing wired through eval framework instead)
- [x] Day 10: Add Critic agent or Router (RAG vs Tavily/Exa web search) → **Critic is part of Multi-Agent**; no Tavily/Exa, the comparison study became the deliverable instead
Day 11: Streamlit demo UI + Mermaid architecture diagram → deferred to portfolio phase
Day 11: Record Loom #2; pin GitHub repo → deferred to portfolio phase

### Risks & Fallbacks

| Risk | Fallback |
|------|----------|
| App Runner blocked on permissions | Fly.io (no AWS account needed) |
| OpenSearch Serverless slow to provision | Use managed OpenSearch cluster |
| LangGraph routing too complex for Day 11 ship | Drop Critic; ship 2-agent chain only |
| Streaming SSE cross-browser flake | Ship sync `/query` only; defer streaming demo |
