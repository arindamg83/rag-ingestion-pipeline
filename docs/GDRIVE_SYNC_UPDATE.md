# Google Drive Documents - Sync Update (May 12, 2026)

## Summary

The Google Drive "RAG Ingestion Pipeline Build" document is **severely out of date** (last updated April 14, 2026). Major work completed since then includes:

### Completed Since April 14:
- ✅ **Phase 2 (May 5-7):** Full RAG query layer with 3 LLM providers, streaming, source attribution
- ✅ **Phase 2.1 (May 8):** Hardening - factories, typed exceptions, async fixes, 335→340 tests
- ✅ **Phase 3 partial (May 11 AM):** Multi-stage Dockerfile + docker-compose with Phoenix sidecar
- ✅ **Eval Framework v1 (May 11):** MAJOR UNPLANNED WORK
  - Apollo 11 multimodal corpus (~99 MB: PDF, audio, images, HTML)
  - 200 Q&A pairs (30 gold-tagged + 170 synthetic)
  - Calibrated LLM judges (1.000 / 0.920 agreement vs humans)
  - Tier 1 & 2 metrics with baseline numbers
  - Phoenix tracing integration
  - Two-tier CI (PR-gating + nightly)
  - 371 total tests (was 335)
  - ~$2.30 total spend
  - 23 commits in one day

### Current Status (May 12, 2026):
- **Phase 0-2.1:** ✅ Complete
- **Phase 3 (Docker):** ✅ Complete
- **Eval Framework:** ✅ Complete
- **Phase 3 (Cloud):** ⬜ Pending (App Runner / Fly.io + OpenSearch Serverless)
- **LangGraph:** ⬜ Pending (target May 13-15)
- **Phase 4:** ⬜ Deferred (design doc only)

## Baseline Eval Numbers (n=30 gold Q&A pairs)

| Metric | Score | Status |
|--------|-------|--------|
| hit_rate@5 | 0.567 | Retrieval is weakest link |
| recall@5 | 0.533 | |
| MRR | 0.436 | |
| context_precision | 0.434 | |
| faithfulness | 0.867 | Generation stays grounded ✓ |
| answer_relevance | 0.793 | |
| task_success | 0.690 | Bottlenecked by retrieval |

**Diagnostic:** Retrieval quality limits overall task success. Generation is solid when context is good.

## Key Repo Status

- **Branch:** develop (ahead of main by eval framework commits)
- **Tests:** 371 passing (146 → 335 → 371 progression)
- **Modified file:** tests/evals/golden/qa_pairs.jsonl (unstaged)
- **Last 5 commits:** All May 11-12, mostly docs + CI fixes post-eval-framework
- **Push status:** 8+ commits ahead on origin/develop (held per push discipline)

## What Needs Updating in Google Drive

### 1. "RAG Ingestion Pipeline Build" (last updated April 14)
**Status:** Completely stale. Shows Phase 1 as "Next" when it's been complete for weeks.

**Recommended action:**
- Update the PHASE STATUS OVERVIEW table to reflect current reality
- Add new "Eval Framework" row (✅ Complete, May 11, 2026)
- Update Phase 3 to show partial completion (Docker ✅, Cloud ⬜)
- Add baseline eval numbers table
- Update "What's Built" section with Phase 2-2.1 details

### 2. "RAG Build — Week of May 11 Revised Plan" (last updated May 11)
**Status:** Partially accurate but missing Day 7 eval framework completion.

**Recommended action:**
- Mark "Mon May 11 — LIGHT (Evals + Git hygiene)" as ✅ COMPLETE but note it turned into a full eval framework build (not light at all)
- Add note: "Eval framework shipped as unplanned interrupt — 23 commits, ~$2.30 spend, 371 tests"
- Update Tue May 12 status (TODAY)

### 3. Consider creating:
- **"RAG Pipeline - Current Status Dashboard"** — single-page status snapshot with key metrics
- Or just update the existing docs with a "LAST UPDATED: May 12, 2026" header

## Repo Documentation Status

✅ **CLAUDE.md** — Current (reflects Phase 3 partial, eval framework, test count)
✅ **docs/SPRINT.md** — Current (Day 7 captured with eval framework interrupt)
✅ **docs/EVAL.md** — Created May 11
✅ **docs/EVAL_BASELINE.md** — Created May 11
✅ **docs/architecture.md** — Assumed current (check if needed)

## Action Items for User

1. **Review this sync document**
2. **Decide:** Manually update Google Drive docs OR create fresh "May 12 Update" versions
3. **Cloud deploy decision:** App Runner vs Fly.io (blocks Phase 3 completion)
4. **Verify:** Does `docs/architecture.md` reflect Phase 2-2.1 changes? (RAG query layer, factories, etc.)

---

**Prepared:** May 12, 2026  
**By:** Claude Code session analyzing Google Drive vs repo state
