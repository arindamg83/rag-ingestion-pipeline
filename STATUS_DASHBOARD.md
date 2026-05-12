# RAG Ingestion Pipeline — Status Dashboard

**Last Updated:** May 12, 2026  
**Branch:** develop  
**Repo:** /Users/gangula/github/rag-ingestion-pipeline

---

## 🎯 Quick Status

| Metric | Value |
|--------|-------|
| **Phase Complete** | 2.1 + Eval Framework + Phase 3 (Docker) |
| **Test Count** | 371 (passing) |
| **Eval Baseline** | hit_rate@5: 0.567, faithfulness: 0.867, task_success: 0.690 |
| **Next Milestone** | Phase 3 (Cloud Deploy) + LangGraph |
| **Target Ship Date** | May 15, 2026 (Fri) |

---

## 📊 Phase Completion Matrix

| Phase | Description | Status | Date | Artifacts |
|-------|-------------|--------|------|-----------|
| 0 | Core pipeline (FastAPI, LocalQueue, OpenSearch) | ✅ COMPLETE | ~Apr 2026 | `app.py`, `pipeline.py`, `vector_store.py` |
| 1 | Content expansion (7 loaders, 5 chunkers, 3 embedding providers) | ✅ COMPLETE | ~Apr 2026 | `loaders/`, `chunkers/`, `embedding_providers/` |
| 2 | RAG query layer (3 LLM providers, streaming, attribution) | ✅ COMPLETE | May 5-7 | `rag.py`, `llm_providers/`, `/query`, `/query/stream` |
| 2.1 | Hardening (factories, exceptions, async, tests) | ✅ COMPLETE | May 8 | All providers, 335→340 tests |
| 3 (Docker) | Multi-stage Dockerfile + compose + Phoenix | ✅ COMPLETE | May 11 AM | `Dockerfile`, `docker-compose.yml` |
| **Eval Framework** | **Apollo 11 corpus + judges + metrics + tracing** | **✅ COMPLETE** | **May 11** | **`tests/evals/`, `docs/EVAL.md`, 371 tests** |
| 3 (Cloud) | App Runner / Fly.io + OpenSearch Serverless + SigV4 | ⬜ PENDING | Target: May 14 | Blocker: SigV4 auth impl |
| LangGraph | 2-3 agent graph using `/query` as tool | ⬜ PENDING | Target: May 13-15 | Not started |
| 4 | Async workers, SQS, DynamoDB, S3 | ⬜ DEFERRED | (future) | Design doc only: `docs/PHASE-4-DESIGN.md` |

---

## 🧪 Test Coverage

```
Total Tests:      371 passing
- Unit tests:     ~350
- Integration:    5 (marked with @pytest.mark.integration)
- Eval smoke:     3 Q&A (marked with @pytest.mark.eval_smoke)
- Eval Tier 1:    ~10 (deterministic retrieval metrics)
- Eval Tier 2:    ~3 (LLM-judge metrics)

Progression: 146 → 335 (Phase 2.1) → 371 (Eval Framework)
```

**Run:** `pytest tests/ -v` (371 passed, 5 deselected, ~8s)

---

## 📈 Eval Framework Baseline (n=30 gold Q&A pairs)

| Tier | Metric | Score | Status |
|------|--------|-------|--------|
| 1 | hit_rate@5 | 0.567 | ⚠️ Retrieval is weakest link |
| 1 | recall@5 | 0.533 | ⚠️ Only 53% of relevant chunks retrieved |
| 1 | MRR | 0.436 | ⚠️ Relevant chunks rank low |
| 1 | context_precision | 0.434 | ⚠️ Lots of irrelevant chunks in top-5 |
| 2 | faithfulness | 0.867 | ✅ Generation stays grounded |
| 2 | answer_relevance | 0.793 | ✅ Answers address the query |
| 2 | task_success | 0.690 | ⬜ Bottlenecked by retrieval |

**Diagnostic:** Retrieval quality limits overall task success. Generation is solid when context is good. Next iteration should focus on chunking strategy, embedding model, or query expansion.

**Details:** See `docs/EVAL_BASELINE.md`

---

## 🗂️ Apollo 11 Multimodal Corpus

| Modality | File(s) | Size | Ingestion Method |
|----------|---------|------|------------------|
| PDF | `as11_flight_plan.pdf` | ~3 MB | PDFLoader |
| Audio | `apollo11_highlights.mp3` | 87 MB | AudioLoader (chunked Whisper) |
| Images | `AS11-40-5903.jpg`, `AS11-44-6642.jpg` | ~10 MB total | ImageLoader (Tesseract OCR) |
| HTML | `apollo11_summary.html` + transcripts | ~2 MB | HTMLLoader (trafilatura) |

**Total:** ~99 MB, 4 modalities, 200 Q&A pairs (30 gold-tagged + 170 synthetic)

**Location:** `tests/evals/corpus/`

---

## 🏗️ Architecture Stack (as of May 12, 2026)

### Ingestion Pipeline
```
HTTP Client → FastAPI (app.py)
              ↓
              LocalQueue (in-memory)
              ↓
              Pipeline (pipeline.py)
              ├─ Load (7 loaders: PDF, DOCX, HTML, JSON, MD, audio, images)
              ├─ Chunk (5 strategies: Fixed, Recursive, Sentence, Semantic, Structured)
              ├─ Embed (3 providers: OpenAI, Bedrock, Local)
              └─ Store (OpenSearch HNSW k-NN index)
```

### RAG Query Layer
```
HTTP Client → FastAPI (app.py)
              ↓
              RAGOrchestrator (rag.py)
              ├─ Embed query (same provider as ingestion)
              ├─ VectorStore.search() (k-NN in OpenSearch)
              ├─ LLM generate (3 providers: Anthropic, OpenAI, Bedrock)
              └─ Return answer + sources

Streaming: /query/stream returns SSE (Server-Sent Events)
```

### Observability
- **Phoenix (docker-compose sidecar):** http://localhost:4040
  - Auto-instruments OpenAI/Anthropic/Bedrock via openinference
  - Traces: embed_query → search → llm.generate
- **LangSmith:** Ready for integration (commented in `rag.py`)

---

## 📦 Docker Stack

**Command:** `docker-compose up -d`

**Services:**
1. `api` — FastAPI server (port 8000)
2. `opensearch` — Vector store (ports 9200, 9600)
3. `phoenix` — Observability (port 4040)

**Health Check:** `curl -s http://localhost:8000/health | jq`

**Phoenix UI:** http://localhost:4040

---

## 🔧 Key Commands

```bash
# Install
pip install -e ".[dev,evals]"
python -m spacy download en_core_web_sm

# Tests
pytest tests/ -v                                     # All tests (371)
pytest tests/evals/ -v -m eval_smoke                # Smoke test (~30s)
pytest tests/evals/ -v -m eval_tier1                # Tier 1 (~2min)
pytest tests/evals/ -v -m eval_tier2                # Tier 2 (~5min, ~$1.50)

# Eval suite
python -m tests.evals.scripts.fetch_corpus          # Download Apollo 11 corpus
python -m tests.evals.scripts.ingest_corpus         # Ingest to evals-apollo11-{sha}
python -m tests.evals.scripts.calibrate_judges      # Validate judges ≥0.90 agreement

# Docker
docker-compose up -d                                 # Start stack
curl -s http://localhost:8000/health | jq          # Health check
curl -s http://localhost:9200/_cat/indices?v        # Check indexes

# Lint
ruff check .
```

---

## 🚧 Blockers & Risks

| Item | Status | Blocker | Mitigation |
|------|--------|---------|------------|
| Phase 3 (Cloud) | ⬜ | Need to choose App Runner vs Fly.io | Evaluate both by EOD May 12 |
| SigV4 Auth | ⬜ | Required for managed OpenSearch | Code in `vector_store.py`, test locally first |
| LangGraph Day 1 | ⬜ | Blocked on cloud deploy decision | Can start Wed May 13 regardless |
| Loom Demo #1 | ⬜ | Needs cloud deploy OR fallback to local | Fallback: pitch as "production Docker stack" |

---

## 📅 Timeline (May 13-15, 2026)

| Date | Plan | Status |
|------|------|--------|
| **Wed May 13** | LangGraph Day 1: 2-agent graph (Researcher + Synthesizer) | ⬜ |
| **Thu May 14** | Cloud deploy + Loom Demo #1 OR LangGraph Day 2 (Critic) | ⬜ |
| **Fri May 15** | Ship LangGraph + Loom Demo #2 + LinkedIn #3 + Pin repo | ⬜ |

**Weekend (May 16-17) or Week of May 18:** Applications (Anthropic, OpenAI, mission AI startups)

---

## 🔗 Key Documents

| Document | Purpose | Status |
|----------|---------|--------|
| `CLAUDE.md` | Instructions for Claude Code, project status | ✅ Current (May 12) |
| `docs/SPRINT.md` | Day-by-day sprint schedule | ✅ Current (May 11) |
| `docs/architecture.md` | System design, component details | ✅ Updated May 12 |
| `docs/EVAL.md` | Eval methodology (why, metrics, judges) | ✅ Current (May 11) |
| `docs/EVAL_BASELINE.md` | Baseline numbers + interpretation | ✅ Current (May 11) |
| `docs/PHASE-4-DESIGN.md` | Async workers, queues (deferred) | ✅ Design doc only |
| `docs/GDRIVE_SYNC_UPDATE.md` | Google Drive sync analysis | ✅ Created May 12 |
| `docs/GDRIVE_UPDATE_CONTENT.txt` | Copy-paste content for GDrive | ✅ Created May 12 |

---

## 🎯 Portfolio Artifacts (for Interview Narrative)

1. **RAG Pipeline (this repo):**
   - End-to-end multimodal ingestion → query system
   - 7 loaders, 5 chunkers, 3 embedding providers, 3 LLM providers
   - Production Docker stack with Phoenix observability
   - 371 tests

2. **Eval Framework:**
   - Apollo 11 multimodal corpus (~99 MB, 4 modalities)
   - 200 Q&A pairs (30 gold + 170 synthetic)
   - Calibrated LLM judges (1.000 / 0.920 agreement)
   - Tier 1/2 metrics with baseline numbers
   - **LinkedIn thesis:** "Evals are an error-analysis discipline, not a framework choice."

3. **Loom Demos (planned):**
   - Demo #1: RAG pipeline (ingestion + query) — ~5 min
   - Demo #2: LangGraph multi-agent system — ~5 min

4. **LangGraph Layer (pending):**
   - 2-3 agent graph using `/query` as tool
   - LangSmith tracing
   - Streamlit demo UI

---

**Last verified:** May 12, 2026, 10:00 AM  
**Next update:** After Phase 3 (Cloud) ships or LangGraph Day 1 completes
