# RAG Ingestion Pipeline Build
*Last updated: April 14, 2026*
*Repo: /Users/gangula/github/rag-ingestion-pipeline*

---

## PHASE STATUS OVERVIEW

| Phase | Name | Status |
|-------|------|--------|
| 0 | Core pipeline (chunking, embedding, OpenSearch, FastAPI) | ✅ COMPLETE |
| 1 | Content type expansion (multi-format loaders) | ⬜ Next |
| 2 | LLM integration (RAG query layer) | ⬜ |
| 3 | Docker & AWS infrastructure | ⬜ |
| 4 | Production hardening (SQS, DynamoDB, S3, workers) | ⬜ |
| README | Portfolio packaging + public repo | ⬜ |

**Multi-Agent LangGraph** (separate repo: multi-agent-langgraph)

| Session | Name | Status |
|---------|------|--------|
| 1 | LangGraph setup + 2-agent graph | ⬜ |
| 2 | 3-agent graph + MCP tool integration | ⬜ |
| 3 | MCP-UI: interactive tool results | ⬜ |
| 4 | Cost controls + observability (LangSmith) | ⬜ |
| 5 | README + portfolio packaging | ⬜ |

---

## DDIA READING SCHEDULE

Read each chapter ONCE before starting the corresponding phase. Use DDIA as a decision interrupt during coding — not a warm-up ritual.

| Date | Before Starting | Chapter | Why |
|------|----------------|---------|-----|
| Apr 15 | Phase 1 Day 1 | Ch. 4 — Encoding & Evolution | Loading 8 data formats (DOCX, HTML, JSON, audio, images). Ch. 4 covers data representation, serialization, schema evolution across formats. |
| Apr 18 | Phase 2 Day 1 | Ch. 3 — Storage & Retrieval | Building VectorStore.search() and k-NN indexing. Ch. 3 explains B-trees, LSM trees, indexes — why HNSW works the way it does. |
| Apr 23 | Phase 3 Day 1 | Ch. 1 — Reliability, Scalability, Maintainability | Making production deployment decisions with Terraform. Ch. 1 gives vocabulary for tradeoffs: load, fault tolerance, latency. |
| Apr 29 | Phase 4 Day 1 | Ch. 11 — Stream Processing | SQS + workers + DLQ is stream processing. Ch. 11 covers exactly this pattern: message queues, consumers, fault tolerance. |
| May 5 | LangGraph Session 1 | Ch. 8 — Distributed System Troubles | Multi-agent failure modes mirror distributed systems: partial failures, state inconsistency, retries. |

---

## PHASE 0 — COMPLETE ✅

**What's built:**
- 5 chunking strategies: Fixed, Recursive, Sentence, Semantic, Structured
- 3 embedding providers: OpenAI (text-embedding-3-small/large), AWS Bedrock (Titan, Cohere), Local (sentence-transformers)
- FastAPI endpoints: POST /ingest, GET /status, GET /health
- OpenSearch vector storage with HNSW k-NN indexing
- Cost estimation & logging
- SHA-256 idempotency (re-uploading same doc doesn't duplicate vectors)
- 146 passing tests, GitHub Actions CI/CD
- Reference: demo/phase0-current-state.md

**Demo (5 min):** Upload PDF → chunk → embed → store in OpenSearch. Highlight: cost transparency, multi-provider support, idempotency.

---

## PHASE 1 — Content Type Expansion ⬜ NEXT
*Reference: demo/phase1-content-expansion.md*

📖 **Read DDIA Ch. 4 — Encoding & Evolution ONCE before Day 1**
Why: Loading 8 data formats (DOCX, HTML, JSON, audio, images). Ch. 4 covers how data is represented, serialized, and evolved across formats — directly relevant to building the loader architecture.

**What's new:** Multi-format document loading beyond PDF/text. Pluggable loader architecture.

### Day 1 (Apr 15)
- Build BaseLoader ABC (mirrors BaseChunker pattern)
- Loader registry + factory: `get_loader(filename)` → correct loader
- Refactor `pdf_loader.py` and `text_loader.py` from inline `load_document()` in pipeline.py
- Build DocxLoader (python-docx) + HtmlLoader (BeautifulSoup + trafilatura)
- Tests: `tests/test_loader_registry.py`, `tests/test_pdf_loader.py`, `tests/test_docx_loader.py`, `tests/test_html_loader.py`
- **SHIP:** BaseLoader ABC + registry + 3 loaders with tests. Pipeline.py partially refactored.

### Day 2 (Apr 16)
- Build JsonLoader + MarkdownLoader + WebLoader (trafilatura for clean article extraction)
- Refactor pipeline.py completely: replace inline `load_document()` with `get_loader(filename).load()`
- Update config.py with WHISPER_*, TESSERACT_CMD settings
- Tests: `tests/test_json_loader.py`, `tests/test_markdown_loader.py`, `tests/test_web_loader.py`
- **SHIP:** 6 loaders done, pipeline.py refactored, all existing tests still passing.

### Day 3 (Apr 17)
- Build ImageLoader (pytesseract OCR + image preprocessing)
- Build AudioLoader (Whisper API + local whisper fallback, configurable via WHISPER_PROVIDER)
- Edge cases: scanned PDF fallback to OCR, long audio cost estimate warning, paywalled web graceful failure
- Tests: `tests/test_image_loader.py`, `tests/test_audio_loader.py`
- Update pyproject.toml: python-docx, pytesseract, Pillow, trafilatura, openai-whisper
- **SHIP:** All 8 loaders complete with tests. `pytest tests/test_*_loader.py -v` all green.
- Commit: `feat: pluggable loader architecture with 8 format support`

**Demo (7 min):** Same /ingest endpoint accepts DOCX, image (OCR), audio (Whisper), web URL. Highlight: same pipeline, any format.

---

## PHASE 2 — LLM Integration (RAG Query Layer) ⬜
*Reference: demo/phase2-llm-integration.md*

📖 **Read DDIA Ch. 3 — Storage & Retrieval ONCE before Day 1**
Why: Building VectorStore.search() and k-NN indexing in OpenSearch. Ch. 3 explains B-trees, LSM trees, and indexes — context for understanding why HNSW works the way it does.

**What's new:** Transforms ingestion-only system into complete RAG application. /query endpoint, 7 LLM providers, streaming.

### Day 4 (Apr 18)
- Add `VectorStore.search()` method: embed query → OpenSearch k-NN search → return ranked SearchResult objects with scores
- Build `rag.py`: query pipeline (embed → retrieve → prompt → generate)
- Build POST /query endpoint (non-streaming): accepts query + k + temperature + max_tokens
- Wire OpenAI LLM provider (`gpt-4o`, `gpt-4o-mini`)
- Tests: `tests/test_vector_search.py`, `tests/test_rag_pipeline.py`
- **SHIP:** /query endpoint working with OpenAI. Source attribution in response.
- Commit: `feat: add RAG query pipeline with vector search and LLM generation`

### Day 5 (Apr 20)
- Add Server-Sent Events (SSE) streaming: /query/stream endpoint
- Build Anthropic LLM provider (claude-3-5-sonnet, claude-3-5-haiku)
- Build AWS Bedrock LLM provider (claude-3-5-sonnet, Llama 3)
- Add prompt templates (system prompt, context injection, citation format)
- **SHIP:** Streaming responses working. 3 LLM providers. Demo: same query, OpenAI vs Claude vs Bedrock side by side.

### Day 6 (Apr 21)
- Build Ollama local provider (Llama 3.3, Mistral, Phi-4) — free, no API key
- Build llama.cpp and vLLM providers (stubs with interface, full impl optional)
- Source attribution: return chunk_ids + scores + text snippets with every answer
- Integration tests: full pipeline ingest → query → validate answer contains source info
- **SHIP:** Complete RAG system. 7 LLM providers (3 cloud + 4 local).
- Commit: `feat: complete RAG system with multi-LLM support and streaming`

**Demo (7 min):** Ingest handbook → query "remote work policy?" → streamed answer with source citations. Show OpenAI vs Ollama (local, free) comparison.

---

## PHASE 3 — Docker & AWS Infrastructure ⬜
*Reference: demo/phase3-docker-aws.md*

📖 **Read DDIA Ch. 1 — Reliability, Scalability, Maintainability ONCE before Day 1**
Why: Making production deployment decisions with Terraform. Ch. 1 gives the vocabulary and framing for those tradeoffs: load, fault tolerance, latency.

**What's new:** Containerize + deploy to AWS with IaC. docker-compose for local, Terraform for cloud.

### Day 7 (Apr 23)
- Write multi-stage Dockerfile (~200MB target, python:3.12-slim base)
- Write docker-compose.yml: api (8000) + opensearch (9200) + localstack (4566) + ollama (11434)
- Test locally: `docker-compose up -d` → ingest doc → query → verify end-to-end
- **SHIP:** `docker-compose up` brings up full local stack. All Phase 2 features work in containers.
- Commit: `feat: multi-stage Dockerfile and docker-compose dev stack`

### Day 8 (Apr 24)
- Terraform modules: VPC (public/private subnets, NAT), ECS Fargate cluster + task definition
- Terraform: OpenSearch Service domain (t3.small for dev, m6g.large for prod)
- Variables file: environment (dev/prod), region, instance types, domain name
- **SHIP:** `terraform plan` runs clean. VPC + ECS + OpenSearch modules written and validated.

### Day 9 (Apr 27)
- Terraform: SQS queue + DLQ, S3 bucket (document storage), Lambda (optional triggers)
- Terraform: ALB + target group, API Gateway (if needed), IAM roles + policies
- Terraform outputs: API endpoint URL, OpenSearch domain endpoint
- **SHIP:** Full Terraform stack. `terraform apply` deploys to AWS dev environment.
- Commit: `feat: Terraform IaC for VPC, ECS, OpenSearch, SQS, S3`

### Day 10 (Apr 28)
- GitHub Actions CI/CD: test → build → push ECR → deploy to ECS on merge to main
- CloudWatch: dashboards for API latency, ingestion throughput, error rates
- `terraform apply` smoke test: ingest a doc, query it, verify from production URL
- **SHIP:** GitHub Actions green on push. Production endpoint live.
- Commit: `feat: CI/CD pipeline and CloudWatch monitoring`

**Demo (10 min):** `docker-compose up` locally → `terraform apply` → deploy to AWS → query from production URL.

---

## PHASE 4 — Production Hardening ⬜
*Reference: demo/phase4-production.md*

📖 **Read DDIA Ch. 11 — Stream Processing ONCE before Day 1**
Why: SQS + workers + DLQ is a stream processing architecture. Ch. 11 covers exactly this pattern — message queues, consumers, fault tolerance, and what happens when workers fail.

**What's new:** Replace dev stubs with production-grade queue, storage, and workers. Security and observability.

### Day 11 (Apr 29)
- Build `SQSQueue` class: replaces `LocalQueue`, same interface, backed by AWS SQS
- Build `DynamoJobStore`: replaces in-memory dict, persistent job tracking with TTL
- Wire both into app.py via config: `QUEUE_TYPE=sqs` vs `QUEUE_TYPE=local`
- **SHIP:** POST /ingest enqueues to SQS, GET /status reads from DynamoDB.
- Commit: `feat: SQS queue and DynamoDB job store`

### Day 12 (Apr 30)
- Build `S3DocumentStore`: upload file to S3 on ingest, worker downloads from S3
- Write `worker.py`: poll SQS → download from S3 → run ingest pipeline → update DynamoDB → delete SQS message
- Fargate task definition for worker (separate from API task)
- **SHIP:** Distributed architecture working: API → S3 + SQS → worker → DynamoDB status.
- Commit: `feat: S3 document store and Fargate worker process`

### Day 13 (May 1)
- API key authentication: `X-API-Key` header, keys stored in DynamoDB or Secrets Manager
- Rate limiting: `slowapi` (10 req/min per key for /ingest, 100 req/min for /query)
- OpenTelemetry: trace spans for ingest pipeline, query pipeline, LLM calls
- LangSmith integration: log all LLM calls with input/output/latency/cost
- **SHIP:** Auth + rate limiting working. OTel traces visible.
- Commit: `feat: API key auth, rate limiting, OpenTelemetry + LangSmith observability`

### Day 14 (May 4)
- Fault tolerance: DLQ for failed SQS messages, retry with exponential backoff (max 3 retries)
- Chaos test: kill worker mid-processing → verify job recovers from SQS, not lost
- Dead letter queue monitoring: CloudWatch alarm if DLQ depth > 0
- **SHIP:** Chaos test passes. DLQ alarm configured.
- Commit: `feat: fault tolerance, DLQ, retries, chaos test`

**Demo (10 min):** Upload → S3 → SQS → worker. Chaos test: kill worker, show recovery.

---

## MULTI-AGENT LANGGRAPH (separate repo)
*To be created: multi-agent-langgraph*
*Stack: LangGraph, FastMCP, mcp-ui-server, LangSmith*

### Session 1 (May 5) — LangGraph Setup + 2-Agent Graph
📖 **Read DDIA Ch. 8 — Distributed System Troubles ONCE before this session**
Why: Multi-agent failure modes mirror distributed systems — partial failures, state inconsistency, retries. Gives the mental model before wiring MCP tools across agents.

- LangGraph scaffold + typed state schema
- Research Agent + Critique Agent with typed state transitions
- CCA Domain 1: subagent memory isolation embedded here
- **SHIP:** Runnable 2-agent graph committed
- **Feeds LinkedIn post:** "Why subagents don't share memory — and what I built to prove it"

### Session 2 (May 6) — 3-Agent Graph + MCP Tool Integration
- Add Code Agent: Research → Code → Critique → END/RETRY state graph
- Wire MCP tools into agent tool handlers. Max iteration guard.
- Must be able to draw the state graph on a whiteboard from memory before shipping
- **SHIP:** 3-agent graph committed and runnable

### Session 3 (May 7) — MCP-UI: Interactive Tool Results
- `pip install mcp-ui-server`
- Modify one tool handler to return UIResource via `create_ui_resource()`
- Add postMessage action: "Refine query" button fires next tool call
- Test end-to-end in Claude: render → click → verify tool fires
- Architecture question before building: "Who owns the state of that interaction — the agent, the MCP server, or the host?"
- **SHIP:** UIResource rendering in Claude, screenshot in /docs/mcp-ui-demo.md

### Session 4 (May 8) — Cost Controls + Observability
- Timeout: max 2 min/agent. Cost: max 10 tool calls/request
- Log agent transitions, tool calls, tokens used
- LangSmith tracing integration
- **SHIP:** Production-hardened graph with observable traces

### Session 5 (May 11) — README + Portfolio Packaging
- Architecture diagram: Research → Code → Critique → END/RETRY state graph with MCP-UI layer
- Design decisions: LangGraph vs chain, 3 agents vs 1 agent + 3 tools, cost controls in production
- Both repos linked in portfolio README
- **SHIP:** Multi-agent repo public. Portfolio complete.

---

## DAY-BY-DAY CALENDAR

| Date | Phase | Session Goal | DDIA | SHIP |
|------|-------|-------------|------|------|
| Apr 15 Tue | Phase 1 Day 1 | BaseLoader ABC + registry + PDF/DOCX/HTML loaders | 📖 Ch. 4 first | 3 loaders + tests |
| Apr 16 Wed | Phase 1 Day 2 | JSON/Markdown/Web loaders + pipeline.py refactor | — | 6 loaders + refactored pipeline |
| Apr 17 Thu | Phase 1 Day 3 | OCR + Whisper loaders + all tests | — | 8 loaders complete ✅ |
| Apr 18 Fri | Phase 2 Day 1 | VectorStore.search() + rag.py + /query (OpenAI) | 📖 Ch. 3 first | /query endpoint live |
| Apr 20 Mon | Phase 2 Day 2 | SSE streaming + Anthropic + Bedrock providers | — | /query/stream live |
| Apr 21 Tue | Phase 2 Day 3 | Ollama + source attribution + integration tests | — | Full RAG system ✅ |
| Apr 22 Wed | — | Field trip — no build | — | — |
| Apr 23 Thu | Phase 3 Day 1 | Dockerfile + docker-compose.yml | 📖 Ch. 1 first | Full local stack in Docker |
| Apr 24 Fri | Phase 3 Day 2 | Terraform: VPC + ECS + OpenSearch | — | Terraform modules written |
| Apr 27 Mon | Phase 3 Day 3 | Terraform: SQS + S3 + ALB + terraform apply | — | Deployed to AWS ✅ |
| Apr 28 Tue | Phase 3 Day 4 | GitHub Actions CI/CD + CloudWatch | — | Auto-deploy on push ✅ |
| Apr 29 Wed | Phase 4 Day 1 | SQSQueue + DynamoJobStore | 📖 Ch. 11 first | Distributed queue live |
| Apr 30 Thu | Phase 4 Day 2 | S3DocumentStore + worker.py | — | Distributed workers |
| May 1 Fri | Phase 4 Day 3 | API key auth + rate limiting + OpenTelemetry | — | Secured + observable |
| May 4 Mon | Phase 4 Day 4 | Fault tolerance + DLQ + chaos test | — | Production-hardened ✅ |
| May 5 Tue | LangGraph 1 | 2-agent graph | 📖 Ch. 8 first | Runnable graph committed |
| May 6 Wed | LangGraph 2 | 3-agent graph + MCP tools | — | 3-agent graph committed |
| May 7 Thu | LangGraph 3 | MCP-UI + UIResource | — | Rendering in Claude |
| May 8 Fri | LangGraph 4 | Cost controls + LangSmith | — | Observable traces |
| May 11 Mon | LangGraph 5 + README | READMEs + both repos public | — | Portfolio complete ✅ |

---

## SESSION LOG

*(Update after each build session — what was completed, what's next, any blockers)*

**Apr 15:**
- [ ] Update phase status above after session
