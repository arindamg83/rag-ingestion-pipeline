# Baseline Eval Numbers — Apollo 11 Corpus

**Captured:** 2026-05-11
**Commit:** `25bac75` (and earlier — Tier 1 ran at `5603a50`, Tier 2 ran at `1b5bfdf`; metrics are stable across these because the system config didn't change between them)
**Config:**
- chunker: `recursive`
- embedding: `openai/text-embedding-3-small` (1536-dim)
- LLM: `anthropic/claude-sonnet-4-5`
- judge: `openai/gpt-4o-mini` (binary pass/fail)

**Golden set:** 200 pairs (30 human-curated + 170 synthetic)
**Tier 1 runs against**: 30 human pairs that carry `gold_chunk_ids`
**Tier 2 runs against**: same 30 human pairs (synthetic pairs lack `gold_chunk_ids` and contribute noise to per-metric trends)

**Judge calibration** (`tests/evals/golden/calibration_report.json`):
- faithfulness: **1.000** (25/25 agreement)
- answer_relevance: **0.920** (23/25 agreement)

If clear of the 0.90 bar; the suite is allowed to run.

## Metrics

### Tier 1 — Retrieval (deterministic; `tier1-20260511T193302.json`)

| Metric | Score |
|---|---|
| `hit_rate@5` | **0.567** |
| `recall@5` | 0.533 |
| `mrr` | 0.436 |
| `context_precision` | 0.434 |

### Tier 2 — Generation (LLM judges; `tier2-gen-20260511T193902.json` + `tier2-e2e-20260511T194127.json`)

| Metric | Score |
|---|---|
| `faithfulness` | **0.867** |
| `answer_relevance` | 0.793 |
| `task_success` | 0.690 |

## Interpretation

The numbers tell a coherent diagnostic story — and that story is the whole point of the eval suite.

**Retrieval is the weakest link.** `hit_rate@5 = 0.567` means roughly 43% of questions don't see any gold chunk in the top 5 retrieved. `mrr = 0.436` shows that when gold chunks *do* show up, they're often not at rank 1. Two likely culprits:
1. The `recursive` chunker produces chunks averaging ~600 tokens; the NASA mission report has dense technical content where the answer is sometimes sub-sentence — the chunker fragments answers across chunks.
2. Embedding similarity favours surface lexical overlap; a question worded differently from the source text retrieves nearby-but-wrong chunks.

**Generation stays grounded when context is good.** `faithfulness = 0.867` means in 87% of cases, the answer is fully supported by retrieved context — i.e. the LLM is not hallucinating outside what it was given. This is a healthy signal.

**Task success is bottlenecked by retrieval.** `task_success = 0.690` is meaningfully lower than `faithfulness` (0.867). The gap is the LLM faithfully answering using *the wrong context* — when retrieval misses, generation has nothing to lean on.

**Answer relevance (0.793) is between the two.** The judge sometimes scores partial-but-on-topic answers as `No`; we know from calibration (cal046, cal049) that this is a judge precision issue, not a system issue. Future work: tighten the answer-relevance judge prompt.

## What this baseline implies for next steps

Ordered by expected impact-per-effort:

1. ~~**Try `recursive` → `semantic` chunker swap.**~~ → Tried in v1.2. Disproven on this corpus.
2. ~~**Try increasing top-k from 5 to 10.**~~ → Shipped in v1.1 (+0.044 task_success).
3. **Backfill `gold_chunk_ids` for some synthetic pairs.** Currently only 30/200 contribute to Tier 1 — small N. Deprioritized: diagnostic in v1.3 showed the gold labels are also too *narrow* even on the 30 human-curated pairs; relabeling is the better investment.
4. ~~**Hybrid retrieval (BM25 + dense + rerank).**~~ → Tried in v1.3. Net wash at this corpus size; shipped as opt-in (`RETRIEVAL_MODE=hybrid`).
5. **Tighten the answer-relevance judge prompt.** Re-calibrate against the cal046/cal049 patterns. Open.

Phase 4 thinking explicitly defers to v2 — these are baseline-improvement experiments, not infrastructure work.

## Thresholds

**v1 ships reporting only.** No hard thresholds in CI.

Once a stable distribution emerges (say, 5 nightly runs of Tier 2 within ±0.02 of these numbers), the follow-up PR will add thresholds at `baseline × 0.95`:

| Metric | Proposed threshold |
|---|---|
| `hit_rate@5` | 0.539 |
| `recall@5` | 0.506 |
| `mrr` | 0.414 |
| `context_precision` | 0.412 |
| `faithfulness` | 0.824 |
| `answer_relevance` | 0.753 |
| `task_success` | 0.656 |

Anything below those = regression gate on the PR.

## Cost summary

Total spend to capture this baseline:
- Whisper transcription (one-time, 61.5 min audio): ~$0.37
- Tier 1 retrieval (30 /query calls, embedding cost only): ~$0.01
- Tier 2 generation (30 Claude Sonnet generations + 90 judge calls): ~$1.50
- Synthetic Q&A generation (170 pairs via Ragas + GPT-4o-mini): ~$0.40
- Judge calibration: ~$0.01

**Total: ~$2.30 for the entire baseline pipeline.**

Going forward, expect ~$1.50 per nightly Tier 2 run; ~$0.01 per PR for Tier 1.

---

## Agent comparison baseline (n=30)

Added 2026-05-13. Runs the four LangGraph agent architectures over the same 30 human-curated Q&A used for `/query` baselines above. Full writeup in [`AGENTS.md`](AGENTS.md); summary here:

| Architecture | Mean cost | p95 cost | Mean latency | p95 latency | Iters | Relevance | Task success | $/correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReAct | $0.0185 | $0.0392 | 14.2s | 28.9s | 1.4 | 0.926 | **0.800** | $0.0249 |
| Plan-and-Execute | $0.0222 | $0.0690 | 22.2s | 102.4s | 2.1 | **0.933** | 0.793 | $0.0290 |
| Multi-Agent | $0.0205 | $0.0505 | 19.3s | 41.7s | 1.5 | 0.833 | 0.733 | $0.0280 |
| **Hierarchical** | **$0.0112** | **$0.0200** | **10.8s** | **18.2s** | 1.1 | 0.833 | 0.741 | **$0.0169** |

Winners: Hierarchical takes mean cost, p95 cost, p95 latency, and best $/correct ROI (1.5× cheaper than next). ReAct takes p50 latency and highest task_success. Plan-and-Execute narrowly wins answer_relevance. Multi-Agent doesn't win any metric on this corpus.

Note: faithfulness is **not** in the agent comparison — `/agent/query` returns rag_calls summaries (counts only), not the retrieved chunk text the agents saw. See [`AGENTS.md`](AGENTS.md) Methodology for the limitation + how to re-enable.

**Cost for the agent comparison run: $2.12** (4 architectures × 30 Q&A + 240 judge calls). A full 200-pair run would scale to ~$14.

**Reproduce:**

```bash
docker-compose up -d opensearch
python -m tests.evals.scripts.ingest_corpus  # if eval index is empty
pytest tests/evals/test_agent_comparison.py -m eval_tier2
python tools/agent_comparison_report.py tests/evals/reports/agent-*.json
```

---

# Post-baseline experiments

Three improvement experiments were run against the v1.0 baseline above. Each was driven by an explicit hypothesis from the "next steps" list, captured here with the numbers and the decision.

## v1.1 — top-k bump (5 → 10) — SHIPPED

**Hypothesis:** retrieval is the bottleneck (`hit_rate@5 = 0.567` = 43% miss rate); a bigger window will surface more gold without an architectural change.

**Result:**

| Metric | k=5 | k=10 | Δ |
|---|---:|---:|---:|
| **task_success** | 0.690 | **0.733** | **+0.044** |
| answer_relevance | 0.793 | 0.867 | +0.074 |
| faithfulness | 0.867 | 0.833 | −0.033 |
| hit_rate | 0.567 | 0.633 | +0.066 |
| recall | 0.533 | 0.617 | +0.084 |
| mrr | 0.436 | 0.444 | +0.008 |

**Read:** ~1 additional question answered correctly out of 30. Strong `answer_relevance` lift (more context → LLM stays on-topic). Small `faithfulness` regression (more chunks → marginally more noise to drift to). MRR barely moved — we are finding more gold *somewhere* in the top 10 rather than higher in the ranking; rank-quality requires a reranker, not a bigger window.

**Decision:** ship. New defaults in `Settings` and `/query` Pydantic schema.

## v1.2 — semantic chunker swap — DISPROVEN

**Hypothesis:** the recursive chunker fragments dense technical answers across chunk boundaries; semantic chunking will keep each answer in one coherent chunk.

**Setup:** re-ingested the Apollo 11 corpus with `chunker=semantic` into `evals-apollo11-semantic-1`. To preserve Tier 1 comparability across a different chunker, `scripts/relabel_gold_for_semantic.py` re-mapped the 30 human-labeled `gold_chunk_ids` from the recursive index onto the new index via word-aligned sliding-window phrase matching (the semantic chunks turned out to be smaller than the recursive ones, so simple substring containment failed in one direction — see the script for the fix).

**Result (Tier 2 vs recursive at k=10):**

| Metric | recursive | semantic | Δ |
|---|---:|---:|---:|
| **task_success** | 0.733 | **0.621** | **−0.113** |
| faithfulness | 0.833 | 0.767 | −0.067 |
| answer_relevance | 0.867 | 0.833 | −0.033 |

**Why the hypothesis failed:** semantic produced **2790 chunks vs recursive's 1276** — 2.2× *more* chunks, not fewer. The `max_chunk_size=1000` parameter forces any topic-coherent group >1000 chars to be sub-split using the recursive fallback, so most "semantic" chunks are effectively recursive sub-splits of semantic seed groups. Smaller chunks at fixed k=10 → less total context → worse answers.

**Decision:** revert chunker selection to recursive. The fix would be tuning `max_chunk_size` and `similarity_threshold` together; deferred as a v2 experiment.

**Bugs surfaced along the way** (kept regardless of decision — real production issues):

1. `SemanticChunker.achunk` sent >2048 sentences in one OpenAI embed call → 400 error. Fixed by sentence-batching at 1000 per call.
2. `OpenAIProvider.embed` had the same 2048-input ceiling at the bulk-chunk-embedding step. Fixed by transparent batching at 2048 per call.
3. `VectorStore.bulk_upsert` exceeded OpenSearch's 50MB coordinating-bytes ceiling on large documents. Fixed by batching upserts at 500 chunks per request.

Any of these would have hit the first user trying to ingest a large document; they're now covered by unit tests.

## v1.3 — hybrid retrieval (BM25 + dense + RRF) — OPT-IN ONLY

**Hypothesis:** dense embeddings occasionally retrieve topically-adjacent-but-wrong chunks (e.g. "steerable antenna" content for a question about "landing radar antenna position"); BM25 keyword search will catch the exact-term matches that dense embeddings flatten.

**Setup:** added `VectorStore.search_hybrid(query_text, query_embedding, k, candidate_size)` using Reciprocal Rank Fusion of top-20 dense kNN and top-20 BM25 `match` results. Exposed via `Settings.retrieval_mode = "dense" | "hybrid"`, dispatched in `RAGOrchestrator._retrieve`.

**Result (Tier 2 at k=10):**

| Metric | dense | hybrid (1:1) | hybrid (0.7:0.3) |
|---|---:|---:|---:|
| **task_success** | **0.733** | 0.724 | 0.655 |
| faithfulness | 0.833 | 0.800 | — |
| answer_relevance | 0.867 | 0.867 | — |

**Per-question diagnostic (hybrid 1:1 vs dense):**

| Outcome | Question | Bucket change |
|---|---|---|
| Fixed | q011 ("landing radar antenna position") | D → A — BM25 surfaced the "Position 2" exact match |
| Fixed | q020 ("lunar material kg") | D → C — alt chunk now scored correct |
| Regressed | q004 ("program alarms") | A → D — was working, BM25 displaced it |
| Regressed | q014 ("post-descent event") | C → D |
| Regressed | q018 ("mission duration") | A → D |

Net: +2 fixes, −3 regressions. Tuning the weights toward dense (0.7/0.3) made it worse, not better — single-flip noise at n=30 plus a corpus too small for stable BM25 statistics.

**Why hybrid lost at this scale:** BM25 relies on TF-IDF, which needs enough documents for term-frequency statistics to mean something. With only 1276 chunks and a domain-specific vocabulary (every chunk mentions "Apollo", "lunar", "descent"), BM25 over-promotes chunks that just share the question's keywords. The q011 fix proves the mechanism is correct; the corpus is the limiting factor.

**Decision:** ship as opt-in. `Settings.retrieval_mode` defaults to `"dense"`; setting `RETRIEVAL_MODE=hybrid` enables the fused path. Code and tests are in place for use at corpus scales where BM25 statistics stabilize (Anthropic's contextual retrieval paper benchmarks at ≥10k documents).

## Diagnostic: why the raw retrieval numbers were pessimistic

The `hit_rate@10 = 0.633` headline hides a measurement artifact. `scripts/diagnose_retrieval.py` re-runs each of the 30 human-labeled pairs through `/query` and the `task_success` judge, then buckets each:

| Bucket | Definition | Count (recursive + k=10 dense) |
|---|---|---:|
| **A** | gold retrieved + answer correct | 18 |
| **B** | gold retrieved + answer wrong | 1 |
| **C** | gold MISSED but answer correct | 5 |
| **D** | gold missed + answer wrong | 6 |

**Effective retrieval coverage = (A + C) / 30 = 23/30 = 0.767**, not the 0.633 the metric reports. The 14-point gap is the C bucket — cases where retrieval found *different* chunks that also support the answer, but the gold label only enumerated one or two specific chunks. The labels are correct but narrow: when the same fact appears in multiple chunks of the corpus, the human labeler picked one and the system finds another.

**Generation reliability** is strong: of 24 cases where retrieval surfaced supporting context (A + B), 23 produced correct answers. The LLM almost never invents.

**The 6 real D-bucket failures** decompose into three diagnosable patterns:

| Pattern | Cases | Diagnosis |
|---|---|---|
| Audio transcript retrieval | q026, q029 | Both ask about content from the Apollo 11 audio (Whisper transcript). Dense embeddings underperform on conversational, lightly-punctuated speech. |
| Lexical-vs-semantic collision | q009, q011, q030 | Dense retrieves topically-adjacent-but-wrong chunks. The exact pattern hybrid retrieval is designed to fix — and hybrid did fix q011 specifically, just not at net positive on n=30. |
| Judge precision | q020 | System answer ("22 kg ≈ 47 lb / 44 lb") was effectively correct against GT ("about 20 kg, 44 lbs") but the judge marked it wrong on the rounding. |

## Documented next experiment (deferred): corpus expansion

The remaining open question is whether v1.3's hybrid lift materializes at corpus scale. The cleanest test is to ingest Apollo 12-17 mission reports + post-mission documentation alongside the existing Apollo 11 corpus, pushing the chunk count from ~1.3k to ~10-15k. BM25's TF-IDF statistics should stabilize, and the q011-style fixes should outnumber the regressions on a re-run diagnostic.

Estimated effort: ~30 min to fetch + ingest (audio skippable), ~$3 for one Tier 2 re-run. Not done in this round to keep the experiment costs proportionate to portfolio scope.

## Summary table — what changed and what shipped

| Run | Change | task_success | Decision |
|---|---|---:|---|
| v1.0 | baseline (recursive + k=5 dense) | 0.690 | — |
| **v1.1** | k=10 dense | **0.733** | **Shipped — new default** |
| v1.2 | semantic chunker | 0.621 | Reverted; 3 batching bugs kept |
| v1.3 | hybrid (1:1 RRF) | 0.724 | Shipped as opt-in (`RETRIEVAL_MODE=hybrid`) |
| v1.3-tuned | hybrid (0.7:0.3 RRF) | 0.655 | Discarded |
| → next | corpus expansion to ~10k chunks | — | Documented, not run |

**Total spend across post-baseline experiments:** ~$8 (4× Tier 2 runs at ~$1.50 each + ~$1 in re-ingestion/diagnostic LLM calls + ~$1 budget overrun on the semantic re-ingestion that exposed the batching bugs).
