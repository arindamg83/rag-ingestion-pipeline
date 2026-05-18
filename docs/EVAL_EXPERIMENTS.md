# Eval experiments log — Apollo 11 corpus

Running record of every eval measurement on this repo: the v1.0 capture that anchored the project, the v1.1+ iterations on top, and the deferred next experiment. Methodology lives in [`EVAL.md`](EVAL.md); the four-architecture agent comparison study lives in [`AGENTS.md`](AGENTS.md).

Each experiment after v1.0 is driven by an explicit hypothesis, captured here with the numbers and the decision (shipped / reverted / opt-in).

---

## v1.0 — initial capture

**Captured:** 2026-05-11
**Commit:** `25bac75` (Tier 1 at `5603a50`, Tier 2 at `1b5bfdf`)
**Config:** `recursive` chunker, `openai/text-embedding-3-small` (1536-dim), `anthropic/claude-sonnet-4-5`, judge `openai/gpt-4o-mini` (binary), top-k = 5.
**Golden set:** 200 pairs (30 human-curated + 170 synthetic). Tier 1 runs against the 30 human pairs with `gold_chunk_ids`; Tier 2 runs against the same 30.
**Judge calibration:** faithfulness `1.000` (25/25), answer_relevance `0.920` (23/25) — both clear of the 0.90 bar.

### Tier 1 — Retrieval (deterministic)

| Metric | Score |
|---|---|
| `hit_rate@5` | **0.567** |
| `recall@5` | 0.533 |
| `mrr` | 0.436 |
| `context_precision` | 0.434 |

### Tier 2 — Generation (LLM judges)

| Metric | Score |
|---|---|
| `faithfulness` | **0.867** |
| `answer_relevance` | 0.793 |
| `task_success` | 0.690 |

### Diagnostic at v1.0

Retrieval is the weakest link. `hit_rate@5 = 0.567` means ~43% of questions don't see any gold chunk in the top 5; `mrr = 0.436` shows that when gold chunks *do* surface, they're often not at rank 1. Two likely culprits: the `recursive` chunker fragments dense technical answers across chunk boundaries; embedding similarity favours surface lexical overlap and retrieves nearby-but-wrong chunks when the question is worded differently from the source.

Generation stays grounded when context is good — `faithfulness = 0.867` shows the LLM is not hallucinating outside what it was given. The gap between `faithfulness` (0.867) and `task_success` (0.690) is the LLM faithfully answering with the *wrong* context: retrieval misses leave generation nothing to lean on. `answer_relevance` (0.793) sits between the two; the judge sometimes scores partial-but-on-topic answers as `No` — a known judge precision issue per calibration examples cal046/cal049.

(The A/B/C/D diagnostic later in this doc reframes the headline: effective coverage is closer to 0.767 than the raw `hit_rate` reports.)

### Cost to capture v1.0

| Step | Cost |
|---|---|
| Whisper transcription (one-time, 61.5 min audio) | ~$0.37 |
| Tier 1 retrieval (30 `/query` calls, embedding only) | ~$0.01 |
| Tier 2 generation (30 Claude Sonnet generations + 90 judge calls) | ~$1.50 |
| Synthetic Q&A generation (170 pairs via Ragas + GPT-4o-mini) | ~$0.40 |
| Judge calibration | ~$0.01 |
| **Total** | **~$2.30** |

Ongoing: ~$1.50 per nightly Tier 2 run; ~$0.01 per PR for Tier 1.

---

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

### Diagnostic: why the raw retrieval numbers were pessimistic

The retrieval metric `hit_rate@10 = 0.633` looks weak in isolation — but it hides a measurement artifact, not a system failure. (Note: the end-to-end `task_success = 0.733` from the table above is a separate measurement; the reframe below only adjusts the retrieval-coverage view, not `task_success`.) `scripts/diagnose_retrieval.py` re-runs each of the 30 human-labeled pairs through `/query` (at k=10, the script's default) and the `task_success` judge, then buckets each:

| Bucket | Definition | Count (recursive + k=10 dense) |
|---|---|---:|
| **A** | gold retrieved + answer correct | 18 |
| **B** | gold retrieved + answer wrong | 1 |
| **C** | gold MISSED but answer correct | 5 |
| **D** | gold missed + answer wrong | 6 |

**Effective retrieval coverage = (A + C) / 30 = 23/30 = 0.767**, not the 0.633 the metric reports. The 14-point gap is the C bucket — cases where retrieval found *different* chunks that also support the answer, but the gold label only enumerated one or two specific chunks. The labels are correct but narrow: when the same fact appears in multiple chunks of the corpus, the human labeler picked one and the system finds another.

**Generation reliability** is strong: of 24 cases where retrieval surfaced supporting context (A + B), 23 produced correct answers. The LLM almost never invents.

**The 6 real D-bucket failures** decompose into three diagnosable patterns:

| Pattern | Example questions | Diagnosis |
|---|---|---|
| Audio transcript retrieval | _"What did the Apollo 11 astronauts say about how Earth looked from the spacecraft during their TV broadcast?"_ and _"What weather formations did Apollo 11 mention seeing on Earth from space?"_ | Both pull from the Whisper-transcribed audio. Dense embeddings underperform on conversational, lightly-punctuated speech. |
| Lexical-vs-semantic collision | _"What guidance system change preceded the Apollo 11 powered descent?"_, _"What landing radar antenna position did Apollo 11 use during descent?"_, _"How deep did the Lunar Module footpads sink into the lunar surface upon landing?"_ | Dense retrieves topically-adjacent-but-wrong chunks. The exact pattern hybrid retrieval (v1.3 below) targets. |
| Judge precision | _"How much lunar material did the Apollo 11 crew collect and return to Earth?"_ | System answer ("22 kg ≈ 47 lb / 44 lb") was effectively correct against GT ("about 20 kg, 44 lbs") but the judge marked it wrong on the rounding. |

## v1.2 — semantic chunker swap — DISPROVEN

**Hypothesis:** the recursive chunker fragments dense technical answers across chunk boundaries; semantic chunking will keep each answer in one coherent chunk.

**Setup:** re-ingested the Apollo 11 corpus with `chunker=semantic` into `evals-apollo11-semantic-1`. To preserve Tier 1 comparability across a different chunker, `scripts/relabel_gold.py` re-mapped the 30 human-labeled `gold_chunk_ids` from the recursive index onto the new index via word-aligned sliding-window phrase matching (the semantic chunks turned out to be smaller than the recursive ones, so simple substring containment failed in one direction — see the script for the fix).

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

**Setup:** added a `Retriever` abstraction with `DenseRetriever` and `HybridRetriever` implementations. The hybrid path fuses top-20 dense kNN and top-20 BM25 `match` results via equal-weight Reciprocal Rank Fusion. Exposed via `Settings.retrieval_mode = "dense" | "hybrid"`, dispatched at orchestrator construction.

**Result (Tier 2 at k=10):**

| Metric | dense | hybrid (1:1) | hybrid (0.7:0.3) |
|---|---:|---:|---:|
| **task_success** | **0.733** | 0.724 | 0.655 |
| faithfulness | 0.833 | 0.800 | — |
| answer_relevance | 0.867 | 0.867 | — |

**Per-question diagnostic (hybrid 1:1 vs dense):**

| Outcome | Question | Bucket change |
|---|---|---|
| Fixed | _"What landing radar antenna position did Apollo 11 use during descent?"_ | D → A — BM25 surfaced the "Position 2" exact match |
| Fixed | _"How much lunar material did the Apollo 11 crew collect and return to Earth?"_ | D → C — alt chunk now scored correct |
| Regressed | _"Which program alarms were triggered during the Apollo 11 powered descent?"_ | A → D — was working, BM25 displaced it |
| Regressed | _"After the Eagle's powered descent, what was the first major lunar surface event recorded in the mission report timeline?"_ | C → D |
| Regressed | _"What was the total duration of the Apollo 11 mission?"_ | A → D |

Net: +2 fixes, −3 regressions. Tuning the weights toward dense (0.7/0.3) made it worse, not better — single-flip noise at n=30 plus a corpus too small for stable BM25 statistics.

**Why hybrid lost at this scale:** BM25 relies on TF-IDF, which needs enough documents for term-frequency statistics to mean something. With only 1276 chunks and a domain-specific vocabulary (every chunk mentions "Apollo", "lunar", "descent"), BM25 over-promotes chunks that just share the question's keywords. The lexical-collision fix demonstrated in the antenna-position case proves the mechanism is correct; the corpus is the limiting factor.

**Decision:** ship as opt-in. `Settings.retrieval_mode` defaults to `"dense"`; setting `RETRIEVAL_MODE=hybrid` enables the fused path. Code and tests are in place for use at corpus scales where BM25 statistics stabilize (Anthropic's contextual retrieval paper benchmarks at ≥10k documents).

## Documented next experiment (deferred): corpus expansion

The remaining open question is whether v1.3's hybrid lift materializes at corpus scale. The cleanest test is to ingest Apollo 12-17 mission reports + post-mission documentation alongside the existing Apollo 11 corpus, pushing the chunk count from ~1.3k to ~10-15k. BM25's TF-IDF statistics should stabilize, and the lexical-collision-style fixes should outnumber the regressions on a re-run diagnostic.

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

**Total spend:** ~$2.30 to capture v1.0; ~$8 across post-baseline experiments (4× Tier 2 runs at ~$1.50 each + ~$1 in re-ingestion/diagnostic LLM calls + ~$1 budget overrun on the semantic re-ingestion that exposed the batching bugs). The n=30 agent comparison study cost ~$2.12 — see [`AGENTS.md`](AGENTS.md).
