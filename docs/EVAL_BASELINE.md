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

All clear of the 0.90 bar — the suite is allowed to run.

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

1. **Try `recursive` → `semantic` chunker swap.** Semantic chunking should keep dense technical answers in single chunks. Re-run baseline and use `tools/compare_eval_runs.py` to confirm.
2. **Try increasing top-k from 5 to 10.** Recall and hit_rate are the bottleneck; cheap intervention.
3. **Backfill `gold_chunk_ids` for some synthetic pairs.** Currently only 30/200 contribute to Tier 1 — small N.
4. **Hybrid retrieval (BM25 + dense + rerank).** Mentioned in Anthropic's contextual retrieval research as the consensus best practice.
5. **Tighten the answer-relevance judge prompt.** Re-calibrate against the cal046/cal049 patterns.

Phase 4 thinking explicitly defers to v2 — these are baseline-improvement experiments, not infrastructure work.

→ Outcomes of these and later experiments are tracked in [`EVAL_EXPERIMENTS.md`](EVAL_EXPERIMENTS.md).

## Thresholds

**v1 ships reporting only.** No hard thresholds in CI.

Once a stable distribution emerges (say, 5 nightly runs of Tier 2 within ±0.02 of these numbers), the follow-up PR will add thresholds at `baseline × 0.95`. The numbers below are anchored to the v1.0 (k=5) baseline; v1.1 subsequently shipped k=10 as the new default — re-derive at that config when the threshold PR lands. See [`EVAL_EXPERIMENTS.md`](EVAL_EXPERIMENTS.md) for the v1.1 numbers.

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

See [`EVAL_EXPERIMENTS.md`](EVAL_EXPERIMENTS.md) for the running log of v1.1, v1.2, v1.3, the A/B/C/D retrieval diagnostic, and documented-but-deferred future experiments.

