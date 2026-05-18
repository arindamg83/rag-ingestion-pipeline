# RAG Evaluation

This document describes how we measure RAG quality. It is the human-facing counterpart to the eval harness in `tests/evals/`.

> **Related:** the same eval framework extends to agent comparison. See
> [`AGENTS.md`](AGENTS.md) for the four-architecture LangGraph comparison
> study (`pytest tests/evals/test_agent_comparison.py -m eval_tier2`),
> which dispatches the 30 human-curated Q&A through each agent via a
> subprocess `uvicorn` and judges the answers with the same answer_relevance
> + task_success judges used for `/query` below. Faithfulness is not yet
> applied to agents — `/agent/query` returns rag_calls summaries but not
> the retrieved chunk text. Re-enabling needs the `AgentRAGCall` +
> `RAGCallRecord` schemas to retain source chunks.

## Thesis

> Evals are not a framework choice — they are an error-analysis discipline.
> The framework is just the harness.

RAG failures decompose into six conditional probabilities. The eval suite's
job is **diagnosis**, not grading: it tells us *which* of the six is failing
when something goes wrong.

## What we measure

We use Jason Liu's six-metric taxonomy for RAG failures, augmented with `context_precision` as a supplementary Tier 1 ranking-quality diagnostic:

| Tier | Metric | What it asks | Computed by |
|---|---|---|---|
| 1 | hit_rate@k | Did any gold chunk appear in top-k? | deterministic |
| 1 | recall@k | What fraction of gold chunks made top-k? | deterministic |
| 1 | MRR | How highly ranked was the first gold chunk? | deterministic |
| 1 | context_precision | Average precision over positions of gold chunks | deterministic |
| 2 | faithfulness | Is the answer grounded in retrieved context? | LLM judge (binary) |
| 2 | answer_relevance | Does the answer address the question? | LLM judge (binary) |
| 2 | task_success | Does the answer convey the same facts as ground truth? | LLM judge (binary) |

`k` is configurable; the suite defaults to `k=10` to match the `/query` Pydantic default. Override by editing `K` in `tests/evals/test_retrieval.py`.

## Corpus

Apollo 11 mission archive — NASA public-domain assets across four modalities:

- **PDF**: NASA Apollo 11 Mission Report (NTRS 19710015566, ~12 MB)
- **Audio**: Apollo 11 Highlights audio reel from Internet Archive (~87 MB, 61.5 min)
- **Images**: AS11-40-5903 (Aldrin visor) + AS11-44-6642 (LM ascent) from images-assets.nasa.gov
- **Transcripts**: Apollo Lunar Surface Journal overview + summary (history.nasa.gov)

Provenance + SHA-256 per asset is recorded in
[`tests/evals/corpus/MANIFEST.md`](../tests/evals/corpus/MANIFEST.md). The
`fetch_corpus.py` script downloads, hashes, and fails on any mismatch
(byte-stability gate).

## Golden set

[`tests/evals/golden/qa_pairs.jsonl`](../tests/evals/golden/qa_pairs.jsonl)
— 200 Q&A pairs (30 hand-curated + 170 synthetic). Each entry tagged with
`source: "human"` or `"synthetic"`. Schema and authoring rules:
[`tests/evals/golden/README.md`](../tests/evals/golden/README.md).

The 30 human pairs carry verified `gold_chunk_ids` pointing at indexed chunks
that contain the answer — Tier 1 retrieval metrics use these. Synthetic
pairs are scored on Tier 2 metrics only.

## Judge calibration (non-negotiable)

LLM judges (GPT-4o-mini, binary pass/fail prompts) are calibrated against
~50 hand-labeled examples in
[`tests/evals/golden/calibration.jsonl`](../tests/evals/golden/calibration.jsonl).
**The suite refuses to run unless judges hit ≥0.90 agreement** with humans
(per Hamel Husain's calibrated-LLM-as-judge methodology).

Current calibration (see `tests/evals/golden/calibration_report.json`):
- faithfulness: 1.000
- answer_relevance: 0.920

Re-run after any prompt change:
```bash
python -m tests.evals.scripts.calibrate_judges
```

## How to run

```bash
# 1. Bring up local services
docker compose up -d opensearch phoenix

# 2. One-time setup (idempotent — SHA-256 dedup makes reruns cheap)
python -m tests.evals.scripts.fetch_corpus       # downloads + verifies corpus
python -m tests.evals.scripts.ingest_corpus      # ingests into evals-apollo11-{git_sha}
python -m tests.evals.scripts.calibrate_judges   # validates judges, hard-fails <0.90

# 3. Run evals
pytest tests/evals/ -v -m eval_smoke             # ~30s; CI gate
pytest tests/evals/ -v -m eval_tier1             # ~2min; deterministic metrics, free
pytest tests/evals/ -v -m eval_tier2             # ~5min; LLM-judge metrics, ~$1.50
```

Each test writes a JSON report into `tests/evals/reports/` (gitignored).

## Comparing two runs

```bash
python tools/compare_eval_runs.py reports/baseline.json reports/after-swap.json
```

Renders a markdown delta table with signed deltas per metric. Use this to
diagnose what moved when you change a chunker, embedding model, or LLM.

## CI

Two-tier:

- **`.github/workflows/tests.yml`** — every PR, includes `eval_smoke` +
  `eval_tier1`. ~$0.01/run. Currently report-only (no thresholds gating
  merge); thresholds will be added in a follow-up PR at `baseline × 0.95`
  once we have a stable baseline distribution.
- **`.github/workflows/evals-nightly.yml`** — cron 06:00 UTC + manual
  dispatch + `needs-eval` PR label. Runs Tier 2 metrics, uploads JSON
  artifacts (30-day retention). ~$1.50/run.

### CI tradeoff: audio skipped

CI ingest passes `--skip-audio` to `ingest_corpus.py` to avoid the recurring
Whisper API cost (~$0.37/run × 30 nightly runs/month = ~$11/month). The
multimodal claim is still supported in CI by PDF, image, and transcript
modalities; the audio path is covered by local dev runs and the chunked
Whisper transcription code in `loaders/audio.py` is exercised by unit tests.

## How to interpret a run

The Tier 1 numbers tell you where retrieval is failing.
The Tier 2 numbers tell you where generation is failing.
The gap between `faithfulness` and `task_success` is the most useful diagnostic:

- **Faithful but unsuccessful** = the retrieved context lacks the answer
  (retrieval problem; tune the retriever or expand top-k).
- **Unfaithful and unsuccessful** = the LLM is hallucinating despite available
  context (generation problem; tune the prompt or use a stronger model).
- **Faithful and successful but low retrieval** = lucky generation; the model
  is leaning on training data (long-term risk; tighten prompts to abstain
  when context is weak).

### Per-question diagnosis — A/B/C/D bucketing

The aggregate Tier 1/2 numbers can hide a measurement artifact: when the corpus has multiple chunks that support an answer, the human labeler picks one as `gold_chunk_ids` but the system may retrieve a different valid one — that counts as a Tier 1 "miss" even though the answer is correct.

`tests/evals/scripts/diagnose_retrieval.py` re-runs each gold-tagged question through `/query` + the task_success judge and buckets each into:

- **A** — gold retrieved + answer correct (system works)
- **B** — gold retrieved + answer wrong (generation issue)
- **C** — gold MISSED but answer correct (gold labels are narrower than the corpus)
- **D** — gold missed + answer wrong (real retrieval failure)

`(A + C) / n` is the effective retrieval coverage; `(A + B) / n` is what `hit_rate@k` reports. The gap is the C bucket. Inspect C cases to validate gold labeling; inspect D cases to find real retrieval gaps.

## Retrieval modes

`/query` retrieval is pluggable via `Settings.retrieval_mode`:

- `dense` (default) — embed query + HNSW kNN against OpenSearch
- `hybrid` — dense kNN + BM25 in parallel, fused with equal-weight Reciprocal Rank Fusion

Hybrid is opt-in (`RETRIEVAL_MODE=hybrid`); dense wins at this corpus scale because BM25 needs more documents for term-frequency statistics to stabilize. Full empirical tradeoff in [`EVAL_EXPERIMENTS.md`](EVAL_EXPERIMENTS.md).

## Baseline

See [`docs/EVAL_BASELINE.md`](EVAL_BASELINE.md) for the frozen v1.0 numbers, and [`docs/EVAL_EXPERIMENTS.md`](EVAL_EXPERIMENTS.md) for the running log of every experiment that built on top.

## Adding new Q&A pairs

See [`tests/evals/golden/README.md`](../tests/evals/golden/README.md).

## Swapping in your own corpus

Apollo 11 is the example fixture this repo ships with — chosen for being
multimodal, public-domain, and verifiable. The eval framework itself is
corpus-agnostic. To run it against a different corpus:

### 1. Replace the corpus assets

Drop your documents into `tests/evals/corpus/<modality>/`:

- `pdf/` — `.pdf` files
- `transcripts/` — `.html`, `.md`, `.txt`
- `images/` — `.png`, `.jpg`, `.tiff`, `.bmp` (OCR via Tesseract)
- `audio/` — `.mp3`, `.wav`, `.m4a` (transcription via Whisper)

Either keep the Apollo files alongside (mixed corpus) or delete them. Files
are tracked in git, so commit your additions.

### 2. (Optional) Update `MANIFEST.md` for hash verification

If you want `fetch_corpus.py --verify` to keep working as a byte-stability
gate, update [`tests/evals/corpus/MANIFEST.md`](../tests/evals/corpus/MANIFEST.md)
with your file URLs + SHA-256 hashes. Skip this if you don't need hash
verification — the corpus files are committed and ingest works without it.

### 3. Replace `qa_pairs.jsonl`

Write your own Q&A pairs in
[`tests/evals/golden/qa_pairs.jsonl`](../tests/evals/golden/qa_pairs.jsonl)
following the schema in
[`tests/evals/golden/README.md`](../tests/evals/golden/README.md).
Minimum: ~20 human-curated pairs for Tier 1/2 stability; synthetic pairs
can be generated via `python -m tests.evals.scripts.generate_synthetic`.

### 4. Recalibrate the judges against your domain

```bash
python -m tests.evals.scripts.calibrate_judges
```

Judges are LLM-as-judge prompts; agreement-with-humans (≥0.90 threshold)
can shift when the corpus domain changes. If a judge drops below 0.90
on your domain, re-prompt it — don't lower the threshold.

### 5. Re-ingest and run

```bash
python -m tests.evals.scripts.ingest_corpus    # writes to evals-<your-prefix>-{sha}
pytest tests/evals/ -v -m eval_smoke
pytest tests/evals/ -v -m eval_tier1
pytest tests/evals/ -v -m eval_tier2
```

### 6. (Optional) Rename the example-named index pattern

The constants `evals-apollo11-{sha}` in
[`tests/evals/conftest.py`](../tests/evals/conftest.py) and
[`tests/evals/scripts/ingest_corpus.py`](../tests/evals/scripts/ingest_corpus.py)
are the index-naming convention for this repo's example corpus. Rename
the prefix in both places to match your corpus (e.g.,
`evals-mydocs-{sha}`); keep the git-SHA suffix for reproducibility.

### What you don't need to change

- Loaders, chunkers, embedding providers, vector store — all corpus-agnostic
- LLM judges and Tier 1/2 metrics — methodology-agnostic
- The `/query` and `/agent/query` API surface
- The agent architectures (ReAct, Plan-and-Execute, Multi-Agent, Hierarchical)

## References

- Jason Liu — *There Are Only 6 RAG Evals*
- Hamel Husain — *LLM Evals: Everything You Need to Know*, *Using LLM-as-a-Judge*
- Anthropic — *Contextual Retrieval*
