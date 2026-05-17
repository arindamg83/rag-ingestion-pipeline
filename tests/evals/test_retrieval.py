"""Tier 1: deterministic retrieval metrics across the gold-tagged subset of qa_pairs."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.evals._metrics import context_precision, hit_rate_at_k, mrr, recall_at_k

REPORTS = Path(__file__).parent / "reports"
K = 10


@pytest.mark.eval_tier1
def test_tier1_retrieval_metrics(eval_app, ingested_corpus, golden_set):
    """Run all gold-tagged Q&A through /query and compute hit_rate@K, recall@K, MRR, context_precision."""
    pairs_with_gold = [p for p in golden_set if p.gold_chunk_ids]
    if not pairs_with_gold:
        pytest.skip("no golden pairs have gold_chunk_ids — populate them first")

    hit_rates: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    precisions: list[float] = []

    with TestClient(eval_app) as client:
        for pair in pairs_with_gold:
            res = client.post("/query", json={"query": pair.question, "k": K})
            assert res.status_code == 200, f"q={pair.id} failed: {res.text}"
            sources = res.json().get("sources", [])
            retrieved = [s["chunk_id"] for s in sources]
            gold = set(pair.gold_chunk_ids)
            hit_rates.append(hit_rate_at_k(retrieved, gold, K))
            recalls.append(recall_at_k(retrieved, gold, K))
            mrrs.append(mrr(retrieved, gold))
            precisions.append(context_precision(retrieved, gold))

    n = len(pairs_with_gold)
    summary = {
        "run_id": datetime.now(tz=timezone.utc).isoformat(),
        "tier": "tier1",
        "n": n,
        "k": K,
        f"hit_rate@{K}": sum(hit_rates) / n,
        f"recall@{K}": sum(recalls) / n,
        "mrr": sum(mrrs) / n,
        "context_precision": sum(precisions) / n,
    }
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"tier1-{datetime.now(tz=timezone.utc):%Y%m%dT%H%M%S}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nTier 1 summary (n={n}, K={K}):")
    for key, val in summary.items():
        if key not in ("n", "k", "tier", "run_id"):
            print(f"  {key}: {val:.3f}")
    # v1 ships reporting only — no thresholds in PR 1
