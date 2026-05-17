"""Tier 2: LLM-judge metrics — faithfulness and answer_relevance."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.evals.judges.faithfulness import FaithfulnessJudge
from tests.evals.judges.answer_relevance import AnswerRelevanceJudge

REPORTS = Path(__file__).parent / "reports"


@pytest.mark.eval_tier2
def test_tier2_generation_metrics(eval_app, ingested_corpus, golden_set, judge_client):
    """Score every Q&A: did the LLM stay faithful to context? Did it address the question?"""
    faith = FaithfulnessJudge(client=judge_client, model="gpt-4o-mini")
    rel = AnswerRelevanceJudge(client=judge_client, model="gpt-4o-mini")

    faith_labels: list[int] = []
    rel_labels: list[int] = []
    errors: list[dict] = []

    # Use only the human-authored gold-tagged subset for v1; synthetic Q&A have no
    # gold_chunk_ids and we want a stable baseline. Scale to all 200 once tuned.
    pairs = [p for p in golden_set if p.source == "human"]

    with TestClient(eval_app) as client:
        for pair in pairs:
            res = client.post("/query", json={"query": pair.question, "k": 10})
            if res.status_code != 200:
                errors.append({"id": pair.id, "status": res.status_code})
                continue
            body = res.json()
            answer = body["answer"]
            context = [s["text"] for s in body.get("sources", [])]
            try:
                faith_labels.append(faith.judge(question=pair.question, answer=answer, context=context).label)
            except ValueError as e:
                errors.append({"id": pair.id, "metric": "faithfulness", "error": str(e)})
            try:
                rel_labels.append(rel.judge(question=pair.question, answer=answer).label)
            except ValueError as e:
                errors.append({"id": pair.id, "metric": "answer_relevance", "error": str(e)})

    summary = {
        "run_id": datetime.now(tz=timezone.utc).isoformat(),
        "tier": "tier2-generation",
        "n": len(pairs),
        "n_faith_scored": len(faith_labels),
        "n_rel_scored": len(rel_labels),
        "faithfulness": sum(faith_labels) / len(faith_labels) if faith_labels else 0.0,
        "answer_relevance": sum(rel_labels) / len(rel_labels) if rel_labels else 0.0,
        "errors": errors,
    }
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"tier2-gen-{datetime.now(tz=timezone.utc):%Y%m%dT%H%M%S}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nTier 2 generation (n={len(pairs)}):")
    for k in ("faithfulness", "answer_relevance"):
        print(f"  {k}: {summary[k]:.3f}")
    if errors:
        print(f"  errors: {len(errors)} (see report JSON)")
