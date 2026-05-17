"""Tier 2 agent comparison study: 4 architectures × N gold-tagged Q&A.

For each Q&A in the human-curated subset (those with source == "human"),
dispatch through each of the 4 agent architectures via POST /agent/query
(against a subprocess uvicorn — see `agent_uvicorn` fixture in conftest.py).
Capture cost / latency / iterations / answer. Then judge each answer with
the same gpt-4o-mini judges used for the /query baseline.

Limitations (documented honestly):
- Faithfulness judge is NOT applied. /agent/query returns rag_calls
  summaries but not the retrieved chunk text — the agents drop source
  chunks at the RAGTool layer before returning to the route. Re-enabling
  faithfulness would require extending AgentRAGCall + RAGCallRecord to
  retain source text. That's a separate piece of work.
- Subset = the 30 gold-tagged human Q&A by default. Use
  AGENT_COMPARISON_ALL=1 env var to run the full 200.
- Architectures run sequentially (one per parametrize fixture) — no
  attempt at intra-architecture parallelism. Pytest-xdist can parallelise
  across architectures via -n if needed.

Reports land at:
  tests/evals/reports/agent-{architecture}-{timestamp}.json

Render the leaderboard:
  python tools/agent_comparison_report.py tests/evals/reports/agent-*.json
"""
from __future__ import annotations

import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from openai import OpenAIError

from tests.evals.judges.answer_relevance import AnswerRelevanceJudge
from tests.evals.test_end_to_end import TaskSuccessJudge

REPORTS = Path(__file__).parent / "reports"

# How long to allow each agent run. Hierarchical's "deep" worker + Multi-Agent
# revisions can stretch — give plenty of headroom but bail before a hang takes
# the whole eval run hostage.
PER_QUERY_TIMEOUT_SECONDS = 180.0

ARCHITECTURES = ("react", "plan_execute", "multi_agent", "hierarchical")


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if p >= 1.0:
        return max(values)
    return statistics.quantiles(sorted(values), n=100)[int(p * 100) - 1]


@pytest.mark.eval_tier2
@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_agent_comparison(
    architecture, agent_uvicorn, ingested_corpus, golden_set, judge_client
):
    """Run {architecture} across the gold-tagged Q&A; record cost/latency/judges."""
    # Subset: human-curated unless AGENT_COMPARISON_ALL=1 (then all 200).
    # The 30 human pairs have ground_truth that the task_success judge needs.
    # Synthetic pairs (170 of them) also have ground_truth from Ragas, so we
    # CAN run them too; just default to the human set for cost discipline.
    if os.getenv("AGENT_COMPARISON_ALL") == "1":
        pairs = list(golden_set)
    else:
        pairs = [p for p in golden_set if p.source == "human"]

    # AGENT_COMPARISON_LIMIT lets smoke runs target a small prefix
    # (e.g. AGENT_COMPARISON_LIMIT=3 to validate the harness before scaling).
    limit = os.getenv("AGENT_COMPARISON_LIMIT")
    if limit:
        pairs = pairs[: int(limit)]

    if not pairs:
        pytest.skip("no Q&A pairs match the selection — populate golden_set first")

    rel_judge = AnswerRelevanceJudge(client=judge_client, model="gpt-4o-mini")
    task_judge = TaskSuccessJudge(client=judge_client, model="gpt-4o-mini")

    per_question: list[dict] = []
    errors: list[dict] = []

    with httpx.Client(timeout=PER_QUERY_TIMEOUT_SECONDS) as client:
        for pair in pairs:
            try:
                res = client.post(
                    f"{agent_uvicorn}/agent/query",
                    json={"question": pair.question, "architecture": architecture},
                )
            except httpx.RequestError as e:
                errors.append({"id": pair.id, "stage": "http", "error": str(e)})
                continue
            if res.status_code != 200:
                errors.append({"id": pair.id, "stage": "agent", "status": res.status_code, "body": res.text[:500]})
                continue

            body = res.json()
            answer = body["answer"]

            # Judges — record errors per-question rather than aborting the run.
            # OpenAIError covers transient issues (rate limit, connection, 5xx)
            # that have crashed long evals in the past; ValueError covers
            # parser failures on ambiguous judge output.
            try:
                rel_label = rel_judge.judge(question=pair.question, answer=answer).label
            except (ValueError, OpenAIError) as e:
                rel_label = None
                errors.append({"id": pair.id, "metric": "answer_relevance", "error": str(e)})
            try:
                task_label = task_judge.judge(
                    question=pair.question, ground_truth=pair.ground_truth, answer=answer
                ).label
            except (ValueError, OpenAIError) as e:
                task_label = None
                errors.append({"id": pair.id, "metric": "task_success", "error": str(e)})

            per_question.append({
                "id": pair.id,
                "question": pair.question,
                "answer": answer,
                "iterations": body["iterations"],
                "cost_usd": body["cost_usd"],
                "latency_seconds": body["latency_seconds"],
                "agent_tokens_input": body["agent_tokens_input"],
                "agent_tokens_output": body["agent_tokens_output"],
                "rag_calls_count": len(body["rag_calls"]),
                "answer_relevance": rel_label,
                "task_success": task_label,
            })

    # Aggregate metrics
    costs = [r["cost_usd"] for r in per_question]
    latencies = [r["latency_seconds"] for r in per_question]
    iters = [r["iterations"] for r in per_question]
    rel_scored = [r["answer_relevance"] for r in per_question if r["answer_relevance"] is not None]
    task_scored = [r["task_success"] for r in per_question if r["task_success"] is not None]

    task_success_rate = (sum(task_scored) / len(task_scored)) if task_scored else 0.0
    total_cost = sum(costs)
    cost_per_correct = (
        total_cost / sum(task_scored) if task_scored and sum(task_scored) > 0 else None
    )

    summary = {
        "run_id": datetime.now(tz=timezone.utc).isoformat(),
        "architecture": architecture,
        "n_attempted": len(pairs),
        "n_completed": len(per_question),
        "n_errors": len(errors),
        "metrics": {
            "cost_total_usd": total_cost,
            "cost_mean_usd": statistics.mean(costs) if costs else 0.0,
            "cost_p95_usd": _percentile(costs, 0.95) if costs else 0.0,
            "latency_mean_s": statistics.mean(latencies) if latencies else 0.0,
            "latency_p50_s": _percentile(latencies, 0.50) if latencies else 0.0,
            "latency_p95_s": _percentile(latencies, 0.95) if latencies else 0.0,
            "iterations_mean": statistics.mean(iters) if iters else 0.0,
            "answer_relevance_rate": (sum(rel_scored) / len(rel_scored)) if rel_scored else 0.0,
            "task_success_rate": task_success_rate,
            "cost_per_correct_answer_usd": cost_per_correct,
            "n_relevance_scored": len(rel_scored),
            "n_task_success_scored": len(task_scored),
        },
        "errors": errors,
        "per_question": per_question,
    }

    REPORTS.mkdir(exist_ok=True)
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%S")
    out = REPORTS / f"agent-{architecture}-{timestamp}.json"
    out.write_text(json.dumps(summary, indent=2))

    # Stdout summary for live visibility
    print(f"\n[{architecture}] n={summary['n_completed']}/{summary['n_attempted']}")
    m = summary["metrics"]
    print(f"  cost_total=${m['cost_total_usd']:.3f}  mean=${m['cost_mean_usd']:.4f}  p95=${m['cost_p95_usd']:.4f}")
    print(f"  latency mean={m['latency_mean_s']:.1f}s  p50={m['latency_p50_s']:.1f}s  p95={m['latency_p95_s']:.1f}s")
    print(f"  iterations_mean={m['iterations_mean']:.1f}")
    print(f"  answer_relevance={m['answer_relevance_rate']:.3f} (n={m['n_relevance_scored']})")
    print(f"  task_success={m['task_success_rate']:.3f} (n={m['n_task_success_scored']})")
    if cost_per_correct is not None:
        print(f"  cost_per_correct=${cost_per_correct:.4f}")
    if errors:
        print(f"  ERRORS: {len(errors)} (see report JSON)")
    print(f"  → {out}")
