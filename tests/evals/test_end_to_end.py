"""Tier 2: task_success — does the answer convey the same facts as the known ground_truth?"""
from __future__ import annotations
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

from tests.evals.judges.base import BaseJudge, Judgment, parse_binary_response

REPORTS = Path(__file__).parent / "reports"

_TASK_SUCCESS_PROMPT = """You are evaluating whether an ANSWER correctly satisfies a QUESTION
given the known GROUND_TRUTH reference answer.

- "Yes" — the ANSWER conveys the same key facts as GROUND_TRUTH (wording may differ).
- "No"  — the ANSWER misses, contradicts, or hallucinates relative to GROUND_TRUTH.

Reply with exactly one word: Yes or No. Then a brief one-line reason.

QUESTION:
{question}

GROUND_TRUTH:
{ground_truth}

ANSWER:
{answer}
"""


@dataclass
class TaskSuccessJudge(BaseJudge):
    client: OpenAI
    model: str
    name: str = "task_success"

    def prompt(self, *, question: str, ground_truth: str, answer: str) -> str:
        return _TASK_SUCCESS_PROMPT.format(
            question=question, ground_truth=ground_truth, answer=answer
        )

    def judge(self, *, question: str, ground_truth: str, answer: str) -> Judgment:
        prompt = self.prompt(question=question, ground_truth=ground_truth, answer=answer)
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        text = completion.choices[0].message.content
        return Judgment(label=parse_binary_response(text), raw_response=text, cache_hit=False)


@pytest.mark.eval_tier2
def test_tier2_task_success(eval_app, ingested_corpus, golden_set, judge_client):
    """Binary verdict on whether each answer matches its ground truth."""
    judge = TaskSuccessJudge(client=judge_client, model="gpt-4o-mini")
    labels: list[int] = []
    errors: list[dict] = []
    pairs = [p for p in golden_set if p.source == "human"]

    with TestClient(eval_app) as client:
        for pair in pairs:
            res = client.post("/query", json={"query": pair.question, "k": 10})
            if res.status_code != 200:
                errors.append({"id": pair.id, "status": res.status_code})
                continue
            answer = res.json()["answer"]
            try:
                labels.append(
                    judge.judge(question=pair.question, ground_truth=pair.ground_truth, answer=answer).label
                )
            except ValueError as e:
                errors.append({"id": pair.id, "error": str(e)})

    summary = {
        "run_id": datetime.now(tz=timezone.utc).isoformat(),
        "tier": "tier2-e2e",
        "n": len(pairs),
        "n_scored": len(labels),
        "task_success": sum(labels) / len(labels) if labels else 0.0,
        "errors": errors,
    }
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"tier2-e2e-{datetime.now(tz=timezone.utc):%Y%m%dT%H%M%S}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nTier 2 e2e (n={len(pairs)}): task_success={summary['task_success']:.3f}")
    if errors:
        print(f"  errors: {len(errors)} (see report JSON)")
