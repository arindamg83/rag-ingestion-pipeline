"""Measures judge↔human agreement against calibration.jsonl.

HARD FAILS if agreement < 0.90 for any metric (Hamel's bar).
Writes scores to tests/evals/golden/calibration_report.json.

Usage:
  python -m tests.evals.scripts.calibrate_judges
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

from openai import OpenAI

from tests.evals.golden._schema import load_calibration
from tests.evals.judges.faithfulness import FaithfulnessJudge
from tests.evals.judges.answer_relevance import AnswerRelevanceJudge

GOLDEN = Path(__file__).parent.parent / "golden"
THRESHOLD = 0.90


def main() -> int:
    cals = load_calibration(GOLDEN / "calibration.jsonl")
    client = OpenAI()
    judges = {
        "faithfulness": FaithfulnessJudge(client=client, model="gpt-4o-mini"),
        "answer_relevance": AnswerRelevanceJudge(client=client, model="gpt-4o-mini"),
    }
    results: dict[str, dict] = {}
    failed: list[str] = []

    for metric, judge in judges.items():
        rows = [c for c in cals if c.metric == metric]
        if not rows:
            print(f"WARN: no calibration rows for {metric}", file=sys.stderr)
            continue
        agree = 0
        disagreements = []
        for row in rows:
            try:
                if metric == "faithfulness":
                    pred = judge.judge(question=row.question, answer=row.answer, context=list(row.context))
                else:
                    pred = judge.judge(question=row.question, answer=row.answer)
            except Exception as e:
                disagreements.append({"id": row.id, "error": str(e)})
                continue
            if pred.label == row.human_label:
                agree += 1
            else:
                disagreements.append({
                    "id": row.id, "human": row.human_label, "judge": pred.label,
                    "raw": pred.raw_response[:200]
                })
        score = agree / len(rows)
        results[metric] = {
            "agreement": score, "n": len(rows), "model": judge.model,
            "disagreements": disagreements,
        }
        print(f"  {metric}: {score:.3f} ({agree}/{len(rows)})", file=sys.stderr)
        if score < THRESHOLD:
            failed.append(f"{metric}: {score:.3f} < {THRESHOLD}")

    (GOLDEN / "calibration_report.json").write_text(json.dumps(results, indent=2))

    if failed:
        print(f"\nFAIL: judge calibration below {THRESHOLD}: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"\nOK: all judges >= {THRESHOLD}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
