"""Schema definitions and loaders for the golden eval set.

Two record types live in `tests/evals/golden/`:

- `QAPair` rows in `qa_pairs.jsonl` — the evaluation set itself
- `CalibrationExample` rows in `calibration.jsonl` — pre-labeled judge examples
  used to verify LLM-as-judge agreement before the suite runs

Both are loaded eagerly; the golden set is small (200 pairs) and read once
per test session via a pytest fixture.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Source = Literal["human", "synthetic"]
Metric = Literal["faithfulness", "answer_relevance"]


@dataclass(frozen=True)
class QAPair:
    id: str
    question: str
    ground_truth: str
    source: Source
    gold_chunk_ids: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, d: dict) -> "QAPair":
        return cls(
            id=d["id"],
            question=d["question"],
            ground_truth=d["ground_truth"],
            source=d["source"],
            gold_chunk_ids=tuple(d.get("gold_chunk_ids", [])),
            tags=tuple(d.get("tags", [])),
        )


@dataclass(frozen=True)
class CalibrationExample:
    id: str
    question: str
    answer: str
    context: tuple[str, ...]
    metric: Metric
    human_label: int  # 0 or 1; enforced at construction time

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationExample":
        label = int(d["human_label"])
        if label not in (0, 1):
            raise ValueError(f"human_label must be 0 or 1, got {d['human_label']!r}")
        return cls(
            id=d["id"],
            question=d["question"],
            answer=d["answer"],
            context=tuple(d.get("context", [])),
            metric=d["metric"],
            human_label=label,
        )


def load_qa_pairs(path: Path) -> list[QAPair]:
    return [
        QAPair.from_dict(json.loads(line))
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def load_calibration(path: Path) -> list[CalibrationExample]:
    return [
        CalibrationExample.from_dict(json.loads(line))
        for line in path.read_text().splitlines()
        if line.strip()
    ]
