"""Unit tests for the golden-set schema + loaders."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.evals.golden._schema import (
    CalibrationExample,
    QAPair,
    load_calibration,
    load_qa_pairs,
)


def test_qa_pair_from_dict_required_and_optional_fields():
    pair = QAPair.from_dict({
        "id": "q1",
        "question": "Q?",
        "ground_truth": "A.",
        "source": "human",
    })
    assert pair.id == "q1"
    assert pair.gold_chunk_ids == ()
    assert pair.tags == ()


def test_qa_pair_from_dict_with_optionals():
    pair = QAPair.from_dict({
        "id": "q2",
        "question": "Q?",
        "ground_truth": "A.",
        "source": "synthetic",
        "gold_chunk_ids": ["sha:abc", "sha:def"],
        "tags": ["pdf", "lunar-descent"],
    })
    assert pair.source == "synthetic"
    assert pair.gold_chunk_ids == ("sha:abc", "sha:def")
    assert pair.tags == ("pdf", "lunar-descent")


def test_load_qa_pairs_round_trip(tmp_path: Path):
    p = tmp_path / "qa.jsonl"
    p.write_text(
        '{"id":"q1","question":"Q1?","ground_truth":"A1.","source":"human","tags":["pdf"]}\n'
        '{"id":"q2","question":"Q2?","ground_truth":"A2.","source":"synthetic"}\n'
    )
    pairs = load_qa_pairs(p)
    assert len(pairs) == 2
    assert pairs[0].tags == ("pdf",)
    assert pairs[1].source == "synthetic"


def test_load_qa_pairs_ignores_blank_lines(tmp_path: Path):
    p = tmp_path / "qa.jsonl"
    p.write_text(
        '{"id":"q1","question":"Q?","ground_truth":"A.","source":"human"}\n'
        '\n'
        '   \n'
        '{"id":"q2","question":"Q?","ground_truth":"A.","source":"synthetic"}\n'
    )
    assert len(load_qa_pairs(p)) == 2


def test_calibration_example_from_dict_strict_int_label():
    cal = CalibrationExample.from_dict({
        "id": "cal1",
        "question": "Q?",
        "answer": "A.",
        "context": ["c1"],
        "metric": "faithfulness",
        "human_label": 1,
    })
    assert cal.human_label == 1
    assert isinstance(cal.human_label, int)


def test_calibration_example_rejects_non_binary_label():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        CalibrationExample.from_dict({
            "id": "cal1",
            "question": "Q?",
            "answer": "A.",
            "context": [],
            "metric": "faithfulness",
            "human_label": 3,
        })


def test_load_calibration_round_trip(tmp_path: Path):
    p = tmp_path / "cal.jsonl"
    p.write_text(
        '{"id":"c1","question":"Q1?","answer":"A1.","context":["ctx"],"metric":"faithfulness","human_label":1}\n'
        '{"id":"c2","question":"Q2?","answer":"A2.","context":[],"metric":"answer_relevance","human_label":0}\n'
    )
    cals = load_calibration(p)
    assert len(cals) == 2
    assert cals[0].metric == "faithfulness"
    assert cals[1].metric == "answer_relevance"
    assert cals[1].context == ()
