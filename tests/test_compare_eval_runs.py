"""Unit tests for tools/compare_eval_runs.py."""
from __future__ import annotations

import json
from pathlib import Path

from tools.compare_eval_runs import build_markdown_diff


def _write_report(path: Path, body: dict) -> None:
    path.write_text(json.dumps(body))


def test_build_markdown_diff_renders_signed_deltas(tmp_path: Path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    _write_report(a, {"hit_rate@5": 0.70, "faithfulness": 0.85, "n": 100, "tier": "tier1"})
    _write_report(b, {"hit_rate@5": 0.78, "faithfulness": 0.82, "n": 100, "tier": "tier1"})
    md = build_markdown_diff(a, b)
    assert "| hit_rate@5 | 0.700 | 0.780 | +0.080 |" in md
    assert "| faithfulness | 0.850 | 0.820 | -0.030 |" in md


def test_build_markdown_diff_skips_metadata(tmp_path: Path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    _write_report(a, {"run_id": "x", "tier": "tier1", "n": 100, "hit_rate@5": 0.5})
    _write_report(b, {"run_id": "y", "tier": "tier1", "n": 100, "hit_rate@5": 0.6})
    md = build_markdown_diff(a, b)
    # metadata never appears as a delta row
    assert "| run_id |" not in md
    assert "| tier |" not in md
    assert "| n |" not in md
    # but the real metric does
    assert "hit_rate@5" in md


def test_build_markdown_diff_handles_missing_key(tmp_path: Path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    _write_report(a, {"hit_rate@5": 0.5})
    _write_report(b, {"hit_rate@5": 0.6, "task_success": 0.7})
    md = build_markdown_diff(a, b)
    # task_success only in `after`; before should render as —
    assert "task_success" in md
    assert "| — | 0.700 | n/a |" in md or "task_success | — | 0.700" in md


def test_build_markdown_diff_orders_task_success_first(tmp_path: Path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    _write_report(a, {"faithfulness": 0.8, "task_success": 0.6, "answer_relevance": 0.7})
    _write_report(b, {"faithfulness": 0.85, "task_success": 0.7, "answer_relevance": 0.75})
    md = build_markdown_diff(a, b)
    # task_success row should appear before other metrics
    ts_idx = md.index("task_success")
    faith_idx = md.index("faithfulness")
    assert ts_idx < faith_idx
