"""Tests for tools/agent_comparison_report.py — the leaderboard renderer.

The renderer reads per-architecture eval-report JSONs and emits a markdown
leaderboard. These tests construct minimal valid summaries and assert that
the rendered output:

  - Contains a row per architecture
  - Picks the right winner for each metric (ties allowed)
  - Sums total cost across architectures
  - Handles missing $/correct gracefully (architectures where 0 answers
    were judged correct yield None for cost_per_correct)

Importing the renderer requires adding `tools/` to sys.path because it
isn't a package — it's a script. We do that at test-collect time only.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

# Load the script as a module without requiring tools/ to be a package.
_TOOL_PATH = Path(__file__).resolve().parent.parent / "tools" / "agent_comparison_report.py"
_spec = importlib.util.spec_from_file_location("agent_comparison_report", _TOOL_PATH)
assert _spec and _spec.loader
agent_comparison_report = importlib.util.module_from_spec(_spec)
sys.modules["agent_comparison_report"] = agent_comparison_report
_spec.loader.exec_module(agent_comparison_report)


def _summary(arch: str, run_id: str, **overrides) -> dict:
    """Build a minimal valid eval-report summary for one architecture.

    Defaults match the shape that test_agent_comparison.py writes; overrides
    let specific tests vary one metric to assert renderer behavior.
    """
    base = {
        "run_id": run_id,
        "architecture": arch,
        "n_attempted": 30,
        "n_completed": 30,
        "n_errors": 0,
        "metrics": {
            "cost_total_usd": 0.5,
            "cost_mean_usd": 0.0167,
            "cost_p95_usd": 0.04,
            "latency_mean_s": 12.0,
            "latency_p50_s": 11.0,
            "latency_p95_s": 30.0,
            "iterations_mean": 1.5,
            "answer_relevance_rate": 0.9,
            "task_success_rate": 0.75,
            "cost_per_correct_answer_usd": 0.022,
            "n_relevance_scored": 30,
            "n_task_success_scored": 30,
        },
        "errors": [],
        "per_question": [],
    }
    base["metrics"].update(overrides)
    return base


def _write_report(tmp_path: Path, summary: dict) -> Path:
    p = tmp_path / f"agent-{summary['architecture']}-{summary['run_id'].replace(':', '')}.json"
    p.write_text(json.dumps(summary))
    return p


def test_render_contains_one_row_per_architecture(tmp_path: Path):
    paths = [
        _write_report(tmp_path, _summary("react", "2026-05-13T01:00:00")),
        _write_report(tmp_path, _summary("plan_execute", "2026-05-13T02:00:00")),
        _write_report(tmp_path, _summary("multi_agent", "2026-05-13T03:00:00")),
        _write_report(tmp_path, _summary("hierarchical", "2026-05-13T04:00:00")),
    ]
    by_arch = agent_comparison_report._load(paths)
    out = agent_comparison_report.render(by_arch)
    for display in ("ReAct", "Plan-and-Execute", "Multi-Agent", "Hierarchical"):
        assert display in out


def test_render_picks_lowest_cost_winner(tmp_path: Path):
    """Hierarchical at $0.01 must beat ReAct at $0.05 on mean cost."""
    paths = [
        _write_report(tmp_path, _summary("react", "2026-05-13T01:00:00", cost_mean_usd=0.05)),
        _write_report(tmp_path, _summary("hierarchical", "2026-05-13T02:00:00", cost_mean_usd=0.01)),
    ]
    out = agent_comparison_report.render(agent_comparison_report._load(paths))
    # The winner-by-metric table marks the winner with **bold**.
    # ReAct should NOT be the cost winner; Hierarchical should be.
    assert "| Lowest mean cost | **Hierarchical**" in out


def test_render_picks_highest_task_success_winner(tmp_path: Path):
    paths = [
        _write_report(tmp_path, _summary("react", "2026-05-13T01:00:00", task_success_rate=0.95)),
        _write_report(tmp_path, _summary("hierarchical", "2026-05-13T02:00:00", task_success_rate=0.70)),
    ]
    out = agent_comparison_report.render(agent_comparison_report._load(paths))
    assert "| Highest task_success | **ReAct**" in out


def test_render_total_cost_sums_across_architectures(tmp_path: Path):
    paths = [
        _write_report(tmp_path, _summary("react", "2026-05-13T01:00:00", cost_total_usd=0.5)),
        _write_report(tmp_path, _summary("plan_execute", "2026-05-13T02:00:00", cost_total_usd=0.7)),
    ]
    out = agent_comparison_report.render(agent_comparison_report._load(paths))
    # $0.5 + $0.7 = $1.2
    assert "Total compute cost across this run: $1.200" in out


def test_render_handles_none_cost_per_correct(tmp_path: Path):
    """An architecture with 0 task_success leaves cost_per_correct as None
    (division by zero protection). Renderer must show — for the cell and
    skip that architecture in the ROI winner selection."""
    paths = [
        _write_report(tmp_path, _summary("react", "2026-05-13T01:00:00",
                                         cost_per_correct_answer_usd=None,
                                         task_success_rate=0.0)),
        _write_report(tmp_path, _summary("hierarchical", "2026-05-13T02:00:00",
                                         cost_per_correct_answer_usd=0.02)),
    ]
    out = agent_comparison_report.render(agent_comparison_report._load(paths))
    # The em-dash placeholder for None should appear in the table
    assert "| —" in out or " — " in out
    # The ROI winner should be Hierarchical (the only one with a value)
    assert "**Best cost-per-correct-answer (ROI)** | **Hierarchical**" in out


def test_load_keeps_most_recent_report_per_architecture(tmp_path: Path):
    """If multiple files exist for the same architecture, _load keeps the
    one with the latest run_id."""
    older = _write_report(tmp_path, _summary("react", "2026-05-12T01:00:00", cost_mean_usd=0.99))
    newer = _write_report(tmp_path, _summary("react", "2026-05-13T01:00:00", cost_mean_usd=0.01))
    by_arch = agent_comparison_report._load([older, newer])
    assert by_arch["react"]["metrics"]["cost_mean_usd"] == pytest.approx(0.01)


def test_load_warns_on_missing_architecture_field(tmp_path: Path, capsys):
    """Reports without an 'architecture' field are skipped with a warning."""
    bad = tmp_path / "weird.json"
    bad.write_text(json.dumps({"run_id": "x", "metrics": {}}))
    by_arch = agent_comparison_report._load([bad])
    assert by_arch == {}
    captured = capsys.readouterr()
    assert "missing 'architecture' field" in captured.err


def test_render_returns_placeholder_when_no_reports(tmp_path: Path):
    out = agent_comparison_report.render({})
    assert "no per-architecture reports found" in out
