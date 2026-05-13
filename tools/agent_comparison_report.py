#!/usr/bin/env python3
"""Render the agent-comparison eval reports as a markdown leaderboard.

Reads per-architecture JSON reports written by test_agent_comparison.py and
prints a comparison table to stdout.

Usage:
    python tools/agent_comparison_report.py tests/evals/reports/agent-*.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


# Display order: by overall cost-efficiency expectation (cheaper first).
# This is opinionated — the actual data may invert it; that's the point.
ARCH_ORDER = ("react", "plan_execute", "multi_agent", "hierarchical")
ARCH_DISPLAY = {
    "react": "ReAct",
    "plan_execute": "Plan-and-Execute",
    "multi_agent": "Multi-Agent",
    "hierarchical": "Hierarchical",
}


def _load(paths: list[Path]) -> dict[str, dict]:
    """Map architecture → most recent summary JSON. If multiple reports for
    the same architecture exist, keep the most recent by run_id."""
    by_arch: dict[str, dict] = {}
    for p in paths:
        summary = json.loads(p.read_text())
        arch = summary.get("architecture")
        if not arch:
            print(f"warn: {p.name} missing 'architecture' field — skipping", file=sys.stderr)
            continue
        existing = by_arch.get(arch)
        if existing is None or summary["run_id"] > existing["run_id"]:
            by_arch[arch] = summary
            by_arch[arch]["_source_file"] = p.name
    return by_arch


def _fmt_cost(v: float | None) -> str:
    return "—" if v is None else f"${v:.4f}"


def _fmt_secs(v: float) -> str:
    return f"{v:.1f}s"


def _fmt_rate(v: float) -> str:
    return f"{v:.3f}"


def render(by_arch: dict[str, dict]) -> str:
    """Build the markdown leaderboard string."""
    archs = [a for a in ARCH_ORDER if a in by_arch]
    if not archs:
        return "(no per-architecture reports found)\n"

    # Header / metadata
    first = by_arch[archs[0]]
    n_attempted = first.get("n_attempted", "?")
    lines: list[str] = []
    lines.append("# Agent Comparison Leaderboard")
    lines.append("")
    lines.append(f"- N (Q&A pairs attempted per architecture): **{n_attempted}**")
    lines.append(f"- Architectures: {', '.join(ARCH_DISPLAY[a] for a in archs)}")
    lines.append("- Judges: answer_relevance (gpt-4o-mini), task_success (gpt-4o-mini)")
    lines.append("- Source files:")
    for a in archs:
        lines.append(f"  - {ARCH_DISPLAY[a]}: `{by_arch[a]['_source_file']}`")
    lines.append("")

    # Main table
    lines.append("## Per-Architecture Metrics")
    lines.append("")
    lines.append("| Architecture | Completed | Errors | Mean cost | p95 cost | Mean latency | p50 latency | p95 latency | Iters | Relevance | Task success | $/correct |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in archs:
        s = by_arch[a]
        m = s["metrics"]
        lines.append(
            f"| **{ARCH_DISPLAY[a]}** "
            f"| {s['n_completed']} "
            f"| {s['n_errors']} "
            f"| {_fmt_cost(m['cost_mean_usd'])} "
            f"| {_fmt_cost(m['cost_p95_usd'])} "
            f"| {_fmt_secs(m['latency_mean_s'])} "
            f"| {_fmt_secs(m['latency_p50_s'])} "
            f"| {_fmt_secs(m['latency_p95_s'])} "
            f"| {m['iterations_mean']:.1f} "
            f"| {_fmt_rate(m['answer_relevance_rate'])} "
            f"| {_fmt_rate(m['task_success_rate'])} "
            f"| {_fmt_cost(m['cost_per_correct_answer_usd'])} |"
        )
    lines.append("")

    # Winner-by-metric
    lines.append("## Winner by Metric")
    lines.append("")
    metrics_to_compare = [
        ("Lowest mean cost", "cost_mean_usd", min, _fmt_cost),
        ("Fastest p50 latency", "latency_p50_s", min, _fmt_secs),
        ("Fastest p95 latency", "latency_p95_s", min, _fmt_secs),
        ("Highest answer_relevance", "answer_relevance_rate", max, _fmt_rate),
        ("Highest task_success", "task_success_rate", max, _fmt_rate),
    ]
    lines.append("| Metric | Winner | Value |")
    lines.append("|---|---|---|")
    for label, key, op, fmt in metrics_to_compare:
        winner_arch = op(archs, key=lambda a: by_arch[a]["metrics"][key])
        winner_val = by_arch[winner_arch]["metrics"][key]
        lines.append(f"| {label} | **{ARCH_DISPLAY[winner_arch]}** | {fmt(winner_val)} |")

    # Cost-per-correct: only consider archs where it's not None
    archs_with_correct = [a for a in archs if by_arch[a]["metrics"].get("cost_per_correct_answer_usd") is not None]
    if archs_with_correct:
        winner = min(archs_with_correct, key=lambda a: by_arch[a]["metrics"]["cost_per_correct_answer_usd"])
        val = by_arch[winner]["metrics"]["cost_per_correct_answer_usd"]
        lines.append(f"| **Best cost-per-correct-answer (ROI)** | **{ARCH_DISPLAY[winner]}** | {_fmt_cost(val)} |")
    lines.append("")

    # Total spend
    total_cost = sum(s["metrics"]["cost_total_usd"] for s in by_arch.values())
    lines.append(f"**Total compute cost across this run: ${total_cost:.3f}**")
    lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, help="agent-*.json report files")
    parser.add_argument("--output", "-o", type=Path, help="Write markdown to file (default: stdout)")
    args = parser.parse_args()

    by_arch = _load(args.reports)
    if not by_arch:
        print("error: no valid reports found", file=sys.stderr)
        return 1

    markdown = render(by_arch)
    if args.output:
        args.output.write_text(markdown)
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
