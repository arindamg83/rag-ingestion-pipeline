"""Render a markdown delta table between two eval report JSONs.

Each report (Tier 1 or Tier 2 output) is a dict of metric_name -> float, plus
metadata fields (run_id, tier, n, errors, etc.) that are skipped from the diff.

Usage:
    python tools/compare_eval_runs.py before.json after.json
    python tools/compare_eval_runs.py before.json after.json --out diff.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Metadata keys never participate in the delta table.
_METADATA_KEYS = frozenset({"run_id", "tier", "n", "k", "n_scored", "n_faith_scored", "n_rel_scored", "errors"})


def build_markdown_diff(before_path: Path, after_path: Path) -> str:
    """Return a markdown table comparing two eval reports.

    Numeric values get a signed delta; non-numeric or missing values render as 'n/a'.
    """
    before = json.loads(before_path.read_text())
    after = json.loads(after_path.read_text())

    metric_keys = sorted(
        (set(before) | set(after)) - _METADATA_KEYS,
        key=lambda k: (k != "task_success", k),  # task_success first if present, then alpha
    )

    lines = [
        f"# Eval comparison: `{before_path.name}` vs `{after_path.name}`",
        "",
        "| metric | before | after | Δ |",
        "|---|---|---|---|",
    ]
    def _fmt(v):
        if v is None:
            return "—"
        if isinstance(v, (int, float)):
            return f"{v:.3f}"
        return str(v)

    for key in metric_keys:
        bv, av = before.get(key), after.get(key)
        if isinstance(bv, (int, float)) and isinstance(av, (int, float)):
            lines.append(f"| {key} | {bv:.3f} | {av:.3f} | {av - bv:+.3f} |")
        else:
            lines.append(f"| {key} | {_fmt(bv)} | {_fmt(av)} | n/a |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before", type=Path, help="path to baseline report JSON")
    parser.add_argument("after", type=Path, help="path to comparison report JSON")
    parser.add_argument("--out", type=Path, default=None, help="optional path to write the markdown")
    args = parser.parse_args(argv)

    md = build_markdown_diff(args.before, args.after)
    if args.out:
        args.out.write_text(md + "\n")
        print(f"Wrote {args.out}", file=sys.stderr)
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
