"""Latency aggregation helpers for agent runs.

Used by the comparison study to summarise per-architecture latency across
hundreds of Q&A evaluations.
"""

from __future__ import annotations

import statistics


def percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile of a list of values.

    Args:
        values: List of measurements (seconds, ms — any consistent unit).
        p: Percentile in [0.0, 1.0].

    Returns:
        Value at the p-th percentile. Returns 0.0 for empty input.

    Raises:
        ValueError: If p is outside [0.0, 1.0].
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"Percentile must be in [0.0, 1.0], got {p}")
    if not values:
        return 0.0
    sorted_values = sorted(values)
    if p == 1.0:
        return sorted_values[-1]
    # quantiles(n=100) returns 99 cut points (1st..99th); index by percentile-1.
    return statistics.quantiles(sorted_values, n=100)[int(p * 100) - 1]


def summarise_latency(values: list[float]) -> dict[str, float]:
    """Compute min, max, mean, p50, p95, p99 for a list of latencies.

    Args:
        values: Per-query latencies (any consistent unit).

    Returns:
        Dict with min/max/mean/p50/p95/p99/count. Zeros when values is empty.
    """
    if not values:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "count": 0}
    return {
        "min": min(values),
        "max": max(values),
        "mean": statistics.mean(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "count": len(values),
    }
