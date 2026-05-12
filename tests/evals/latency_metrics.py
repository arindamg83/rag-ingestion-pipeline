"""Latency metrics (p50, p95, p99) for agent comparison."""

import statistics
from typing import List


def percentile(data: List[float], p: float) -> float:
    """Compute percentile of a dataset.

    Args:
        data: List of values (e.g., latencies in seconds)
        p: Percentile to compute (0.0-1.0, e.g., 0.50 for median)

    Returns:
        Value at the given percentile

    Raises:
        ValueError: If data is empty or p is out of range
    """
    if not data:
        raise ValueError("Cannot compute percentile of empty dataset")

    if not 0.0 <= p <= 1.0:
        raise ValueError(f"Percentile must be in [0.0, 1.0], got {p}")

    sorted_data = sorted(data)
    return statistics.quantiles(sorted_data, n=100)[int(p * 100) - 1] if p < 1.0 else sorted_data[-1]


def latency_p50(latencies: List[float]) -> float:
    """Compute 50th percentile (median) latency.

    Args:
        latencies: List of latency values in seconds

    Returns:
        Median latency in seconds
    """
    return percentile(latencies, 0.50)


def latency_p95(latencies: List[float]) -> float:
    """Compute 95th percentile latency.

    Args:
        latencies: List of latency values in seconds

    Returns:
        95th percentile latency in seconds
    """
    return percentile(latencies, 0.95)


def latency_p99(latencies: List[float]) -> float:
    """Compute 99th percentile latency.

    Args:
        latencies: List of latency values in seconds

    Returns:
        99th percentile latency in seconds
    """
    return percentile(latencies, 0.99)


def latency_stats(latencies: List[float]) -> dict:
    """Compute comprehensive latency statistics.

    Args:
        latencies: List of latency values in seconds

    Returns:
        Dictionary with min, max, mean, median, p95, p99

    Example:
        >>> latencies = [1.2, 1.5, 1.8, 2.1, 3.5]
        >>> stats = latency_stats(latencies)
        >>> stats["p50"]
        1.8
    """
    if not latencies:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "count": 0
        }

    return {
        "min": min(latencies),
        "max": max(latencies),
        "mean": statistics.mean(latencies),
        "p50": latency_p50(latencies),
        "p95": latency_p95(latencies),
        "p99": latency_p99(latencies),
        "count": len(latencies)
    }
