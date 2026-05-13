"""Tests for agents.latency — latency aggregation."""

import pytest

from rag_pipeline.agents.latency import percentile, summarise_latency


def test_percentile_p50_of_sorted_values():
    """p50 of 1..99 should be 50."""
    assert percentile(list(range(1, 100)), 0.50) == pytest.approx(50.0, abs=1.0)


def test_percentile_p95_above_p50():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] * 10
    assert percentile(values, 0.95) >= percentile(values, 0.50)


def test_percentile_p100_is_max():
    values = [1.0, 5.0, 3.0, 9.0, 2.0]
    assert percentile(values, 1.0) == 9.0


def test_percentile_empty_returns_zero():
    """No data → zero. Caller can detect via summarise_latency['count']."""
    assert percentile([], 0.50) == 0.0


def test_percentile_invalid_p_raises():
    with pytest.raises(ValueError, match="Percentile must be"):
        percentile([1.0, 2.0], 1.5)


def test_summarise_latency_typical_run():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    stats = summarise_latency(values)
    assert stats["count"] == 5
    assert stats["min"] == 1.0
    assert stats["max"] == 5.0
    assert stats["mean"] == pytest.approx(3.0)


def test_summarise_latency_empty():
    stats = summarise_latency([])
    assert stats["count"] == 0
    assert stats["min"] == 0.0
    assert stats["p95"] == 0.0
