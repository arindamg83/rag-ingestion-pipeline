"""Unit tests for the deterministic Tier 1 retrieval metrics."""
import pytest
from tests.evals._metrics import hit_rate_at_k, recall_at_k, mrr, context_precision


def test_hit_rate_at_k_basic():
    assert hit_rate_at_k(retrieved=["a", "b", "c"], gold={"b"}, k=3) == 1.0
    assert hit_rate_at_k(retrieved=["a", "b", "c"], gold={"d"}, k=3) == 0.0
    assert hit_rate_at_k(retrieved=["a", "b", "c"], gold={"c"}, k=2) == 0.0


def test_hit_rate_at_k_with_multiple_gold():
    # If ANY gold chunk appears in top-k, hit_rate is 1.0
    assert hit_rate_at_k(retrieved=["a", "b", "c"], gold={"b", "d"}, k=3) == 1.0


def test_recall_at_k_partial():
    assert recall_at_k(retrieved=["a", "b", "c"], gold={"a", "b"}, k=3) == 1.0
    assert recall_at_k(retrieved=["a", "b", "c"], gold={"a", "d"}, k=3) == 0.5
    assert recall_at_k(retrieved=["a", "b", "c"], gold={"d", "e"}, k=3) == 0.0


def test_recall_at_k_empty_gold_returns_zero():
    assert recall_at_k(retrieved=["a"], gold=set(), k=5) == 0.0


def test_mrr_uses_first_match_rank():
    assert mrr(retrieved=["a", "b", "c"], gold={"b"}) == 0.5
    assert mrr(retrieved=["a", "b", "c"], gold={"c"}) == pytest.approx(1/3)
    assert mrr(retrieved=["a", "b", "c"], gold={"d"}) == 0.0


def test_mrr_returns_zero_when_no_retrieval():
    assert mrr(retrieved=[], gold={"a"}) == 0.0


def test_context_precision_order_aware():
    score = context_precision(retrieved=["a", "b", "c"], gold={"a", "b"})
    assert 0.9 < score <= 1.0
    score2 = context_precision(retrieved=["x", "y", "a", "b"], gold={"a", "b"})
    assert score2 < score


def test_context_precision_no_hits_is_zero():
    assert context_precision(retrieved=["x", "y"], gold={"a"}) == 0.0


def test_context_precision_empty_retrieval_is_zero():
    assert context_precision(retrieved=[], gold={"a"}) == 0.0
