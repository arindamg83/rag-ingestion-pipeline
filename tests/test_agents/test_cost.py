"""Tests for agents.cost — LLM cost calculation."""

import pytest

from rag_pipeline.agents.cost import PRICING, compute_cost


def test_compute_cost_sonnet():
    """Sanity check: 1M input + 1M output on Sonnet should equal input+output prices."""
    cost = compute_cost(1_000_000, 1_000_000, "claude-sonnet-4-5")
    expected = PRICING["claude-sonnet-4-5"]["input"] + PRICING["claude-sonnet-4-5"]["output"]
    assert cost == pytest.approx(expected)


def test_compute_cost_scales_linearly():
    """Halving tokens should halve cost."""
    full = compute_cost(1_000_000, 500_000, "gpt-4o-mini")
    half = compute_cost(500_000, 250_000, "gpt-4o-mini")
    assert half == pytest.approx(full / 2)


def test_compute_cost_separates_input_output_pricing():
    """Input and output prices are independent; swapping should change the total."""
    a = compute_cost(1000, 100, "claude-sonnet-4-5")  # mostly input
    b = compute_cost(100, 1000, "claude-sonnet-4-5")  # mostly output
    assert a != b
    # Output is more expensive on Sonnet, so the output-heavy call costs more.
    assert b > a


def test_compute_cost_zero_tokens_is_zero():
    assert compute_cost(0, 0, "claude-sonnet-4-5") == 0.0


def test_compute_cost_unknown_model_raises():
    """Unknown models must raise — silently undercounting would corrupt the
    comparison study."""
    with pytest.raises(KeyError, match="not in pricing table"):
        compute_cost(100, 100, "made-up-model-9000")


def test_pricing_covers_all_providers():
    """PRICING must include at least one model from each provider we support."""
    assert any(m.startswith("claude") for m in PRICING)  # Anthropic direct
    assert any(m.startswith("gpt") for m in PRICING)  # OpenAI
    assert any(m.startswith("anthropic.claude") for m in PRICING)  # Bedrock
