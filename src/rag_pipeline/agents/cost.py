"""LLM token pricing and cost calculation for agents.

Pricing is per 1M tokens (input / output), sourced from provider documentation.
Update prices when providers change them; do not mirror these values to other
modules — this is the single source of truth for agent cost accounting.
"""

from __future__ import annotations


# USD per 1M tokens, by model identifier.
PRICING: dict[str, dict[str, float]] = {
    # Anthropic
    "claude-sonnet-4-5": {"input": 3.0, "output": 15.0},
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0},
    "claude-opus-4-7": {"input": 15.0, "output": 75.0},
    "claude-haiku-4-5": {"input": 0.80, "output": 4.0},

    # OpenAI
    "gpt-4": {"input": 30.0, "output": 60.0},
    "gpt-4-turbo": {"input": 10.0, "output": 30.0},
    "gpt-4o": {"input": 2.50, "output": 10.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},

    # AWS Bedrock (Anthropic Claude on Bedrock — same prices as Anthropic direct)
    "anthropic.claude-3-sonnet-20240229-v1:0": {"input": 3.0, "output": 15.0},
    "anthropic.claude-3-opus-20240229-v1:0": {"input": 15.0, "output": 75.0},
    "anthropic.claude-3-haiku-20240307-v1:0": {"input": 0.25, "output": 1.25},
}


def compute_cost(tokens_input: int, tokens_output: int, model: str) -> float:
    """Compute USD cost from token counts and model.

    Args:
        tokens_input: Number of input (prompt) tokens.
        tokens_output: Number of output (completion) tokens.
        model: Model identifier (must be in PRICING).

    Returns:
        Total cost in USD.

    Raises:
        KeyError: If the model is not in the pricing table. Better to fail
            loudly than silently undercount costs in a comparison study.
    """
    if model not in PRICING:
        raise KeyError(
            f"Model '{model}' not in pricing table. "
            f"Add it to PRICING in agents/cost.py to enable cost tracking."
        )
    prices = PRICING[model]
    return (tokens_input / 1_000_000) * prices["input"] + (
        tokens_output / 1_000_000
    ) * prices["output"]
