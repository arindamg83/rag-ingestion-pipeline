"""Cost calculation from token usage.

Pricing data sourced from provider documentation (as of May 2026).
"""

# Pricing per 1M tokens (input / output)
PRICING = {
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

    # AWS Bedrock (Anthropic Claude on Bedrock)
    "anthropic.claude-3-sonnet-20240229-v1:0": {"input": 3.0, "output": 15.0},
    "anthropic.claude-3-opus-20240229-v1:0": {"input": 15.0, "output": 75.0},
    "anthropic.claude-3-haiku-20240307-v1:0": {"input": 0.25, "output": 1.25},
}


def compute_cost(tokens_input: int, tokens_output: int, model: str) -> float:
    """Compute USD cost from token counts.

    Args:
        tokens_input: Number of input tokens
        tokens_output: Number of output tokens
        model: Model identifier

    Returns:
        Total cost in USD

    Raises:
        ValueError: If model not found in pricing table
    """
    if model not in PRICING:
        raise ValueError(
            f"Model '{model}' not found in pricing table. "
            f"Available models: {list(PRICING.keys())}"
        )

    pricing = PRICING[model]
    cost_input = (tokens_input / 1_000_000) * pricing["input"]
    cost_output = (tokens_output / 1_000_000) * pricing["output"]
    return cost_input + cost_output


def compute_cost_per_correct_answer(
    total_cost: float,
    task_success_rate: float
) -> float:
    """Compute cost per correct answer (cost efficiency metric).

    Args:
        total_cost: Total USD cost across all queries
        task_success_rate: Fraction of queries with correct answers (0.0-1.0)

    Returns:
        Cost per correct answer in USD

    Raises:
        ValueError: If task_success_rate is 0 (division by zero)
    """
    if task_success_rate <= 0:
        raise ValueError(
            f"task_success_rate must be positive, got {task_success_rate}"
        )

    return total_cost / task_success_rate
