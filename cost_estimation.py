"""Cost estimation for embedding API calls.

Provides pre-flight cost estimates before calling external embedding providers.
Helps catch unexpectedly large token usage before incurring charges.
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Approximate tokens per character ratio (conservative estimate)
# OpenAI's tokenizer averages ~4 chars per token for English text
CHARS_PER_TOKEN = 4

# Pricing per 1M tokens (USD) - update as providers change pricing
PRICING = {
    "openai-small": 0.02,  # text-embedding-3-small
    "openai-large": 0.13,  # text-embedding-3-large
    "bedrock-titan": 0.10,  # amazon.titan-embed-text-v1
    "bedrock-cohere": 0.10,  # cohere.embed-english-v3
    "local": 0.0,
}


@dataclass
class CostEstimate:
    """Estimated cost for an embedding operation."""

    num_texts: int
    total_chars: int
    estimated_tokens: int
    estimated_cost_usd: float
    provider_key: str


def estimate_tokens(texts: list[str]) -> int:
    """Estimate token count from text character count.

    Args:
        texts: List of text chunks to embed.

    Returns:
        Estimated token count (conservative upper bound).
    """
    total_chars = sum(len(text) for text in texts)
    return total_chars // CHARS_PER_TOKEN


def get_provider_key(provider_name: str) -> str:
    """Map provider name to pricing key.

    Args:
        provider_name: Provider name from provider.provider_name
            (e.g., "OpenAI text-embedding-3-small", "Local all-MiniLM-L6-v2")

    Returns:
        Pricing key for PRICING dict, defaults to "local" if unknown.
    """
    name_lower = provider_name.lower()
    if "openai" in name_lower:
        if "large" in name_lower:
            return "openai-large"
        return "openai-small"
    elif "bedrock" in name_lower or "titan" in name_lower:
        if "cohere" in name_lower:
            return "bedrock-cohere"
        return "bedrock-titan"
    return "local"


def estimate_cost(texts: list[str], provider_name: str) -> CostEstimate:
    """Estimate cost for embedding a list of texts.

    Args:
        texts: List of text chunks to embed.
        provider_name: Provider identifier from provider.provider_name.

    Returns:
        CostEstimate with token count and USD cost.
    """
    total_chars = sum(len(text) for text in texts)
    estimated_tokens = estimate_tokens(texts)
    provider_key = get_provider_key(provider_name)
    price_per_million = PRICING.get(provider_key, 0.0)
    estimated_cost_usd = (estimated_tokens / 1_000_000) * price_per_million

    return CostEstimate(
        num_texts=len(texts),
        total_chars=total_chars,
        estimated_tokens=estimated_tokens,
        estimated_cost_usd=estimated_cost_usd,
        provider_key=provider_key,
    )


def log_cost_estimate(texts: list[str], provider_name: str, operation: str = "embedding") -> None:
    """Log cost estimate before calling embedding API.

    Args:
        texts: List of text chunks to embed.
        provider_name: Provider identifier from provider.provider_name.
        operation: Description of the operation (e.g., "chunk embedding", "semantic chunking").
    """
    estimate = estimate_cost(texts, provider_name)

    if estimate.provider_key == "local":
        logger.info(
            f"{operation}: {estimate.num_texts} texts, ~{estimate.estimated_tokens:,} tokens "
            f"(local provider, $0 cost)"
        )
    else:
        logger.info(
            f"{operation}: {estimate.num_texts} texts, ~{estimate.estimated_tokens:,} tokens, "
            f"estimated cost: ${estimate.estimated_cost_usd:.4f} ({estimate.provider_key})"
        )

        # Warn about large costs
        if estimate.estimated_cost_usd > 1.0:
            logger.warning(
                f"High estimated cost: ${estimate.estimated_cost_usd:.2f} for {estimate.num_texts} texts. "
                f"Consider using a local provider or smaller chunks."
            )
