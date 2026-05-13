"""Tests for the embedding_costs module (renamed from cost_estimation during the src/ refactor)."""

from rag_pipeline.embedding_costs import (
    estimate_cost,
    estimate_tokens,
    get_provider_key,
    log_cost_estimate,
)


def test_estimate_tokens_empty_list():
    assert estimate_tokens([]) == 0


def test_estimate_tokens_single_text():
    # "hello world" = 11 chars, ~2-3 tokens
    tokens = estimate_tokens(["hello world"])
    assert tokens == 2  # 11 // 4 = 2 (conservative)


def test_estimate_tokens_multiple_texts():
    # Total: 400 chars = ~100 tokens
    texts = ["a" * 100, "b" * 100, "c" * 200]
    assert estimate_tokens(texts) == 100


def test_get_provider_key_openai_small():
    assert get_provider_key("OpenAI text-embedding-3-small") == "openai-small"


def test_get_provider_key_openai_large():
    assert get_provider_key("OpenAI text-embedding-3-large") == "openai-large"


def test_get_provider_key_bedrock_titan():
    assert get_provider_key("Bedrock amazon.titan-embed-text-v1") == "bedrock-titan"


def test_get_provider_key_bedrock_cohere():
    assert get_provider_key("Bedrock cohere.embed-english-v3") == "bedrock-cohere"


def test_get_provider_key_local():
    assert get_provider_key("Local all-MiniLM-L6-v2") == "local"


def test_get_provider_key_unknown():
    assert get_provider_key("UnknownProvider") == "local"


def test_estimate_cost_local_provider():
    texts = ["hello world" * 100]  # ~1100 chars
    estimate = estimate_cost(texts, "Local all-MiniLM-L6-v2")
    assert estimate.num_texts == 1
    assert estimate.estimated_tokens == 275  # 1100 // 4
    assert estimate.estimated_cost_usd == 0.0
    assert estimate.provider_key == "local"


def test_estimate_cost_openai_small():
    # 1M chars = 250k tokens = $0.02 * 0.25 = $0.005
    texts = ["a" * 1_000_000]
    estimate = estimate_cost(texts, "OpenAI text-embedding-3-small")
    assert estimate.num_texts == 1
    assert estimate.estimated_tokens == 250_000
    assert estimate.estimated_cost_usd == 0.005
    assert estimate.provider_key == "openai-small"


def test_estimate_cost_openai_large():
    # 1M chars = 250k tokens = $0.13 * 0.25 = $0.0325
    texts = ["a" * 1_000_000]
    estimate = estimate_cost(texts, "OpenAI text-embedding-3-large")
    assert estimate.num_texts == 1
    assert estimate.estimated_tokens == 250_000
    assert estimate.estimated_cost_usd == 0.0325
    assert estimate.provider_key == "openai-large"


def test_log_cost_estimate_local(caplog):
    import logging

    caplog.set_level(logging.INFO)
    texts = ["hello world"]
    log_cost_estimate(texts, "Local all-MiniLM-L6-v2")
    assert "local provider, $0 cost" in caplog.text


def test_log_cost_estimate_openai(caplog):
    import logging

    caplog.set_level(logging.INFO)
    texts = ["hello world"]
    log_cost_estimate(texts, "OpenAI text-embedding-3-small")
    assert "estimated cost:" in caplog.text
    assert "openai-small" in caplog.text


def test_log_cost_estimate_warns_on_high_cost(caplog):
    import logging

    caplog.set_level(logging.WARNING)
    # 1B chars = 250M tokens = $5 for OpenAI small (exceeds $1 threshold)
    texts = ["a" * 1_000_000_000]
    log_cost_estimate(texts, "OpenAI text-embedding-3-small")
    assert "High estimated cost" in caplog.text
