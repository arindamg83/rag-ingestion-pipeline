"""Tests for config.py — Settings validation, defaults, and index derivation."""

import pytest
from pydantic import ValidationError

from rag_pipeline.config import Settings


_ENV_VARS = [
    "EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "CHUNKER",
    "OPENSEARCH_URL", "OPENSEARCH_INDEX",
    "QUEUE_TYPE", "SQS_QUEUE_URL",
    "OPENAI_API_KEY", "AWS_REGION",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Remove all pipeline env vars so tests are not affected by the shell environment."""
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def make(**kwargs) -> Settings:
    """Create a Settings instance bypassing .env file."""
    return Settings(_env_file=None, **kwargs)


# --- Defaults ---

def test_default_embedding_provider():
    assert make().embedding_provider == "local"


def test_default_embedding_model():
    assert make().embedding_model == "all-MiniLM-L6-v2"


def test_default_chunker():
    assert make().chunker == "recursive"


def test_default_queue_type():
    assert make().queue_type == "local"


def test_default_opensearch_url():
    assert make().opensearch_url == "http://localhost:9200"


# --- Validation ---

def test_invalid_embedding_provider_raises():
    with pytest.raises(ValidationError):
        make(embedding_provider="anthropic")


def test_invalid_chunker_raises():
    with pytest.raises(ValidationError):
        make(chunker="magic")


def test_invalid_queue_type_raises():
    with pytest.raises(ValidationError):
        make(queue_type="rabbitmq")


def test_unknown_model_without_explicit_index_raises():
    with pytest.raises(ValidationError, match="Unknown embedding model"):
        make(embedding_provider="local", embedding_model="unknown-model-xyz")


# --- OpenSearch index derivation ---

def test_index_derived_local_minilm():
    s = make(embedding_provider="local", embedding_model="all-MiniLM-L6-v2")
    assert s.opensearch_index == "embeddings-all-minilm-l6-v2-384"


def test_index_derived_local_mpnet():
    s = make(embedding_provider="local", embedding_model="all-mpnet-base-v2")
    assert s.opensearch_index == "embeddings-all-mpnet-base-v2-768"


def test_index_derived_local_bge():
    s = make(embedding_provider="local", embedding_model="BAAI/bge-large-en-v1.5")
    assert s.opensearch_index == "embeddings-baai-bge-large-en-v1-5-1024"


def test_index_derived_openai_small():
    s = make(embedding_provider="openai", embedding_model="text-embedding-3-small")
    assert s.opensearch_index == "embeddings-text-embedding-3-small-1536"


def test_index_derived_openai_large():
    s = make(embedding_provider="openai", embedding_model="text-embedding-3-large")
    assert s.opensearch_index == "embeddings-text-embedding-3-large-3072"


def test_index_derived_bedrock_titan():
    s = make(embedding_provider="bedrock", embedding_model="amazon.titan-embed-text-v1")
    assert s.opensearch_index == "embeddings-amazon-titan-embed-text-v1-1024"


def test_index_derived_bedrock_cohere():
    s = make(embedding_provider="bedrock", embedding_model="cohere.embed-english-v3")
    assert s.opensearch_index == "embeddings-cohere-embed-english-v3-1024"


def test_explicit_index_overrides_derivation():
    s = make(
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        opensearch_index="my-custom-index",
    )
    assert s.opensearch_index == "my-custom-index"


def test_unknown_model_allowed_when_index_explicit():
    """Unknown model is fine if the user sets OPENSEARCH_INDEX explicitly."""
    s = make(embedding_model="my-internal-model", opensearch_index="embeddings-custom")
    assert s.opensearch_index == "embeddings-custom"


def test_explicit_index_logs_warning(caplog):
    """Explicitly setting OPENSEARCH_INDEX must emit a warning about potential vector space corruption."""
    import logging

    with caplog.at_level(logging.WARNING, logger="config"):
        make(
            embedding_provider="openai",
            embedding_model="text-embedding-3-small",
            opensearch_index="my-custom-index",
        )

    assert any(
        "my-custom-index" in record.message and "text-embedding-3-small" in record.message
        for record in caplog.records
    ), "Expected warning mentioning the explicit index and embedding model was not emitted"


def test_derived_index_does_not_log_warning(caplog):
    """Auto-derived OPENSEARCH_INDEX must NOT emit a warning."""
    import logging

    with caplog.at_level(logging.WARNING, logger="config"):
        make(embedding_provider="local", embedding_model="all-MiniLM-L6-v2")

    assert not any(
        "vector space corruption" in record.message for record in caplog.records
    ), "Unexpected warning emitted for auto-derived index"
