"""Tests for embedding providers — provider_name, dimensions, embed behaviour.

All tests mock the underlying client (OpenAI SDK, boto3, SentenceTransformer)
so no real API keys or model downloads are required.
"""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from rag_pipeline.embedding_providers.local_provider import LocalProvider
from rag_pipeline.embedding_providers.openai_provider import OpenAIProvider
from rag_pipeline.embedding_providers.bedrock_provider import BedrockProvider


# ---------------------------------------------------------------------------
# LocalProvider
# ---------------------------------------------------------------------------

@pytest.fixture
def local_provider():
    with patch("rag_pipeline.embedding_providers.local_provider.SentenceTransformer") as mock_st:
        mock_st.return_value.encode.return_value = np.array([[0.1] * 384, [0.2] * 384])
        provider = LocalProvider(model_name="all-MiniLM-L6-v2", expected_dimensions=384)
        yield provider, mock_st.return_value


def test_local_provider_name(local_provider):
    provider, _ = local_provider
    assert provider.provider_name == "Local all-MiniLM-L6-v2"


def test_local_provider_dimensions(local_provider):
    provider, _ = local_provider
    assert provider.dimensions == 384


def test_local_embed_returns_one_vector_per_text(local_provider):
    provider, _ = local_provider
    result = provider.embed(["hello", "world"])
    assert len(result) == 2


def test_local_embed_vector_length_matches_dimensions(local_provider):
    provider, _ = local_provider
    result = provider.embed(["hello", "world"])
    assert all(len(v) == 384 for v in result)


def test_local_embed_raises_on_empty_input(local_provider):
    provider, _ = local_provider
    with pytest.raises(ValueError):
        provider.embed([])


def test_local_embed_passes_texts_to_model(local_provider):
    provider, mock_model = local_provider
    provider.embed(["hello", "world"])
    mock_model.encode.assert_called_once_with(["hello", "world"])


# ---------------------------------------------------------------------------
# OpenAIProvider
# ---------------------------------------------------------------------------

@pytest.fixture
def openai_provider():
    mock_response = MagicMock()
    mock_response.data = [
        MagicMock(embedding=[0.1] * 1536),
        MagicMock(embedding=[0.2] * 1536),
    ]
    with patch("rag_pipeline.embedding_providers.openai_provider.settings") as mock_settings:
        mock_settings.openai_api_key = "sk-test-key"
        with patch("rag_pipeline.embedding_providers.openai_provider.OpenAI") as mock_openai:
            mock_openai.return_value.embeddings.create.return_value = mock_response
            provider = OpenAIProvider(
                model="text-embedding-3-small",
                expected_dimensions=1536,
            )
            yield provider, mock_openai.return_value


def test_openai_provider_name(openai_provider):
    provider, _ = openai_provider
    assert provider.provider_name == "OpenAI text-embedding-3-small"


def test_openai_provider_dimensions(openai_provider):
    provider, _ = openai_provider
    assert provider.dimensions == 1536


def test_openai_embed_returns_one_vector_per_text(openai_provider):
    provider, _ = openai_provider
    result = provider.embed(["hello", "world"])
    assert len(result) == 2


def test_openai_embed_vector_length_matches_dimensions(openai_provider):
    provider, _ = openai_provider
    result = provider.embed(["hello", "world"])
    assert all(len(v) == 1536 for v in result)


def test_openai_embed_raises_on_empty_input(openai_provider):
    provider, _ = openai_provider
    with pytest.raises(ValueError):
        provider.embed([])


def test_openai_embed_passes_correct_model(openai_provider):
    provider, mock_client = openai_provider
    provider.embed(["hello"])
    call_kwargs = mock_client.embeddings.create.call_args[1]
    assert call_kwargs["model"] == "text-embedding-3-small"


def test_openai_provider_raises_without_api_key():
    with patch("rag_pipeline.embedding_providers.openai_provider.settings") as mock_settings:
        mock_settings.openai_api_key = None
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            OpenAIProvider(model="text-embedding-3-small", expected_dimensions=1536)


# ---------------------------------------------------------------------------
# BedrockProvider
# ---------------------------------------------------------------------------

def _make_bedrock_response(vector: list[float]) -> dict:
    body_mock = MagicMock()
    body_mock.read.return_value = json.dumps({"embedding": vector}).encode()
    return {"body": body_mock}


@pytest.fixture
def bedrock_provider():
    with patch("rag_pipeline.embedding_providers.bedrock_provider.boto3") as mock_boto:
        mock_client = MagicMock()
        mock_boto.client.return_value = mock_client
        mock_client.invoke_model.return_value = _make_bedrock_response([0.1] * 1024)
        provider = BedrockProvider(
            model_id="amazon.titan-embed-text-v1",
            expected_dimensions=1024,
        )
        yield provider, mock_client


def test_bedrock_provider_name(bedrock_provider):
    provider, _ = bedrock_provider
    assert provider.provider_name == "Bedrock amazon.titan-embed-text-v1"


def test_bedrock_provider_dimensions(bedrock_provider):
    provider, _ = bedrock_provider
    assert provider.dimensions == 1024


def test_bedrock_embed_returns_one_vector_per_text(bedrock_provider):
    provider, mock_client = bedrock_provider
    mock_client.invoke_model.side_effect = [
        _make_bedrock_response([0.1] * 1024),
        _make_bedrock_response([0.2] * 1024),
    ]
    result = provider.embed(["hello", "world"])
    assert len(result) == 2


def test_bedrock_embed_vector_length_matches_dimensions(bedrock_provider):
    provider, _ = bedrock_provider
    result = provider.embed(["hello"])
    assert len(result[0]) == 1024


def test_bedrock_embed_raises_on_empty_input(bedrock_provider):
    provider, _ = bedrock_provider
    with pytest.raises(ValueError):
        provider.embed([])


def test_bedrock_embed_calls_api_once_per_text(bedrock_provider):
    """Titan doesn't support batching — one invoke_model call per text."""
    provider, mock_client = bedrock_provider
    mock_client.invoke_model.side_effect = [
        _make_bedrock_response([0.1] * 1024),
        _make_bedrock_response([0.2] * 1024),
        _make_bedrock_response([0.3] * 1024),
    ]
    provider.embed(["a", "b", "c"])
    assert mock_client.invoke_model.call_count == 3


def test_bedrock_embed_sends_correct_model_id(bedrock_provider):
    provider, mock_client = bedrock_provider
    provider.embed(["hello"])
    call_kwargs = mock_client.invoke_model.call_args[1]
    assert call_kwargs["modelId"] == "amazon.titan-embed-text-v1"
