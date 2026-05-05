"""Tests for LLM providers."""

import pytest
from unittest.mock import MagicMock, patch

from llm_providers import AnthropicProvider, BaseLLMProvider


# ---------------------------------------------------------------------------
# BaseLLMProvider
# ---------------------------------------------------------------------------

def test_base_llm_provider_is_abstract():
    """BaseLLMProvider should not be instantiable directly."""
    with pytest.raises(TypeError):
        BaseLLMProvider()  # type: ignore


# ---------------------------------------------------------------------------
# AnthropicProvider - Initialization
# ---------------------------------------------------------------------------

def test_anthropic_provider_accepts_api_key():
    """AnthropicProvider should accept explicit API key."""
    provider = AnthropicProvider(model="claude-sonnet-4-5", api_key="test-key")
    assert provider.provider_name == "Anthropic claude-sonnet-4-5"
    assert provider.model == "claude-sonnet-4-5"


def test_anthropic_provider_reads_env_var():
    """AnthropicProvider should read API key from ANTHROPIC_API_KEY env var."""
    with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "env-key"}):
        provider = AnthropicProvider(model="claude-opus-4-7")
        assert provider._api_key == "env-key"


def test_anthropic_provider_raises_when_no_api_key():
    """AnthropicProvider should raise ValueError if no API key is provided."""
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="API key not provided"):
            AnthropicProvider(model="claude-sonnet-4-5", api_key=None)


# ---------------------------------------------------------------------------
# AnthropicProvider - generate()
# ---------------------------------------------------------------------------

def test_generate_returns_text_completion():
    """generate() should return text from Anthropic API."""
    mock_client = MagicMock()
    mock_message = MagicMock()
    mock_message.content = [MagicMock(text="This is the generated response.")]
    mock_client.messages.create.return_value = mock_message

    provider = AnthropicProvider(api_key="test-key")
    provider._client = mock_client

    result = provider.generate("What is RAG?", max_tokens=512)

    assert result == "This is the generated response."
    mock_client.messages.create.assert_called_once()
    call_kwargs = mock_client.messages.create.call_args[1]
    assert call_kwargs["model"] == "claude-sonnet-4-5"
    assert call_kwargs["max_tokens"] == 512
    assert call_kwargs["messages"][0]["content"] == "What is RAG?"


def test_generate_raises_on_empty_prompt():
    """generate() should raise ValueError if prompt is empty."""
    provider = AnthropicProvider(api_key="test-key")

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        provider.generate("", max_tokens=100)

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        provider.generate("   ", max_tokens=100)


def test_generate_raises_on_invalid_max_tokens():
    """generate() should raise ValueError if max_tokens is invalid."""
    provider = AnthropicProvider(api_key="test-key")

    with pytest.raises(ValueError, match="max_tokens must be positive"):
        provider.generate("test prompt", max_tokens=0)

    with pytest.raises(ValueError, match="max_tokens must be positive"):
        provider.generate("test prompt", max_tokens=-10)


def test_generate_raises_on_empty_api_response():
    """generate() should raise RuntimeError if API returns empty content."""
    mock_client = MagicMock()
    mock_message = MagicMock()
    mock_message.content = []  # Empty content
    mock_client.messages.create.return_value = mock_message

    provider = AnthropicProvider(api_key="test-key")
    provider._client = mock_client

    with pytest.raises(RuntimeError, match="empty content"):
        provider.generate("test prompt")


def test_generate_raises_connection_error_on_network_failure():
    """generate() should raise ConnectionError if API is unreachable."""
    mock_client = MagicMock()
    mock_client.messages.create.side_effect = Exception("Connection refused")

    provider = AnthropicProvider(api_key="test-key")
    provider._client = mock_client

    with pytest.raises(ConnectionError, match="Failed to reach Anthropic API"):
        provider.generate("test prompt")


def test_generate_raises_runtime_error_on_api_error():
    """generate() should raise RuntimeError on non-connection API errors."""
    mock_client = MagicMock()
    mock_client.messages.create.side_effect = Exception("Rate limit exceeded")

    provider = AnthropicProvider(api_key="test-key")
    provider._client = mock_client

    with pytest.raises(RuntimeError, match="Anthropic API error"):
        provider.generate("test prompt")


def test_generate_uses_custom_model():
    """generate() should use the model specified during initialization."""
    mock_client = MagicMock()
    mock_message = MagicMock()
    mock_message.content = [MagicMock(text="response")]
    mock_client.messages.create.return_value = mock_message

    provider = AnthropicProvider(model="claude-opus-4-7", api_key="test-key")
    provider._client = mock_client

    provider.generate("test")

    call_kwargs = mock_client.messages.create.call_args[1]
    assert call_kwargs["model"] == "claude-opus-4-7"


# ---------------------------------------------------------------------------
# AnthropicProvider - stream()
# ---------------------------------------------------------------------------

async def test_stream_yields_text_chunks():
    """stream() should yield text chunks from streaming API."""
    mock_client = MagicMock()

    # Mock the streaming context manager
    mock_stream = MagicMock()
    mock_stream.text_stream = ["Hello", " ", "world", "!"]
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=None)
    mock_client.messages.stream.return_value = mock_stream

    provider = AnthropicProvider(api_key="test-key")
    provider._client = mock_client

    chunks = []
    async for chunk in provider.stream("test prompt"):
        chunks.append(chunk)

    assert chunks == ["Hello", " ", "world", "!"]
    mock_client.messages.stream.assert_called_once()
