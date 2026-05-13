"""Tests for LLM providers (Anthropic, OpenAI, Bedrock).

Common contract tests are parametrized across all three providers so that any
behavioural drift between them surfaces immediately.
"""

import json
from unittest.mock import MagicMock, patch

import anthropic
import openai
import pytest
from botocore.exceptions import ClientError

from rag_pipeline.llm_providers import (
    AnthropicProvider,
    BaseLLMProvider,
    BedrockProvider,
    LLMProviderFactory,
    OpenAIProvider,
)


# ---------------------------------------------------------------------------
# BaseLLMProvider
# ---------------------------------------------------------------------------

def test_base_llm_provider_is_abstract():
    """BaseLLMProvider should not be instantiable directly."""
    with pytest.raises(TypeError):
        BaseLLMProvider()  # type: ignore


# ---------------------------------------------------------------------------
# Provider construction helpers
# ---------------------------------------------------------------------------

def build_anthropic():
    return AnthropicProvider(model="claude-sonnet-4-5", api_key="test-key")


def build_openai():
    return OpenAIProvider(model="gpt-4", api_key="test-key")


def build_bedrock():
    # boto3 client is created in __init__; patch botocore Session lookups.
    with patch("rag_pipeline.llm_providers.bedrock.boto3.client") as mock_client:
        mock_client.return_value = MagicMock()
        return BedrockProvider(model="anthropic.claude-3-sonnet-20240229-v1:0", region="us-east-1")


# ---------------------------------------------------------------------------
# AnthropicProvider — initialization
# ---------------------------------------------------------------------------

def test_anthropic_accepts_api_key():
    provider = AnthropicProvider(model="claude-sonnet-4-5", api_key="test-key")
    assert provider.provider_name == "Anthropic claude-sonnet-4-5"
    assert provider.model == "claude-sonnet-4-5"


def test_anthropic_reads_env_var():
    with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "env-key"}):
        provider = AnthropicProvider(model="claude-opus-4-7")
        assert provider._api_key == "env-key"


def test_anthropic_raises_when_no_api_key():
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="API key not provided"):
            AnthropicProvider(model="claude-sonnet-4-5", api_key=None)


# ---------------------------------------------------------------------------
# OpenAIProvider — initialization
# ---------------------------------------------------------------------------

def test_openai_accepts_api_key():
    provider = OpenAIProvider(model="gpt-4", api_key="test-key")
    assert provider.provider_name == "OpenAI gpt-4"
    assert provider.model == "gpt-4"


def test_openai_reads_env_var():
    with patch.dict("os.environ", {"OPENAI_API_KEY": "env-key"}):
        provider = OpenAIProvider(model="gpt-3.5-turbo")
        assert provider._api_key == "env-key"


def test_openai_raises_when_no_api_key():
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="API key not provided"):
            OpenAIProvider(model="gpt-4", api_key=None)


# ---------------------------------------------------------------------------
# BedrockProvider — initialization
# ---------------------------------------------------------------------------

def test_bedrock_uses_provided_region():
    with patch("rag_pipeline.llm_providers.bedrock.boto3.client") as mock_client:
        BedrockProvider(model="anthropic.claude-3-sonnet-20240229-v1:0", region="us-west-2")
        _, kwargs = mock_client.call_args
        assert kwargs["region_name"] == "us-west-2"


def test_bedrock_provider_name_includes_model():
    with patch("rag_pipeline.llm_providers.bedrock.boto3.client"):
        provider = BedrockProvider(model="anthropic.claude-3-opus-20240229-v1:0")
        assert "anthropic.claude-3-opus-20240229-v1:0" in provider.provider_name


# ---------------------------------------------------------------------------
# Common contract: validation
# ---------------------------------------------------------------------------

@pytest.fixture(params=[build_anthropic, build_openai, build_bedrock], ids=["anthropic", "openai", "bedrock"])
def any_provider(request):
    return request.param()


def test_generate_rejects_empty_prompt(any_provider):
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        any_provider.generate("", max_tokens=100)


def test_generate_rejects_whitespace_prompt(any_provider):
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        any_provider.generate("   \t\n", max_tokens=100)


def test_generate_rejects_zero_max_tokens(any_provider):
    with pytest.raises(ValueError, match="max_tokens must be positive"):
        any_provider.generate("test", max_tokens=0)


def test_generate_rejects_negative_max_tokens(any_provider):
    with pytest.raises(ValueError, match="max_tokens must be positive"):
        any_provider.generate("test", max_tokens=-1)


# ---------------------------------------------------------------------------
# AnthropicProvider — generate() behaviour
# ---------------------------------------------------------------------------

def test_anthropic_generate_returns_text():
    mock_client = MagicMock()
    mock_message = MagicMock()
    mock_message.content = [MagicMock(text="Generated answer")]
    mock_client.messages.create.return_value = mock_message

    provider = build_anthropic()
    provider._client = mock_client

    assert provider.generate("test", max_tokens=512) == "Generated answer"

    _, kwargs = mock_client.messages.create.call_args
    assert kwargs["model"] == "claude-sonnet-4-5"
    assert kwargs["max_tokens"] == 512
    assert kwargs["messages"][0]["content"] == "test"


def test_anthropic_generate_raises_on_empty_response():
    mock_client = MagicMock()
    mock_message = MagicMock()
    mock_message.content = []
    mock_client.messages.create.return_value = mock_message

    provider = build_anthropic()
    provider._client = mock_client

    with pytest.raises(RuntimeError, match="empty content"):
        provider.generate("test")


def test_anthropic_generate_wraps_connection_error():
    """Typed APIConnectionError → ConnectionError."""
    mock_client = MagicMock()
    request = MagicMock()
    mock_client.messages.create.side_effect = anthropic.APIConnectionError(request=request)

    provider = build_anthropic()
    provider._client = mock_client

    with pytest.raises(ConnectionError, match="Failed to reach Anthropic API"):
        provider.generate("test")


def test_anthropic_generate_wraps_api_error():
    """APIError (non-connection) → RuntimeError."""
    mock_client = MagicMock()
    request = MagicMock()
    mock_client.messages.create.side_effect = anthropic.APIError(
        message="rate limit", request=request, body=None
    )

    provider = build_anthropic()
    provider._client = mock_client

    with pytest.raises(RuntimeError, match="Anthropic API error"):
        provider.generate("test")


# ---------------------------------------------------------------------------
# OpenAIProvider — generate() behaviour
# ---------------------------------------------------------------------------

def test_openai_generate_returns_text():
    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "GPT response"
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_client.chat.completions.create.return_value = mock_response

    provider = build_openai()
    provider._client = mock_client

    assert provider.generate("test", max_tokens=256) == "GPT response"

    _, kwargs = mock_client.chat.completions.create.call_args
    assert kwargs["model"] == "gpt-4"
    assert kwargs["max_tokens"] == 256


def test_openai_generate_raises_on_empty_choices():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = []
    mock_client.chat.completions.create.return_value = mock_response

    provider = build_openai()
    provider._client = mock_client

    with pytest.raises(RuntimeError, match="empty choices"):
        provider.generate("test")


def test_openai_generate_raises_on_empty_content():
    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = ""
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_client.chat.completions.create.return_value = mock_response

    provider = build_openai()
    provider._client = mock_client

    with pytest.raises(RuntimeError, match="empty content"):
        provider.generate("test")


def test_openai_generate_wraps_connection_error():
    mock_client = MagicMock()
    request = MagicMock()
    mock_client.chat.completions.create.side_effect = openai.APIConnectionError(request=request)

    provider = build_openai()
    provider._client = mock_client

    with pytest.raises(ConnectionError, match="Failed to reach OpenAI API"):
        provider.generate("test")


# ---------------------------------------------------------------------------
# BedrockProvider — generate() behaviour
# ---------------------------------------------------------------------------

def _bedrock_response(text: str):
    body = json.dumps({"content": [{"text": text}]}).encode()
    return {"body": MagicMock(read=lambda: body)}


def test_bedrock_generate_returns_text():
    with patch("rag_pipeline.llm_providers.bedrock.boto3.client") as mock_boto_client:
        mock_client = MagicMock()
        mock_boto_client.return_value = mock_client
        mock_client.invoke_model.return_value = _bedrock_response("Bedrock answer")

        provider = BedrockProvider(model="anthropic.claude-3-sonnet-20240229-v1:0")

        assert provider.generate("test") == "Bedrock answer"


def test_bedrock_generate_raises_on_empty_content():
    with patch("rag_pipeline.llm_providers.bedrock.boto3.client") as mock_boto_client:
        mock_client = MagicMock()
        mock_boto_client.return_value = mock_client
        body = json.dumps({"content": []}).encode()
        mock_client.invoke_model.return_value = {"body": MagicMock(read=lambda: body)}

        provider = BedrockProvider(model="anthropic.claude-3-sonnet-20240229-v1:0")

        with pytest.raises(RuntimeError, match="empty content"):
            provider.generate("test")


def test_bedrock_generate_wraps_networking_error_as_connection_error():
    with patch("rag_pipeline.llm_providers.bedrock.boto3.client") as mock_boto_client:
        mock_client = MagicMock()
        mock_boto_client.return_value = mock_client
        mock_client.invoke_model.side_effect = ClientError(
            error_response={"Error": {"Code": "NetworkingError", "Message": "No route"}},
            operation_name="InvokeModel",
        )

        provider = BedrockProvider(model="anthropic.claude-3-sonnet-20240229-v1:0")

        with pytest.raises(ConnectionError, match="Failed to reach Bedrock API"):
            provider.generate("test")


def test_bedrock_generate_wraps_other_client_errors_as_runtime_error():
    with patch("rag_pipeline.llm_providers.bedrock.boto3.client") as mock_boto_client:
        mock_client = MagicMock()
        mock_boto_client.return_value = mock_client
        mock_client.invoke_model.side_effect = ClientError(
            error_response={"Error": {"Code": "ValidationException", "Message": "Bad model id"}},
            operation_name="InvokeModel",
        )

        provider = BedrockProvider(model="anthropic.claude-3-sonnet-20240229-v1:0")

        with pytest.raises(RuntimeError, match="Bedrock API error"):
            provider.generate("test")


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

async def test_anthropic_stream_yields_chunks():
    mock_client = MagicMock()
    mock_stream = MagicMock()
    mock_stream.text_stream = ["Hello", " ", "world"]
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=None)
    mock_client.messages.stream.return_value = mock_stream

    provider = build_anthropic()
    provider._client = mock_client

    chunks = [c async for c in provider.stream("test prompt")]
    assert chunks == ["Hello", " ", "world"]


async def test_openai_stream_yields_chunks():
    mock_client = MagicMock()

    def make_chunk(text: str | None):
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = text
        return chunk

    # Mix of text chunks and a "no content" chunk that should be skipped.
    mock_client.chat.completions.create.return_value = iter([
        make_chunk("Hello"),
        make_chunk(None),  # delta with no content — skipped
        make_chunk(" world"),
    ])

    provider = build_openai()
    provider._client = mock_client

    chunks = [c async for c in provider.stream("test")]
    assert chunks == ["Hello", " world"]


async def test_bedrock_stream_yields_text_deltas():
    with patch("rag_pipeline.llm_providers.bedrock.boto3.client") as mock_boto_client:
        mock_client = MagicMock()
        mock_boto_client.return_value = mock_client

        # Build mock event stream with content_block_delta events
        def event(text):
            payload = json.dumps(
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}
            ).encode()
            return {"chunk": {"bytes": payload}}

        mock_client.invoke_model_with_response_stream.return_value = {
            "body": iter([event("Hello"), event(" "), event("world")])
        }

        provider = BedrockProvider(model="anthropic.claude-3-sonnet-20240229-v1:0")

        chunks = [c async for c in provider.stream("test")]
        assert chunks == ["Hello", " ", "world"]


# ---------------------------------------------------------------------------
# LLMProviderFactory
# ---------------------------------------------------------------------------

def test_factory_creates_anthropic_provider():
    settings = MagicMock()
    settings.llm_provider = "anthropic"
    settings.llm_model = "claude-sonnet-4-5"
    settings.anthropic_api_key = "test-key"

    provider = LLMProviderFactory.create(settings)

    assert isinstance(provider, AnthropicProvider)
    assert provider.model == "claude-sonnet-4-5"


def test_factory_creates_openai_provider():
    settings = MagicMock()
    settings.llm_provider = "openai"
    settings.llm_model = "gpt-4"
    settings.openai_api_key = "test-key"

    provider = LLMProviderFactory.create(settings)

    assert isinstance(provider, OpenAIProvider)
    assert provider.model == "gpt-4"


def test_factory_creates_bedrock_provider():
    settings = MagicMock()
    settings.llm_provider = "bedrock"
    settings.llm_model = "anthropic.claude-3-sonnet-20240229-v1:0"
    settings.aws_region = "us-east-1"

    with patch("rag_pipeline.llm_providers.bedrock.boto3.client"):
        provider = LLMProviderFactory.create(settings)

    assert isinstance(provider, BedrockProvider)


def test_factory_rejects_unknown_provider():
    settings = MagicMock()
    settings.llm_provider = "huggingface"

    with pytest.raises(ValueError, match="Unknown LLM provider"):
        LLMProviderFactory.create(settings)
