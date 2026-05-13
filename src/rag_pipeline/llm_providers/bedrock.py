"""AWS Bedrock LLM provider using Anthropic Claude models."""

import json
from collections.abc import AsyncIterator

import boto3
from botocore.exceptions import ClientError

from rag_pipeline.llm_providers.base import BaseLLMProvider, LLMUsage


class BedrockProvider(BaseLLMProvider):
    """LLM provider using AWS Bedrock's Anthropic Claude models.

    Requires AWS credentials in environment (AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY, AWS_REGION or configured via ~/.aws/credentials).
    """

    def __init__(
        self,
        model: str = "anthropic.claude-3-sonnet-20240229-v1:0",
        region: str = "us-east-1",
    ):
        """Initialize Bedrock provider.

        Args:
            model: Bedrock model identifier (e.g., 'anthropic.claude-3-sonnet-20240229-v1:0').
            region: AWS region for Bedrock service. Defaults to 'us-east-1'.
        """
        self._model = model
        self._region = region
        self._client = boto3.client("bedrock-runtime", region_name=region)

    @property
    def provider_name(self) -> str:
        """Human-readable name for display."""
        return f"Bedrock {self._model}"

    @property
    def model(self) -> str:
        """Model identifier."""
        return self._model

    def generate(self, prompt: str, max_tokens: int = 1024) -> str:
        """Generate text completion (synchronous).

        Args:
            prompt: Input text to generate a completion for.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text completion.

        Raises:
            ValueError: If prompt is empty or max_tokens is invalid.
            ConnectionError: If the Bedrock API is unreachable.
            RuntimeError: If the API returns an error response.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        try:
            # Bedrock request format for Anthropic Claude models
            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }

            response = self._client.invoke_model(
                modelId=self._model,
                body=json.dumps(request_body),
                contentType="application/json",
                accept="application/json",
            )

            # Parse response
            response_body = json.loads(response["body"].read())

            # Extract text from content blocks (same format as Anthropic API)
            if "content" not in response_body or not response_body["content"]:
                raise RuntimeError("Bedrock API returned empty content")

            return response_body["content"][0]["text"]

        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "")
            if error_code in ["NetworkingError", "EndpointConnectionError"]:
                raise ConnectionError(f"Failed to reach Bedrock API: {e}") from e
            raise RuntimeError(f"Bedrock API error: {e}") from e

    async def stream(self, prompt: str, max_tokens: int = 1024) -> AsyncIterator[str]:
        """Generate text completion with streaming (asynchronous).

        Args:
            prompt: Input text to generate a completion for.
            max_tokens: Maximum tokens to generate.

        Yields:
            Text chunks as they are generated.

        Raises:
            ValueError: If prompt is empty or max_tokens is invalid.
            ConnectionError: If the Bedrock API is unreachable.
            RuntimeError: If the API returns an error response.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        request_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }

        try:
            response = self._client.invoke_model_with_response_stream(
                modelId=self._model,
                body=json.dumps(request_body),
            )

            # Parse streaming chunks
            stream = response.get("body")
            if stream:
                for event in stream:
                    chunk = event.get("chunk")
                    if chunk:
                        chunk_data = json.loads(chunk.get("bytes").decode())
                        if chunk_data.get("type") == "content_block_delta":
                            delta = chunk_data.get("delta", {})
                            if delta.get("type") == "text_delta":
                                yield delta.get("text", "")

        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "")
            if error_code in ["NetworkingError", "EndpointConnectionError"]:
                raise ConnectionError(f"Failed to reach Bedrock API: {e}") from e
            raise RuntimeError(f"Bedrock API error: {e}") from e

    def generate_with_usage(self, prompt: str, max_tokens: int = 1024) -> tuple[str, LLMUsage]:
        """Generate text and return usage metadata for cost tracking.

        Args:
            prompt: Input text to generate a completion for.
            max_tokens: Maximum tokens to generate.

        Returns:
            Tuple of (generated_text, usage_metadata)

        Raises:
            ValueError: If prompt is empty or max_tokens is invalid.
            ConnectionError: If the Bedrock API is unreachable.
            RuntimeError: If the API returns an error response.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        try:
            # Bedrock request format for Anthropic Claude models
            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }

            response = self._client.invoke_model(
                modelId=self._model,
                body=json.dumps(request_body),
                contentType="application/json",
                accept="application/json",
            )

            # Parse response
            response_body = json.loads(response["body"].read())

            # Extract text from content blocks
            if "content" not in response_body or not response_body["content"]:
                raise RuntimeError("Bedrock API returned empty content")

            text = response_body["content"][0]["text"]

            # Extract usage metadata
            usage_data = response_body.get("usage", {})
            usage = LLMUsage(
                tokens_input=usage_data.get("input_tokens", 0),
                tokens_output=usage_data.get("output_tokens", 0),
                model=self._model
            )

            return text, usage

        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "")
            if error_code in ["NetworkingError", "EndpointConnectionError"]:
                raise ConnectionError(f"Failed to reach Bedrock API: {e}") from e
            raise RuntimeError(f"Bedrock API error: {e}") from e
