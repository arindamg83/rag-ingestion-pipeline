"""Anthropic Claude LLM provider."""

import os
from collections.abc import AsyncIterator

from anthropic import Anthropic, APIConnectionError, APIError

from rag_pipeline.llm_providers.base import BaseLLMProvider, LLMUsage


class AnthropicProvider(BaseLLMProvider):
    """LLM provider using Anthropic's Claude API.

    Requires ANTHROPIC_API_KEY environment variable or explicit api_key parameter.
    """

    def __init__(self, model: str = "claude-sonnet-4-5", api_key: str | None = None):
        """Initialize Anthropic provider.

        Args:
            model: Claude model identifier (e.g., 'claude-sonnet-4-5', 'claude-opus-4-7').
            api_key: Anthropic API key. If None, reads from ANTHROPIC_API_KEY env var.

        Raises:
            ValueError: If api_key is None and ANTHROPIC_API_KEY env var is not set.
        """
        self._model = model
        self._api_key = api_key or os.getenv("ANTHROPIC_API_KEY")

        if not self._api_key:
            raise ValueError(
                "Anthropic API key not provided. Set ANTHROPIC_API_KEY env var "
                "or pass api_key parameter."
            )

        self._client = Anthropic(api_key=self._api_key)

    @property
    def provider_name(self) -> str:
        """Human-readable name for display."""
        return f"Anthropic {self._model}"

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
            ConnectionError: If the Anthropic API is unreachable.
            RuntimeError: If the API returns an error response.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        try:
            message = self._client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )

            # Extract text from first content block
            if not message.content:
                raise RuntimeError("Anthropic API returned empty content")

            return message.content[0].text

        except APIConnectionError as e:
            raise ConnectionError(f"Failed to reach Anthropic API: {e}") from e
        except APIError as e:
            raise RuntimeError(f"Anthropic API error: {e}") from e

    async def stream(self, prompt: str, max_tokens: int = 1024) -> AsyncIterator[str]:
        """Generate text completion with streaming (asynchronous).

        Args:
            prompt: Input text to generate a completion for.
            max_tokens: Maximum tokens to generate.

        Yields:
            Text chunks as they are generated.

        Raises:
            ValueError: If prompt is empty or max_tokens is invalid.
            ConnectionError: If the Anthropic API is unreachable.
            RuntimeError: If the API returns an error response.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        try:
            with self._client.messages.stream(
                model=self._model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                for text in stream.text_stream:
                    yield text

        except APIConnectionError as e:
            raise ConnectionError(f"Failed to reach Anthropic API: {e}") from e
        except APIError as e:
            raise RuntimeError(f"Anthropic API error: {e}") from e

    def generate_with_usage(self, prompt: str, max_tokens: int = 1024) -> tuple[str, LLMUsage]:
        """Generate text and return usage metadata for cost tracking.

        Args:
            prompt: Input text to generate a completion for.
            max_tokens: Maximum tokens to generate.

        Returns:
            Tuple of (generated_text, usage_metadata)

        Raises:
            ValueError: If prompt is empty or max_tokens is invalid.
            ConnectionError: If the Anthropic API is unreachable.
            RuntimeError: If the API returns an error response.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        try:
            message = self._client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )

            # Extract text from first content block
            if not message.content:
                raise RuntimeError("Anthropic API returned empty content")

            text = message.content[0].text

            # Extract usage metadata
            usage = LLMUsage(
                tokens_input=message.usage.input_tokens,
                tokens_output=message.usage.output_tokens,
                model=self._model
            )

            return text, usage

        except APIConnectionError as e:
            raise ConnectionError(f"Failed to reach Anthropic API: {e}") from e
        except APIError as e:
            raise RuntimeError(f"Anthropic API error: {e}") from e
