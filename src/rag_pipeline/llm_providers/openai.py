"""OpenAI GPT LLM provider."""

import os
from collections.abc import AsyncIterator

from openai import APIConnectionError, APIError, OpenAI

from rag_pipeline.llm_providers.base import BaseLLMProvider, LLMUsage


class OpenAIProvider(BaseLLMProvider):
    """LLM provider using OpenAI's GPT API.

    Requires OPENAI_API_KEY environment variable or explicit api_key parameter.
    """

    def __init__(self, model: str = "gpt-4", api_key: str | None = None):
        """Initialize OpenAI provider.

        Args:
            model: OpenAI model identifier (e.g., 'gpt-4', 'gpt-4-turbo', 'gpt-3.5-turbo').
            api_key: OpenAI API key. If None, reads from OPENAI_API_KEY env var.

        Raises:
            ValueError: If api_key is None and OPENAI_API_KEY env var is not set.
        """
        self._model = model
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not self._api_key:
            raise ValueError(
                "OpenAI API key not provided. Set OPENAI_API_KEY env var "
                "or pass api_key parameter."
            )

        self._client = OpenAI(api_key=self._api_key)

    @property
    def provider_name(self) -> str:
        """Human-readable name for display."""
        return f"OpenAI {self._model}"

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
            ConnectionError: If the OpenAI API is unreachable.
            RuntimeError: If the API returns an error response.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )

            # Extract text from first choice
            if not response.choices:
                raise RuntimeError("OpenAI API returned empty choices")

            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("OpenAI API returned empty content")

            return content

        except APIConnectionError as e:
            raise ConnectionError(f"Failed to reach OpenAI API: {e}") from e
        except APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e

    async def stream(self, prompt: str, max_tokens: int = 1024) -> AsyncIterator[str]:
        """Generate text completion with streaming (asynchronous).

        Args:
            prompt: Input text to generate a completion for.
            max_tokens: Maximum tokens to generate.

        Yields:
            Text chunks as they are generated.

        Raises:
            ValueError: If prompt is empty or max_tokens is invalid.
            ConnectionError: If the OpenAI API is unreachable.
            RuntimeError: If the API returns an error response.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        try:
            stream = self._client.chat.completions.create(
                model=self._model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            )

            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except APIConnectionError as e:
            raise ConnectionError(f"Failed to reach OpenAI API: {e}") from e
        except APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e

    def generate_with_usage(self, prompt: str, max_tokens: int = 1024) -> tuple[str, LLMUsage]:
        """Generate text and return usage metadata for cost tracking.

        Args:
            prompt: Input text to generate a completion for.
            max_tokens: Maximum tokens to generate.

        Returns:
            Tuple of (generated_text, usage_metadata)

        Raises:
            ValueError: If prompt is empty or max_tokens is invalid.
            ConnectionError: If the OpenAI API is unreachable.
            RuntimeError: If the API returns an error response.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )

            # Extract text from first choice
            if not response.choices:
                raise RuntimeError("OpenAI API returned empty choices")

            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("OpenAI API returned empty content")

            # Extract usage metadata
            usage = LLMUsage(
                tokens_input=response.usage.prompt_tokens if response.usage else 0,
                tokens_output=response.usage.completion_tokens if response.usage else 0,
                model=self._model
            )

            return content, usage

        except APIConnectionError as e:
            raise ConnectionError(f"Failed to reach OpenAI API: {e}") from e
        except APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e
