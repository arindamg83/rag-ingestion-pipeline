"""Abstract base class for LLM providers."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass


@dataclass
class LLMUsage:
    """Token usage metadata from LLM API calls.

    Used for cost tracking in agent comparison study.
    """
    tokens_input: int
    tokens_output: int
    model: str


class BaseLLMProvider(ABC):
    """Base class that all LLM providers must implement.

    Uses ABC over Protocol to enforce the contract at instantiation time rather
    than at call time. Provides a provider-agnostic interface for text generation,
    allowing provider-specific config (e.g., Bedrock model_id, Anthropic API key)
    while keeping the calling code unchanged.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable name for display (e.g., 'Anthropic Claude Sonnet 4.5')."""
        ...

    @property
    @abstractmethod
    def model(self) -> str:
        """Model identifier (e.g., 'claude-sonnet-4-5', 'gpt-4')."""
        ...

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 1024) -> str:
        """Generate text completion for a prompt (synchronous).

        Args:
            prompt: Input text to generate a completion for.
            max_tokens: Maximum tokens to generate. Defaults to 1024.

        Returns:
            Generated text completion.

        Raises:
            ValueError: If prompt is empty or max_tokens is invalid.
            ConnectionError: If the provider API is unreachable.
            RuntimeError: If the provider returns an error response.
        """
        ...

    @abstractmethod
    async def stream(self, prompt: str, max_tokens: int = 1024) -> AsyncIterator[str]:
        """Generate text completion with streaming (asynchronous).

        Args:
            prompt: Input text to generate a completion for.
            max_tokens: Maximum tokens to generate. Defaults to 1024.

        Yields:
            Text chunks as they are generated.

        Raises:
            ValueError: If prompt is empty or max_tokens is invalid.
            ConnectionError: If the provider API is unreachable.
            RuntimeError: If the provider returns an error response.
        """
        ...

    @abstractmethod
    def generate_with_usage(self, prompt: str, max_tokens: int = 1024) -> tuple[str, LLMUsage]:
        """Generate text and return usage metadata for cost tracking.

        This method is used by agents to track token usage and compute costs.
        Existing code using generate() is unchanged.

        Args:
            prompt: Input text to generate a completion for.
            max_tokens: Maximum tokens to generate. Defaults to 1024.

        Returns:
            Tuple of (generated_text, usage_metadata)

        Raises:
            ValueError: If prompt is empty or max_tokens is invalid.
            ConnectionError: If the provider API is unreachable.
            RuntimeError: If the provider returns an error response.
        """
        ...
