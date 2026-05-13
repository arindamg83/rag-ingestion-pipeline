"""LLM provider abstractions for text generation."""

from rag_pipeline.config import Settings
from rag_pipeline.llm_providers.anthropic import AnthropicProvider
from rag_pipeline.llm_providers.base import BaseLLMProvider
from rag_pipeline.llm_providers.bedrock import BedrockProvider
from rag_pipeline.llm_providers.openai import OpenAIProvider


class LLMProviderFactory:
    """Construct a BaseLLMProvider from Settings.

    Dispatches on `settings.llm_provider` and threads the relevant credentials
    through to the concrete provider. Mirrors EmbeddingProviderFactory.
    """

    @staticmethod
    def create(settings: Settings) -> BaseLLMProvider:
        """Return a configured LLM provider.

        Args:
            settings: Application settings with llm_provider and llm_model set.

        Raises:
            ValueError: If the configured provider is not recognised, or if the
                provider requires credentials that are missing.
        """
        if settings.llm_provider == "anthropic":
            return AnthropicProvider(
                model=settings.llm_model,
                api_key=settings.anthropic_api_key,
            )
        if settings.llm_provider == "openai":
            return OpenAIProvider(
                model=settings.llm_model,
                api_key=settings.openai_api_key,
            )
        if settings.llm_provider == "bedrock":
            return BedrockProvider(
                model=settings.llm_model,
                region=settings.aws_region,
            )
        raise ValueError(
            f"Unknown LLM provider '{settings.llm_provider}'. "
            f"Valid values: anthropic, openai, bedrock."
        )


__all__ = [
    "BaseLLMProvider",
    "AnthropicProvider",
    "BedrockProvider",
    "OpenAIProvider",
    "LLMProviderFactory",
]
