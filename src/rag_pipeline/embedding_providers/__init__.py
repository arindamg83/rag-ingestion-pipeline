"""Embedding provider abstraction layer.

Supports swapping between OpenAI, AWS Bedrock, and local sentence-transformers
models without changing calling code.
"""

from rag_pipeline.config import MODEL_DIMENSIONS, Settings
from rag_pipeline.embedding_providers.base import EmbeddingProvider
from rag_pipeline.embedding_providers.bedrock_provider import BedrockProvider
from rag_pipeline.embedding_providers.local_provider import LocalProvider
from rag_pipeline.embedding_providers.openai_provider import OpenAIProvider


class EmbeddingProviderFactory:
    """Construct an EmbeddingProvider from Settings.

    Centralises the dispatch on `settings.embedding_provider` so callers do not
    embed conditionals at every initialisation site.
    """

    @staticmethod
    def create(settings: Settings) -> EmbeddingProvider:
        """Return a configured embedding provider.

        Args:
            settings: Application settings with embedding_provider and embedding_model set.

        Raises:
            ValueError: If embedding_model is not registered in MODEL_DIMENSIONS,
                or if the configured provider is not recognised.
        """
        if settings.embedding_model not in MODEL_DIMENSIONS:
            raise ValueError(
                f"Unknown embedding model '{settings.embedding_model}'. "
                f"Add it to MODEL_DIMENSIONS in config.py."
            )
        dims = MODEL_DIMENSIONS[settings.embedding_model]

        if settings.embedding_provider == "local":
            return LocalProvider(
                model_name=settings.embedding_model,
                expected_dimensions=dims,
            )
        if settings.embedding_provider == "openai":
            return OpenAIProvider(
                model=settings.embedding_model,
                expected_dimensions=dims,
            )
        if settings.embedding_provider == "bedrock":
            return BedrockProvider(
                model_id=settings.embedding_model,
                expected_dimensions=dims,
            )
        raise ValueError(
            f"Unknown embedding provider '{settings.embedding_provider}'. "
            f"Valid values: local, openai, bedrock."
        )


__all__: list[str] = [
    "EmbeddingProvider",
    "EmbeddingProviderFactory",
    "OpenAIProvider",
    "BedrockProvider",
    "LocalProvider",
]
