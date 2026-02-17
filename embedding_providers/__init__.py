"""Embedding provider abstraction layer.

Supports swapping between OpenAI, AWS Bedrock, and local sentence-transformers
models without changing calling code.
"""

from embedding_providers.base import EmbeddingProvider
from embedding_providers.openai_provider import OpenAIProvider
from embedding_providers.bedrock_provider import BedrockProvider
from embedding_providers.local_provider import LocalProvider

__all__: list[str] = [
    "EmbeddingProvider",
    "OpenAIProvider",
    "BedrockProvider",
    "LocalProvider",
]
