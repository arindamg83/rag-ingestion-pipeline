"""Abstract base class for embedding providers."""

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Base class that all embedding providers must implement.

    Uses ABC over Protocol to enforce the contract at instantiation time rather
    than at call time. Provides a provider-agnostic interface independent of
    LangChain's Embeddings class, allowing provider-specific config (e.g.,
    Bedrock model_id) while keeping the calling code unchanged.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable name for display (e.g., 'OpenAI text-embedding-3-small')."""
        ...

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Number of dimensions in the embedding vectors this provider produces."""
        ...

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a list of texts.

        Args:
            texts: List of strings to embed. Must not be empty.

        Returns:
            List of embedding vectors. Each vector is a list of floats
            with length equal to self.dimensions.

        Raises:
            ValueError: If texts is empty.
            ConnectionError: If the provider API is unreachable.
        """
        ...
