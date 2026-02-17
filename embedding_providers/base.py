"""Abstract base class for embedding providers."""

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Base class that all embedding providers must implement.

    Why an abstract class instead of a Protocol?
    - We want to enforce a contract: every provider MUST implement embed() and
      expose provider_name and dimensions.
    - Abstract class gives us clear errors at instantiation time if a method
      is missing, not at call time.

    Why not just use LangChain's Embeddings base class directly?
    - We'll wrap these in LangChain later (Phase 2+), but for Phase 1 we want
      to understand the raw API patterns first.
    - Keeping our own abstraction means we control the interface and can add
      provider-specific config (e.g., Bedrock model_id) cleanly.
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
