"""Local embedding provider using sentence-transformers."""

from sentence_transformers import SentenceTransformer

from rag_pipeline.embedding_providers.base import EmbeddingProvider


class LocalProvider(EmbeddingProvider):
    """Generates embeddings locally using sentence-transformers.

    Uses all-MiniLM-L6-v2 (384 dimensions) by default.
    No API key required — the model runs on your machine.

    First call downloads the model (~80MB for MiniLM).
    """

    def __init__(self, model_name: str, expected_dimensions: int) -> None:
        self._model = SentenceTransformer(model_name)
        self._model_name = model_name
        self._dimensions = expected_dimensions

    @property
    def provider_name(self) -> str:
        return f"Local {self._model_name}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings using a local sentence-transformers model.

Raises:
            ValueError: If texts is empty.
        """
        if not texts:
            raise ValueError("texts must not be empty")

        embeddings = self._model.encode(texts)
        return embeddings.tolist()
