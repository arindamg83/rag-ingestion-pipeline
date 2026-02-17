"""OpenAI embedding provider using text-embedding-3-small."""

import os

from openai import OpenAI

from embedding_providers.base import EmbeddingProvider


class OpenAIProvider(EmbeddingProvider):
    """Generates embeddings via OpenAI's API.

    Uses text-embedding-3-small (1536 dimensions) by default.
    Requires OPENAI_API_KEY environment variable.
    """

    def __init__(self, model: str, expected_dimensions: int) -> None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment. "
                "Copy .env.example to .env and add your key."
            )
        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._dimensions = expected_dimensions

    @property
    def provider_name(self) -> str:
        return f"OpenAI {self._model}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings using OpenAI API.

Raises:
            ValueError: If texts is empty.
        """
        if not texts:
            raise ValueError("texts must not be empty")

        response = self._client.embeddings.create(input=texts, model=self._model)
        return [item.embedding for item in response.data]
