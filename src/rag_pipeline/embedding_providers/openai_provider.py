"""OpenAI embedding provider using text-embedding-3-small."""

from openai import OpenAI, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from rag_pipeline.config import settings
from rag_pipeline.embedding_providers.base import EmbeddingProvider

# OpenAI embeddings API caps inputs per request at 2048. Larger calls are
# transparently split into ceil(N / 2048) sequential requests.
_OPENAI_EMBED_BATCH_LIMIT = 2048


class OpenAIProvider(EmbeddingProvider):
    """Generates embeddings via OpenAI's API.

    Uses text-embedding-3-small (1536 dimensions) by default.
    Requires OPENAI_API_KEY environment variable.
    """

    def __init__(self, model: str, expected_dimensions: int) -> None:
        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment. "
                "Copy .env.example to .env and add your key."
            )
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = model
        self._dimensions = expected_dimensions

    @property
    def provider_name(self) -> str:
        return f"OpenAI {self._model}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(RateLimitError),
    )
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings using OpenAI API.

        Raises:
            ValueError: If texts is empty.
            RateLimitError: After 3 retry attempts with exponential backoff.
        """
        if not texts:
            raise ValueError("texts must not be empty")

        embeddings: list[list[float]] = []
        for start in range(0, len(texts), _OPENAI_EMBED_BATCH_LIMIT):
            batch = texts[start : start + _OPENAI_EMBED_BATCH_LIMIT]
            response = self._client.embeddings.create(input=batch, model=self._model)
            embeddings.extend(item.embedding for item in response.data)
        return embeddings
