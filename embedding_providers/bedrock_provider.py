"""AWS Bedrock embedding provider using Amazon Titan."""

import json
import os

import boto3

from embedding_providers.base import EmbeddingProvider


class BedrockProvider(EmbeddingProvider):
    """Generates embeddings via AWS Bedrock's Titan model.

    Uses amazon.titan-embed-text-v1 (1536 dimensions) by default.
    Requires AWS credentials in environment (AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY, AWS_REGION).
    """

    def __init__(self, model_id: str, expected_dimensions: int) -> None:
        region = os.environ.get("AWS_REGION", "us-east-1")
        self._client = boto3.client("bedrock-runtime", region_name=region)
        self._model_id = model_id
        self._dimensions = expected_dimensions

    @property
    def provider_name(self) -> str:
        return f"Bedrock {self._model_id}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings using AWS Bedrock Titan.

Note: Titan doesn't support batch embedding — each text requires a
        separate API call. This is a real production tradeoff vs OpenAI
        (which accepts a list). For 1000 chunks, this means 1000 round trips.

        Raises:
            ValueError: If texts is empty.
        """
        if not texts:
            raise ValueError("texts must not be empty")

        embeddings: list[list[float]] = []
        for text in texts:
            body = json.dumps({"inputText": text})
            response = self._client.invoke_model(
                modelId=self._model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
            result = json.loads(response["body"].read())
            embeddings.append(result["embedding"])

        return embeddings
