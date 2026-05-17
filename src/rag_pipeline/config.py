"""Application configuration via environment variables.

All config is parsed here. No other module reads env vars directly.
"""

import logging
import re
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


logger = logging.getLogger(__name__)


EmbeddingProviderType = Literal["openai", "bedrock", "local"]
ChunkerType = Literal["fixed", "recursive", "sentence", "structured", "semantic"]
QueueType = Literal["sqs", "local"]
LoaderType = Literal["auto", "pdf", "text", "json", "markdown", "web"]
RetrievalMode = Literal["dense", "hybrid"]

# Canonical dimensions for every supported model.
# Used to derive the OpenSearch index name when OPENSEARCH_INDEX is not set.
MODEL_DIMENSIONS: dict[str, int] = {
    # Local models
    "all-MiniLM-L6-v2": 384,
    "all-mpnet-base-v2": 768,
    "BAAI/bge-large-en-v1.5": 1024,
    "Qwen/Qwen3-Embedding-0.6B": 1024,
    # OpenAI
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    # AWS Bedrock
    "amazon.titan-embed-text-v1": 1024,
    "cohere.embed-english-v3": 1024,
}


class Settings(BaseSettings):
    """Pipeline configuration.

    All fields are read from environment variables (case-insensitive).
    Falls back to .env file in the working directory if present.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Embedding
    embedding_provider: EmbeddingProviderType = "local"
    embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking
    chunker: ChunkerType = "recursive"

    # Loader (auto-detect by extension)
    loader_type: LoaderType = "auto"

    # Audio loader settings
    whisper_provider: Literal["api", "local"] = "api"  # api=OpenAI API, local=openai-whisper
    whisper_model: str = "base"  # Options: tiny, base, small, medium, large (local only)
    whisper_device: str = "cpu"  # cpu or cuda (local only)

    # Image loader settings (OCR)
    tesseract_cmd: str | None = None  # Path to tesseract binary (None = use PATH)

    # OpenSearch
    opensearch_url: str = "http://localhost:9200"
    opensearch_index: str | None = None  # derived from model dimensions if not set

    # Retrieval: "dense" = kNN only; "hybrid" = dense + BM25 fused with RRF.
    retrieval_mode: RetrievalMode = "dense"

    # Queue
    queue_type: QueueType = "local"
    sqs_queue_url: str | None = None

    # Provider credentials
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    aws_region: str = "us-east-1"

    # LLM provider settings (for RAG query)
    llm_provider: Literal["anthropic", "openai", "bedrock"] = "anthropic"
    llm_model: str = "claude-sonnet-4-5"

    # Agent settings — agents call /query via this URL (HTTP service boundary,
    # same path an external runtime like LangGraph Cloud / Bedrock Agents would use).
    # In the local docker-compose stack the API listens on :8000.
    agent_rag_url: str = "http://localhost:8000"

    @model_validator(mode="after")
    def derive_opensearch_index(self) -> "Settings":
        """Derive opensearch_index from model dimensions when not explicitly set.

        Raises:
            ValueError: If embedding_model is not in MODEL_DIMENSIONS and
                opensearch_index has not been set explicitly.
        """
        if self.opensearch_index is not None:
            logger.warning(
                "OPENSEARCH_INDEX is explicitly set to '%s'. Ensure this index is "
                "compatible with embedding model '%s' — bypassing automatic model-based "
                "naming can cause vector space corruption.",
                self.opensearch_index,
                self.embedding_model,
            )
        else:
            if self.embedding_model not in MODEL_DIMENSIONS:
                raise ValueError(
                    f"Unknown embedding model '{self.embedding_model}'. "
                    f"Either add it to MODEL_DIMENSIONS in config.py "
                    f"or set OPENSEARCH_INDEX explicitly."
                )
            dims = MODEL_DIMENSIONS[self.embedding_model]
            sanitized = re.sub(r"[^a-z0-9]+", "-", self.embedding_model.lower()).strip("-")
            self.opensearch_index = f"embeddings-{sanitized}-{dims}"
        return self


# Module-level singleton — import this in other modules.
settings = Settings()
