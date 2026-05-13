"""Multi-provider embedding comparison.

Generates embeddings for test sentences using multiple providers
and ranks by cosine similarity to compare quality across providers.
"""

import numpy as np
from dotenv import load_dotenv

from rag_pipeline.embedding_providers.base import EmbeddingProvider
from rag_pipeline.embedding_providers.bedrock_provider import BedrockProvider
from rag_pipeline.embedding_providers.local_provider import LocalProvider
from rag_pipeline.embedding_providers.openai_provider import OpenAIProvider


load_dotenv()


# Sentence 0 is the query. Mix of near-paraphrases (1), different animals (3),
# and unrelated domains (2, 4) to test whether similarity reflects semantics.
SENTENCES: list[str] = [
    "The cat sat on the warm windowsill and watched the birds outside.",
    "A kitten was perched by the window, observing the birds in the garden.",
    "Quantum computing uses qubits to perform calculations exponentially faster.",
    "The dog chased its tail in circles around the living room.",
    "Machine learning models require large datasets for effective training.",
]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity: cos(θ) = (A · B) / (||A|| * ||B||).

    Args:
        vec_a: First embedding vector.
        vec_b: Second embedding vector. Must have same length as vec_a.

    Returns:
        Cosine similarity score between -1.0 and 1.0.
        1.0 = identical direction, 0.0 = orthogonal, -1.0 = opposite.
    """
    a = np.array(vec_a)
    b = np.array(vec_b)
    dot_product = np.dot(a, b)
    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    if magnitude_a == 0.0 or magnitude_b == 0.0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def run_provider_comparison(
    provider: EmbeddingProvider,
    sentences: list[str],
) -> None:
    """Generate embeddings and print similarity rankings for one provider.

    Args:
        provider: An initialized EmbeddingProvider instance.
        sentences: List of sentences. Index 0 is the query sentence.
    """
    print(f"\nProvider: {provider.provider_name} ({provider.dimensions} dims)")
    print(f"  Query: \"{sentences[0][:60]}...\"")

    embeddings = provider.embed(sentences)

    # Inspect the first embedding
    print(f"  Vector shape: {len(embeddings)} x {len(embeddings[0])}")
    print(f"  First 5 values: {embeddings[0][:5]}")

    # Compare sentence 0 against all others
    results: list[tuple[float, str]] = []
    for i in range(1, len(sentences)):
        score = cosine_similarity(embeddings[0], embeddings[i])
        results.append((score, sentences[i]))

    results.sort(key=lambda x: x[0], reverse=True)

    for rank, (score, sentence) in enumerate(results, start=1):
        print(f"  {rank}. [{score:.4f}] {sentence[:70]}")


def main() -> None:
    """Run the multi-provider embedding comparison."""
    print("=" * 70)
    print("RAG Ingestion Pipeline — Embedding Provider Comparison")
    print("=" * 70)

    providers: list[EmbeddingProvider] = [
        LocalProvider(
            model_name="all-MiniLM-L6-v2",
            expected_dimensions=384,
        ),
        LocalProvider(
            model_name="Qwen/Qwen3-Embedding-0.6B",
            expected_dimensions=1024,
        ),
        OpenAIProvider(
            model="text-embedding-3-small",
            expected_dimensions=1536,
        ),
        BedrockProvider(
            model_id="amazon.titan-embed-text-v1",
            expected_dimensions=1024,
        ),
    ]

    for provider in providers:
        run_provider_comparison(provider, SENTENCES)

    print("\n" + "=" * 70)
    print("Done. Provider comparison complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
