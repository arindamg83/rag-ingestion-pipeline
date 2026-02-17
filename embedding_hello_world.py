"""Phase 1: Hello World Embedding Script — Multi-Provider Comparison.

Generates embeddings for test sentences using 3 different providers,
then ranks by cosine similarity to compare quality across providers.
"""

import math

from dotenv import load_dotenv

from embedding_providers.base import EmbeddingProvider
from embedding_providers.bedrock_provider import BedrockProvider
from embedding_providers.local_provider import LocalProvider
from embedding_providers.openai_provider import OpenAIProvider


load_dotenv()


# --- Test Sentences ---
# Intentionally chosen: some are semantically similar, some are unrelated.
# Sentence 0 (the query) is about cats. Sentences 1 is a near-paraphrase,
# sentence 3 is about a different animal, and 2/4 are totally different domains.
# This lets us verify that similarity scores reflect meaning, not just word overlap.
SENTENCES: list[str] = [
    "The cat sat on the warm windowsill and watched the birds outside.",
    "A kitten was perched by the window, observing the birds in the garden.",
    "Quantum computing uses qubits to perform calculations exponentially faster.",
    "The dog chased its tail in circles around the living room.",
    "Machine learning models require large datasets for effective training.",
]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Formula: cos(θ) = (A · B) / (||A|| * ||B||)

    Where:
        A · B   = dot product (sum of element-wise multiplication)
        ||A||   = magnitude / L2 norm (square root of sum of squared elements)

    Args:
        vec_a: First embedding vector.
        vec_b: Second embedding vector. Must have same length as vec_a.

    Returns:
        Cosine similarity score between -1.0 and 1.0.
        1.0 = identical direction, 0.0 = orthogonal, -1.0 = opposite.
    """
    dot_product: float = sum(a * b for a, b in zip(vec_a, vec_b))
    magnitude_a: float = math.sqrt(sum(a ** 2 for a in vec_a))
    magnitude_b: float = math.sqrt(sum(b ** 2 for b in vec_b))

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
    print("RAG Ingestion Pipeline — Phase 1: Embedding Provider Comparison")
    print("=" * 70)

    # --- Start with the local provider (no API key needed) ---
    # Once you have API keys, uncomment the other providers below.

    providers: list[EmbeddingProvider] = [
        LocalProvider(
            model_name="all-MiniLM-L6-v2",
            expected_dimensions=384,
        ),
        
        OpenAIProvider(
            model="text-embedding-3-small",
            expected_dimensions=1536,
        ),
        
        BedrockProvider(
            model_id="amazon.titan-embed-text-v1",
            expected_dimensions=1536,
        ),
    ]

    for provider in providers:
        run_provider_comparison(provider, SENTENCES)

    print("\n" + "=" * 70)
    print("Done. Compare rankings across providers — do they agree?")
    print("=" * 70)


if __name__ == "__main__":
    main()
