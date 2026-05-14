"""Ingests an eval corpus into a session-scoped OpenSearch index.

This repo ships the Apollo 11 corpus (``tests/evals/corpus/``) as the example
fixture. The script is corpus-agnostic — drop your own documents into the
modality subdirectories and they will be ingested the same way. See
"Swapping in your own corpus" in ``docs/EVAL.md`` for the full flow.

The eval index is independent from the production ``embeddings-*`` index — it's
namespaced by git SHA so eval runs are reproducible per commit.

Usage:
  python -m tests.evals.scripts.ingest_corpus              # uses current git SHA
  python -m tests.evals.scripts.ingest_corpus --sha foo    # override
  python -m tests.evals.scripts.ingest_corpus --skip-if-populated
  python -m tests.evals.scripts.ingest_corpus --skip-audio # skip audio/ subtree
"""
from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
from pathlib import Path

from opensearchpy._async.client import AsyncOpenSearch

from rag_pipeline.app import _build_chunker
from rag_pipeline.config import MODEL_DIMENSIONS, Settings
from rag_pipeline.embedding_providers import EmbeddingProviderFactory
from rag_pipeline.pipeline import ingest as pipeline_ingest
from rag_pipeline.vector_store import VectorStore

CORPUS_ROOT = Path(__file__).parent.parent / "corpus"
SKIP_FILENAMES = {"MANIFEST.md", ".gitkeep"}


def current_git_sha() -> str:
    """Return the abbreviated SHA of the current git HEAD."""
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"]
    ).decode().strip()


def eval_index_name(sha: str) -> str:
    """Return the per-SHA OpenSearch index name for eval runs.

    The ``evals-apollo11-*`` prefix reflects this repo's example corpus.
    For a different corpus, rename this prefix and update the matching
    constant in ``tests/evals/conftest.py``.
    """
    return f"evals-apollo11-{sha}"


async def ingest_all(
    settings: Settings,
    skip_if_populated: bool = False,
    skip_audio: bool = False,
) -> tuple[int, int]:
    """Ingest every file in corpus/ (recursive).

    Args:
        settings: Settings with ``opensearch_index`` set to the per-SHA eval index.
        skip_if_populated: If True, bail out early when the index already has
            documents (idempotency shortcut for repeated runs on the same SHA).
        skip_audio: If True, skip any files under ``corpus/audio/``. Used by CI
            to avoid Whisper API costs (~$0.37/run) and ~5-10 min of wall time.

    Returns:
        Tuple of ``(ingested, skipped)`` counts. ``skipped`` reflects documents
        whose content SHA already existed in the index (pipeline-level dedup),
        not the early-exit when ``skip_if_populated`` triggered.
    """
    provider = EmbeddingProviderFactory.create(settings)
    client = AsyncOpenSearch(hosts=[settings.opensearch_url])
    dims = MODEL_DIMENSIONS[settings.embedding_model]
    store = VectorStore(
        client=client, index_name=settings.opensearch_index, dims=dims
    )
    await store.ensure_index()

    try:
        if skip_if_populated:
            count = await store.count_documents()
            if count > 0:
                print(
                    f"OK: index {settings.opensearch_index} already has "
                    f"{count} docs; skipping",
                    file=sys.stderr,
                )
                return 0, 0

        chunker = _build_chunker(settings.chunker, provider)

        ingested = 0
        skipped = 0
        for path in sorted(CORPUS_ROOT.rglob("*")):
            if not path.is_file():
                continue
            if path.name in SKIP_FILENAMES:
                continue
            if skip_audio and path.parent.name == "audio":
                print(
                    f"  skipping (audio): {path.relative_to(CORPUS_ROOT)}",
                    file=sys.stderr,
                )
                continue
            print(
                f"  ingesting: {path.relative_to(CORPUS_ROOT)}",
                file=sys.stderr,
            )
            result = await pipeline_ingest(
                content=path.read_bytes(),
                filename=path.name,
                store=store,
                provider=provider,
                chunker=chunker,
                settings=settings,
            )
            if result.already_existed:
                skipped += 1
            else:
                ingested += 1

        return ingested, skipped
    finally:
        await client.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sha",
        default=None,
        help="override the git SHA segment of the index name (default: current HEAD)",
    )
    parser.add_argument(
        "--skip-if-populated",
        action="store_true",
        help="exit early if the eval index already has documents",
    )
    parser.add_argument(
        "--skip-audio",
        action="store_true",
        help="skip audio files; useful for CI to avoid Whisper API costs",
    )
    args = parser.parse_args(argv)

    sha = args.sha or current_git_sha()
    index = eval_index_name(sha)
    settings = Settings(opensearch_index=index)

    ingested, skipped = asyncio.run(
        ingest_all(
            settings,
            skip_if_populated=args.skip_if_populated,
            skip_audio=args.skip_audio,
        )
    )
    print(
        f"OK: ingested {ingested}, skipped {skipped} into index {index}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
