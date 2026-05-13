"""Session-scoped fixtures for the eval suite.

Brings up: corpus-already-ingested verification, Phoenix tracer (soft-fail),
FastAPI app via create_app() with eval index override, golden set loaded once.
"""
from __future__ import annotations

import asyncio
import os
import warnings
from pathlib import Path

import pytest
from openai import OpenAI
from opensearchpy._async.client import AsyncOpenSearch

from rag_pipeline.app import create_app
from rag_pipeline.config import Settings
from tests.evals.golden._schema import load_qa_pairs

GOLDEN_DIR = Path(__file__).parent / "golden"
PHOENIX_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317")
# Pin to the SHA that ingestion ran against — keep us decoupled from HEAD movement.
EVAL_INDEX_SHA = os.getenv("EVAL_INDEX_SHA", "7744392")
EVAL_INDEX_NAME = f"evals-apollo11-{EVAL_INDEX_SHA}"


@pytest.fixture(scope="session")
def phoenix_tracer():
    """Auto-instrument OpenAI/Anthropic via openinference. Soft-fail if Phoenix is down."""
    try:
        from phoenix.otel import register

        provider = register(
            project_name="rag-eval-apollo11",
            endpoint=PHOENIX_ENDPOINT,
            auto_instrument=True,
        )
        yield provider
    except Exception as e:  # noqa: BLE001 — soft-fail is intentional
        warnings.warn(f"Phoenix unreachable ({e}); continuing without tracing", stacklevel=2)
        yield None


@pytest.fixture(scope="session")
def eval_settings() -> Settings:
    """Settings pinned to the eval OpenSearch index."""
    return Settings(opensearch_index=EVAL_INDEX_NAME)


@pytest.fixture
def eval_app(eval_settings, phoenix_tracer):
    """FastAPI app pointed at the populated eval index.

    Function-scoped intentionally: ``create_app()`` builds an ``AsyncOpenSearch``
    client on lifespan startup, and aiohttp sessions are bound to the event loop
    that runs them. ``TestClient`` spins up a fresh loop per test, so a
    session-scoped app would reuse aiohttp sessions tied to a closed loop on
    test #2 and fail with ``RuntimeError: Event loop is closed``.

    ``phoenix_tracer`` is requested for ordering — instrumentation must be
    registered before the app boots so spans are captured from request 1.
    """
    return create_app(app_settings=eval_settings)


@pytest.fixture(scope="session")
def ingested_corpus(eval_settings):
    """Verify the eval index has documents — DO NOT re-ingest in a fixture.

    Ingestion is an explicit one-shot via ``python -m tests.evals.scripts.ingest_corpus``.
    If you forgot to run it, you get a clear error rather than silent slow re-ingestion.
    """

    async def _verify() -> int:
        client = AsyncOpenSearch(hosts=[Settings().opensearch_url])
        try:
            result = await client.count(index=eval_settings.opensearch_index)
            return int(result["count"])
        finally:
            await client.close()

    count = asyncio.run(_verify())
    if count == 0:
        pytest.fail(
            f"Eval index '{eval_settings.opensearch_index}' is empty. "
            f"Run: `python -m tests.evals.scripts.ingest_corpus --sha {EVAL_INDEX_SHA}`"
        )
    return eval_settings.opensearch_index


@pytest.fixture(scope="session")
def golden_set():
    """The 200 Q&A pairs loaded once per session."""
    return load_qa_pairs(GOLDEN_DIR / "qa_pairs.jsonl")


@pytest.fixture(scope="session")
def judge_client() -> OpenAI:
    """OpenAI client used by LLM-as-judge graders. API key comes from .env via config."""
    return OpenAI()
