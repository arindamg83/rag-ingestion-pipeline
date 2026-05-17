"""Session-scoped fixtures for the eval suite.

Brings up: corpus-already-ingested verification, Phoenix tracer (soft-fail),
FastAPI app via create_app() with eval index override, golden set loaded once.

The eval suite ships with the Apollo 11 corpus as its example fixture (under
``tests/evals/corpus/`` and ``tests/evals/golden/qa_pairs.jsonl``). The index
name pattern (``evals-apollo11-{sha}``) and Phoenix project name reflect that
example. To swap in a different corpus, see "Swapping in your own corpus" in
``docs/EVAL.md``.
"""
from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import httpx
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
# ``evals-apollo11-*`` is the example index-naming pattern for this repo's
# Apollo 11 fixture. For a different corpus, replace this constant (and the
# matching one in ``scripts/ingest_corpus.py``) with your own prefix.
EVAL_INDEX_NAME = f"evals-apollo11-{EVAL_INDEX_SHA}"
# Override the golden file when running experiments against a re-chunked index
# whose chunk_ids no longer match the original recursive-chunker IDs.
EVAL_GOLDEN_FILE = os.getenv("EVAL_GOLDEN_FILE", "qa_pairs.jsonl")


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
    return load_qa_pairs(GOLDEN_DIR / EVAL_GOLDEN_FILE)


@pytest.fixture(scope="session")
def judge_client() -> OpenAI:
    """OpenAI client used by LLM-as-judge graders. API key comes from .env via config."""
    return OpenAI()


def _wait_for_health(url: str, timeout_seconds: float = 30.0) -> None:
    """Poll {url} until it returns 200 or we hit timeout. Fails loudly on timeout."""
    deadline = time.time() + timeout_seconds
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=1.0).status_code == 200:
                return
        except httpx.RequestError as e:
            last_err = e
        time.sleep(0.5)
    raise RuntimeError(
        f"uvicorn at {url} did not become healthy within {timeout_seconds}s ({last_err})"
    )


@pytest.fixture(scope="session")
def agent_uvicorn(ingested_corpus):
    """Start a uvicorn subprocess on port 8765 for agent comparison tests.

    Agent comparison evals (test_agent_comparison.py) need real HTTP because
    the agents' RAGTool uses httpx.AsyncClient to call /query. The standard
    TestClient(eval_app) pattern from test_retrieval.py / test_generation.py
    is in-process and binds no port, so agents can't reach it.

    We spin up uvicorn in a subprocess on port 8765 (not 8000 — avoids
    collision with developer's local server) with two env vars injected:
      - OPENSEARCH_INDEX: pins to the eval index, so /query searches the
        same corpus the other Tier 2 tests use
      - AGENT_RAG_URL: the same subprocess URL, so the route handler builds
        agents whose tools loop back into this same server
    """
    port = 8765
    base_url = f"http://localhost:{port}"

    # Refuse to start if the port is busy — could be a stale uvicorn pointed
    # at the wrong index. Better to fail loudly than to silently talk to the
    # wrong server and produce bogus eval numbers.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError as e:
        pytest.fail(
            f"Port {port} is busy ({e}). Stop the process holding it and retry. "
            f"Common culprit: a stale uvicorn from an earlier eval run, or your "
            f"local developer server started on this port."
        )
    finally:
        sock.close()

    env = os.environ.copy()
    env["OPENSEARCH_INDEX"] = ingested_corpus
    env["AGENT_RAG_URL"] = base_url

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "rag_pipeline.app:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    try:
        _wait_for_health(f"{base_url}/health", timeout_seconds=30.0)
    except RuntimeError:
        proc.terminate()
        stderr_output = (
            proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        )
        raise RuntimeError(
            f"uvicorn subprocess failed to become healthy on {base_url}. "
            f"Stderr (last 2KB):\n{stderr_output[-2000:]}"
        ) from None

    yield base_url

    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
