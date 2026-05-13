"""Tests for the helpers in tests/evals/conftest.py.

The `agent_uvicorn` fixture itself starts a real subprocess — hard to unit
test cleanly. But its critical helper `_wait_for_health` is pure: poll a URL
until it returns 200 or timeout. That's testable with respx.
"""
from __future__ import annotations

import time

import httpx
import pytest
import respx

# Import _wait_for_health by loading conftest.py as a module without pytest
# fixture resolution. This is a bit unusual — the helper is module-level in
# conftest.py, but conftest is normally only loaded for tests inside its
# directory. Use importlib to grab the symbol cleanly.
import importlib.util
import sys
from pathlib import Path

_CONFTEST_PATH = Path(__file__).resolve().parent / "evals" / "conftest.py"
_spec = importlib.util.spec_from_file_location("evals_conftest_for_test", _CONFTEST_PATH)
assert _spec and _spec.loader
_evals_conftest = importlib.util.module_from_spec(_spec)
sys.modules["evals_conftest_for_test"] = _evals_conftest
_spec.loader.exec_module(_evals_conftest)
_wait_for_health = _evals_conftest._wait_for_health


@respx.mock
def test_wait_for_health_returns_when_endpoint_returns_200():
    """If the URL serves 200 on the first poll, returns immediately."""
    respx.get("http://test/health").mock(return_value=httpx.Response(200))
    start = time.time()
    _wait_for_health("http://test/health", timeout_seconds=5.0)
    # Should be near-instant (well under 1s for one HTTP call)
    assert time.time() - start < 1.0


@respx.mock
def test_wait_for_health_polls_until_endpoint_recovers():
    """If the URL fails initially then returns 200, the function polls and
    succeeds when it eventually comes up."""
    # First two calls fail; third succeeds. respx pops side-effects in order.
    route = respx.get("http://test/health")
    route.side_effect = [
        httpx.Response(503),  # not 200 — keep polling
        httpx.ConnectError("refused"),  # network error — keep polling
        httpx.Response(200),  # finally OK
    ]
    _wait_for_health("http://test/health", timeout_seconds=5.0)
    # All three planned responses should have been consumed
    assert route.call_count == 3


@respx.mock
def test_wait_for_health_raises_on_timeout():
    """If the endpoint never returns 200, the function raises RuntimeError
    after the timeout — does not hang forever."""
    respx.get("http://test/health").mock(return_value=httpx.Response(503))
    with pytest.raises(RuntimeError, match=r"did not become healthy"):
        _wait_for_health("http://test/health", timeout_seconds=1.5)


@respx.mock
def test_wait_for_health_includes_last_error_in_timeout_message():
    """The timeout error message should surface the last network error to aid debugging."""
    respx.get("http://test/health").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(RuntimeError) as exc:
        _wait_for_health("http://test/health", timeout_seconds=1.5)
    # The last error message should appear in the failure for debuggability
    assert "refused" in str(exc.value)
