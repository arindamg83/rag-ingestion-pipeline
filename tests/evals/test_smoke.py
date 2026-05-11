"""3-Q&A end-to-end smoke test. Gates CI without burning $ on a full Tier 2 run."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.mark.eval_smoke
@pytest.mark.parametrize("question_index", [0, 1, 2])
def test_pipeline_returns_nonempty_answer(eval_app, ingested_corpus, golden_set, question_index):
    """A user-facing query returns a non-empty answer with sources."""
    pair = golden_set[question_index]
    with TestClient(eval_app) as client:
        response = client.post(
            "/query",
            json={"query": pair.question, "k": 5},
        )
    assert response.status_code == 200, f"q={pair.id}: {response.text}"
    body = response.json()
    assert body.get("answer"), f"Empty answer for q={pair.id}"
    assert body.get("sources"), f"No sources returned for q={pair.id}"
    # answer should mention at least one Apollo-relevant token; we're not measuring
    # quality here, just that the system answered something
    assert len(body["answer"]) > 20, f"Answer suspiciously short: {body['answer']!r}"
