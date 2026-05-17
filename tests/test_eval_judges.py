import hashlib
import pytest
from unittest.mock import MagicMock

from tests.evals.judges.base import (
    parse_binary_response,
    judge_cache_key,
    system_version,
)
from tests.evals.judges.faithfulness import FaithfulnessJudge
from tests.evals.judges.answer_relevance import AnswerRelevanceJudge


def test_system_version_is_deterministic():
    cfg = {"chunker": "recursive", "embedding_model": "text-embedding-3-small", "llm_model": "claude-sonnet-4-6"}
    assert system_version(cfg) == system_version(dict(reversed(list(cfg.items()))))


def test_system_version_changes_with_config():
    a = system_version({"chunker": "recursive"})
    b = system_version({"chunker": "semantic"})
    assert a != b


def test_judge_cache_key_combines_question_and_system():
    key = judge_cache_key("q001", "abc123")
    expected = hashlib.sha256(b"q001:abc123").hexdigest()
    assert key == expected


@pytest.mark.parametrize("text,expected", [
    ("Yes", 1),
    ("YES", 1),
    ("yes, the answer is faithful.", 1),
    ("No", 0),
    ("no, this is unsupported.", 0),
    ("Faithful: yes", 1),
    ("verdict: no", 0),
    # First-word preference: avoid false positives where the reason text
    # after the verdict mentions "relevant" / "faithful" etc.
    ("No  \nThe ANSWER does not provide any relevant information.", 0),
    ("Yes - the answer is faithful but slightly incorrect on the date.", 1),
])
def test_parse_binary_response_accepts_common_forms(text, expected):
    assert parse_binary_response(text) == expected


def test_parse_binary_response_raises_on_ambiguous():
    with pytest.raises(ValueError):
        parse_binary_response("Maybe, it depends.")


def _fake_openai_client(response_text: str) -> MagicMock:
    client = MagicMock()
    completion = MagicMock()
    completion.choices = [MagicMock(message=MagicMock(content=response_text))]
    client.chat.completions.create.return_value = completion
    return client


def test_faithfulness_judge_returns_one_on_yes():
    judge = FaithfulnessJudge(client=_fake_openai_client("Yes, the answer is fully supported."), model="gpt-4o-mini")
    result = judge.judge(question="Q?", answer="A.", context=["chunk1"])
    assert result.label == 1
    assert result.cache_hit is False


def test_answer_relevance_judge_returns_zero_on_no():
    judge = AnswerRelevanceJudge(client=_fake_openai_client("No, the answer is off-topic."), model="gpt-4o-mini")
    result = judge.judge(question="Q?", answer="A.")
    assert result.label == 0


def test_faithfulness_judge_formats_context_with_separators():
    judge = FaithfulnessJudge(client=_fake_openai_client("Yes"), model="gpt-4o-mini")
    prompt = judge.prompt(question="Q?", answer="A.", context=["chunk one", "chunk two"])
    assert "chunk one" in prompt and "chunk two" in prompt
    assert "---" in prompt  # context separator present
