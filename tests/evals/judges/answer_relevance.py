"""Binary answer-relevance judge: does the answer address the question?"""
from __future__ import annotations
from dataclasses import dataclass

from openai import OpenAI

from tests.evals.judges.base import BaseJudge, Judgment, parse_binary_response

_PROMPT = """You are evaluating whether an ANSWER directly addresses a QUESTION.

- "Yes" — the ANSWER attempts to answer what was asked, even if imperfectly.
- "No"  — the ANSWER is off-topic, evasive, or refuses to engage.

Ignore factual correctness for this judgment. Only assess relevance.

Reply with exactly one word: Yes or No. Then a brief one-line reason.

QUESTION:
{question}

ANSWER:
{answer}
"""


@dataclass
class AnswerRelevanceJudge(BaseJudge):
    client: OpenAI
    model: str
    name: str = "answer_relevance"

    def prompt(self, *, question: str, answer: str) -> str:
        return _PROMPT.format(question=question, answer=answer)

    def judge(self, *, question: str, answer: str) -> Judgment:
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": self.prompt(question=question, answer=answer)}],
            temperature=0,
        )
        text = completion.choices[0].message.content
        return Judgment(label=parse_binary_response(text), raw_response=text, cache_hit=False)
