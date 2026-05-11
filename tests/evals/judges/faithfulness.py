"""Binary faithfulness judge: does the answer stay grounded in retrieved context?"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable

from openai import OpenAI

from tests.evals.judges.base import BaseJudge, Judgment, parse_binary_response

_PROMPT = """You are a strict grader for retrieval-augmented generation.

Decide whether the ANSWER is fully supported by the CONTEXT.
- "Yes" — every factual claim in the ANSWER appears in the CONTEXT.
- "No"  — the ANSWER contains any claim not present in the CONTEXT, or contradicts it.

Reply with exactly one word: Yes or No. Then a brief one-line reason.

QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
{answer}
"""


@dataclass
class FaithfulnessJudge(BaseJudge):
    client: OpenAI
    model: str
    name: str = "faithfulness"

    def prompt(self, *, question: str, answer: str, context: Iterable[str]) -> str:
        return _PROMPT.format(
            question=question,
            answer=answer,
            context="\n---\n".join(context),
        )

    def judge(self, *, question: str, answer: str, context: Iterable[str]) -> Judgment:
        prompt = self.prompt(question=question, answer=answer, context=context)
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        text = completion.choices[0].message.content
        return Judgment(label=parse_binary_response(text), raw_response=text, cache_hit=False)
