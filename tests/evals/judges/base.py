"""BaseJudge abstraction + helpers (system_version, cache_key, binary parser)."""
from __future__ import annotations
import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

_YES_RE = re.compile(r"\b(yes|true|faithful|relevant|correct)\b", re.IGNORECASE)
_NO_RE = re.compile(r"\b(no|false|unfaithful|irrelevant|incorrect|unsupported)\b", re.IGNORECASE)


def system_version(config: dict) -> str:
    """Deterministic hash of a system config dict — used as cache namespace."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def judge_cache_key(question_id: str, sys_version: str) -> str:
    """SHA-256 of (question_id, system_version) — stable cache key."""
    return hashlib.sha256(f"{question_id}:{sys_version}".encode()).hexdigest()


def parse_binary_response(text: str) -> int:
    """Parse an LLM judge response to 0|1. Raise ValueError on ambiguous output.

    Prefer the first word — the judge prompt mandates "Yes" or "No" first,
    so the reason text after it should not vote. Avoids false positives where
    a "No" verdict's reason mentions "relevant" / "faithful" and the parser's
    regex search counts that as a yes vote (real failure seen on q011).
    """
    stripped = text.strip()
    if stripped:
        first = stripped.split(None, 1)[0].rstrip(",.:;-").lower()
        if first in {"yes", "true"}:
            return 1
        if first in {"no", "false"}:
            return 0
    has_yes = bool(_YES_RE.search(text))
    has_no = bool(_NO_RE.search(text))
    if has_yes and not has_no:
        return 1
    if has_no and not has_yes:
        return 0
    raise ValueError(f"Ambiguous binary judge response: {text!r}")


@dataclass(frozen=True)
class Judgment:
    label: int               # 0 or 1
    raw_response: str
    cache_hit: bool


class BaseJudge(ABC):
    """Binary pass/fail LLM judge (per Hamel: no 1-5 scales)."""

    name: str  # e.g., "faithfulness"

    @abstractmethod
    def prompt(self, **kwargs) -> str: ...

    @abstractmethod
    def judge(self, **kwargs) -> Judgment: ...
