"""Deterministic retrieval metrics. No LLM calls, no I/O.

Each takes:
  - retrieved: list of chunk_ids in retrieval order
  - gold:      set of gold chunk_ids
  - k:         optional cutoff
"""
from __future__ import annotations


def hit_rate_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """1.0 if any gold chunk appears in top-k retrieval, else 0.0."""
    return 1.0 if any(c in gold for c in retrieved[:k]) else 0.0


def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """Fraction of gold chunks that appear in top-k retrieval."""
    if not gold:
        return 0.0
    return len(set(retrieved[:k]) & gold) / len(gold)


def mrr(retrieved: list[str], gold: set[str]) -> float:
    """Reciprocal rank of the FIRST gold chunk in retrieval (1.0 if rank-1)."""
    for i, c in enumerate(retrieved, start=1):
        if c in gold:
            return 1.0 / i
    return 0.0


def context_precision(retrieved: list[str], gold: set[str]) -> float:
    """Average precision over the positions where a gold chunk is hit.

    Reflects how highly-ranked the gold chunks are. Hits in top positions
    score near 1.0; hits at deep ranks score lower.
    """
    if not retrieved:
        return 0.0
    hits = 0
    precisions: list[float] = []
    for i, c in enumerate(retrieved, start=1):
        if c in gold:
            hits += 1
            precisions.append(hits / i)
    if not precisions:
        return 0.0
    return sum(precisions) / len(precisions)
