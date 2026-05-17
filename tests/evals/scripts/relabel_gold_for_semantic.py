"""Re-map gold_chunk_ids from one chunker's index to another's.

When swapping chunkers (e.g. recursive → semantic), every chunk_id changes
because the format is ``{document_sha}-{chunk_index}`` and re-chunking
re-indexes from 0 against new boundaries. The 30 human-curated gold_chunk_ids
in ``qa_pairs.jsonl`` would all miss → Tier 1 collapses to ~0.

This script fixes that without re-labeling by hand: for each old gold chunk,
fetch its text from the source index and find the new chunk(s) whose text
contains it (after whitespace normalization). If a recursive chunk straddles
two semantic chunks, both new chunks are recorded.

Usage:
  python -m tests.evals.scripts.relabel_gold_for_semantic \\
      --source-index evals-apollo11-7744392 \\
      --target-index evals-apollo11-semantic-1 \\
      --out tests/evals/golden/qa_pairs_semantic.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from opensearchpy import OpenSearch

GOLDEN_IN = Path(__file__).parent.parent / "golden" / "qa_pairs.jsonl"


def _norm(text: str) -> str:
    """Collapse whitespace + lowercase for boundary-insensitive matching."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _windows(text: str, window_words: int = 8, stride_words: int = 5) -> list[str]:
    """Sliding word-aligned windows of `text` for match_phrase queries.

    A recursive gold chunk may be longer than any single semantic chunk
    (semantic = topic-aware boundaries, often smaller), so searching for
    the whole text as one phrase returns nothing. Word-aligned windows
    avoid the partial-token problem that character windows hit at boundaries.
    Any semantic chunk hitting any window is part of the source span.
    """
    words = text.split()
    if len(words) <= window_words:
        return [text]
    return [
        " ".join(words[i : i + window_words])
        for i in range(0, len(words) - window_words + 1, stride_words)
    ]


def _find_overlapping_chunks(
    client: OpenSearch,
    target_index: str,
    document_id: str,
    source_text: str,
) -> list[str]:
    """Return chunk_ids of any target chunks that share text with source_text.

    All sliding windows go into one bool.should — match_phrase hits on any
    window mean the chunk overlaps the source span. Handles the case where
    the source chunk spans many smaller target chunks AND the case where it
    sits inside one larger target chunk.
    """
    windows = _windows(source_text)
    resp = client.search(
        index=target_index,
        body={
            "query": {
                "bool": {
                    "must": [{"term": {"document_id": document_id}}],
                    "should": [{"match_phrase": {"text": w}} for w in windows],
                    "minimum_should_match": 1,
                }
            },
            "size": 50,
            "_source": ["chunk_id"],
        },
    )
    return [hit["_source"]["chunk_id"] for hit in resp["hits"]["hits"]]


def relabel(
    client: OpenSearch,
    source_index: str,
    target_index: str,
    pairs: list[dict],
) -> tuple[list[dict], list[tuple[str, str]]]:
    """Return (relabeled_pairs, unmatched_warnings)."""
    needed_ids = {cid for p in pairs for cid in p.get("gold_chunk_ids", [])}

    # One round-trip for all gold-chunk texts.
    mget_resp = client.mget(index=source_index, body={"ids": list(needed_ids)})
    old_texts: dict[str, str] = {
        doc["_id"]: doc["_source"]["text"] for doc in mget_resp["docs"] if doc.get("found")
    }

    old_to_new: dict[str, list[str]] = {}
    warnings: list[tuple[str, str]] = []
    for cid, text in old_texts.items():
        document_id = cid.rsplit("-", 1)[0]
        matches = _find_overlapping_chunks(client, target_index, document_id, text)
        if not matches:
            warnings.append((cid, f"no semantic chunk overlaps text from {cid}"))
        old_to_new[cid] = matches

    relabeled: list[dict] = []
    for p in pairs:
        new_p = dict(p)
        old_gold = p.get("gold_chunk_ids", [])
        if old_gold:
            new_gold: list[str] = []
            for old_cid in old_gold:
                new_gold.extend(old_to_new.get(old_cid, []))
            new_p["gold_chunk_ids"] = list(dict.fromkeys(new_gold))
        relabeled.append(new_p)
    return relabeled, warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-index", required=True, help="index that contains original gold chunk_ids")
    parser.add_argument("--target-index", required=True, help="index with the new chunks to map onto")
    parser.add_argument("--in", dest="input", type=Path, default=GOLDEN_IN, help="qa_pairs.jsonl path")
    parser.add_argument("--out", type=Path, required=True, help="output qa_pairs file")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=9200)
    args = parser.parse_args(argv)

    client = OpenSearch(hosts=[{"host": args.host, "port": args.port}])
    pairs = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]

    relabeled, warnings = relabel(client, args.source_index, args.target_index, pairs)

    args.out.write_text("\n".join(json.dumps(p) for p in relabeled) + "\n")

    n_with_gold = sum(1 for p in relabeled if p.get("gold_chunk_ids"))
    print(f"OK: wrote {args.out} ({len(relabeled)} pairs, {n_with_gold} with gold)", file=sys.stderr)
    if warnings:
        print(f"WARNINGS ({len(warnings)}):", file=sys.stderr)
        for cid, msg in warnings:
            print(f"  {cid}: {msg}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
