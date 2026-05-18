"""Per-question retrieval diagnostic.

For each of the 30 human-labeled Q&A pairs:
  - Call /query (default k=10, configurable via --k), record retrieved chunk_ids
  - Compute hit_rate (any gold in top 10)
  - Pull both gold + retrieved chunk *texts*
  - Score the answer with the same task_success judge used in Tier 2

Bucket each row:
  A: hit + task_success → system works
  B: hit + ¬task_success → generation issue (retrieval was fine)
  C: ¬hit + task_success → retrieval "missed" the labeled gold but the
     answer is still correct, meaning the gold labels are too narrow
  D: ¬hit + ¬task_success → real failure

If C dominates the misses, low hit_rate is mostly a labeling artifact.

Usage:
  python -m tests.evals.scripts.diagnose_retrieval --out diag.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from openai import OpenAI
from opensearchpy import OpenSearch

from rag_pipeline.app import create_app
from rag_pipeline.config import Settings, settings as _global_settings
from tests.evals.golden._schema import load_qa_pairs
from tests.evals.test_end_to_end import TaskSuccessJudge

GOLDEN = Path(__file__).parent.parent / "golden" / "qa_pairs.jsonl"
# Mirror the env-var pattern used by tests/evals/conftest.py — pinned default
# so re-runs against the canonical eval index stay reproducible, overridable
# via EVAL_INDEX_SHA or --index for ad-hoc runs against a different commit.
_DEFAULT_EVAL_INDEX = f"evals-apollo11-{os.getenv('EVAL_INDEX_SHA', '7744392')}"


def fetch_text(client: OpenSearch, index: str, chunk_id: str) -> str:
    try:
        doc = client.get(index=index, id=chunk_id)
        return doc["_source"]["text"]
    except Exception as e:  # noqa: BLE001 — surface but don't abort
        return f"<fetch error: {e}>"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index", default=_DEFAULT_EVAL_INDEX)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--retrieval-mode", choices=["dense", "hybrid"], default="dense")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    pairs = [p for p in load_qa_pairs(GOLDEN) if p.gold_chunk_ids and p.source == "human"]

    settings = Settings(opensearch_index=args.index, retrieval_mode=args.retrieval_mode)
    app = create_app(app_settings=settings)
    os_client = OpenSearch(hosts=[{"host": "localhost", "port": 9200}])
    judge = TaskSuccessJudge(
        client=OpenAI(api_key=_global_settings.openai_api_key), model="gpt-4o-mini"
    )

    rows: list[dict] = []
    counts = {"A": 0, "B": 0, "C": 0, "D": 0}

    with TestClient(app) as http:
        for pair in pairs:
            res = http.post("/query", json={"query": pair.question, "k": args.k})
            body = res.json()
            answer = body.get("answer", "")
            retrieved_ids = [s["chunk_id"] for s in body.get("sources", [])]
            retrieved_texts = [s.get("text", "") for s in body.get("sources", [])]

            gold = set(pair.gold_chunk_ids)
            hit = any(rid in gold for rid in retrieved_ids)

            try:
                success = bool(
                    judge.judge(
                        question=pair.question,
                        ground_truth=pair.ground_truth,
                        answer=answer,
                    ).label
                )
            except ValueError:
                success = False  # judge couldn't parse — treat as failure for bucketing

            if hit and success:
                bucket = "A"
            elif hit and not success:
                bucket = "B"
            elif not hit and success:
                bucket = "C"
            else:
                bucket = "D"
            counts[bucket] += 1

            gold_texts = {cid: fetch_text(os_client, args.index, cid) for cid in gold}

            rows.append({
                "id": pair.id,
                "question": pair.question,
                "ground_truth": pair.ground_truth,
                "answer": answer,
                "bucket": bucket,
                "hit": hit,
                "task_success": success,
                "gold_chunk_ids": list(gold),
                "gold_chunk_texts": gold_texts,
                "retrieved_chunk_ids": retrieved_ids,
                "retrieved_chunk_texts": retrieved_texts,
            })

    config = {
        "k": args.k,
        "retrieval_mode": args.retrieval_mode,
        "index": args.index,
    }
    args.out.write_text(json.dumps({"config": config, "counts": counts, "rows": rows}, indent=2))
    print(f"Counts: {counts}", file=sys.stderr)
    print(f"Wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
