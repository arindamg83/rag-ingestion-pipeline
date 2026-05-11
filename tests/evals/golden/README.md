# Golden Set — Methodology

The golden set is what the RAG eval suite measures against. Two files live here:

- `qa_pairs.jsonl` — questions paired with expected answers (and, where known, gold chunk IDs)
- `calibration.jsonl` — pre-labeled judge examples used to verify LLM-as-judge agreement before the suite is allowed to run

## `qa_pairs.jsonl` schema

One JSON object per line:

```json
{
  "id": "q001",
  "question": "What caused the 1202 program alarm during Apollo 11's descent?",
  "ground_truth": "Rendezvous radar leaving data in the LM guidance computer caused executive overflow alarms.",
  "gold_chunk_ids": ["sha256:abc...", "sha256:def..."],
  "tags": ["pdf", "lunar-descent"],
  "source": "human"
}
```

| Field | Required | Notes |
|---|---|---|
| `id` | yes | Unique within the file (`qNNN` for human, `synNNN` for synthetic) |
| `question` | yes | What a real user might ask |
| `ground_truth` | yes | The expected factual answer in your own words |
| `source` | yes | `"human"` (you wrote it) or `"synthetic"` (Ragas TestsetGenerator) |
| `gold_chunk_ids` | no | Chunk-IDs containing the answer; needed for retrieval metrics |
| `tags` | no | Free-form labels for slicing reports (e.g., `["pdf", "lunar-descent"]`) |

Eval tests that need `gold_chunk_ids` skip Q&A pairs that don't have them; you can backfill later.

## `calibration.jsonl` schema

Used by `tests/evals/scripts/calibrate_judges.py` to measure judge↔human agreement.
The suite refuses to run unless agreement ≥0.90.

```json
{
  "id": "cal001",
  "question": "What caused the 1202 program alarm?",
  "answer": "A rendezvous radar configuration error overloaded the LM computer.",
  "context": ["...chunk text...", "...chunk text..."],
  "metric": "faithfulness",
  "human_label": 1
}
```

| Field | Required | Notes |
|---|---|---|
| `id` | yes | `calNNN` |
| `question` | yes | The question that elicited the answer |
| `answer` | yes | A real or hypothetical generated answer |
| `context` | depends | List of retrieved chunk texts. Required for `metric=faithfulness`; ignored for `metric=answer_relevance` |
| `metric` | yes | `"faithfulness"` or `"answer_relevance"` |
| `human_label` | yes | `1` (pass) or `0` (fail) — your verdict |

Aim for ~50 examples total (~25 per metric), balanced positive/negative, with a handful of edge cases per metric so the judge has to think.

## Authoring rules

- Write questions a real user would ask, not trivia (e.g., not "what is the seventh word on page 14?").
- Each question should be answerable from `tests/evals/corpus/`.
- Diversify `tags` across modality (`pdf`, `audio`, `image`, `transcript`) and topic (`launch`, `descent`, `surface-ops`, `ascent`, `mission-control`).
- For multi-hop questions, list all gold chunk IDs.
- Mark every synthetic-gen output `source: "synthetic"`; spot-check ~20 and reject + regenerate the whole set if ≥10% are unusable.
- Hard rule: never let `human_label` be your guess. If you're not sure, drop the calibration row.

## Workflow for backfilling `gold_chunk_ids`

The corpus is ingested into OpenSearch with content-hash chunk IDs. To find gold IDs for a question you've written:

```python
# Example: find chunks containing a specific phrase
from opensearchpy._async.client import AsyncOpenSearch
import asyncio
async def find(phrase):
    c = AsyncOpenSearch(hosts=["http://localhost:9200"])
    try:
        res = await c.search(
            index="evals-apollo11-<sha>",
            body={"query": {"match_phrase": {"text": phrase}}, "_source": ["text"], "size": 3},
        )
        for hit in res["hits"]["hits"]:
            print(hit["_id"], hit["_source"]["text"][:100])
    finally:
        await c.close()
asyncio.run(find("1202 alarm"))
```

Copy the matching `_id`s into the `gold_chunk_ids` array of the Q&A entry.
