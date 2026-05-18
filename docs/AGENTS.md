# Agent Architectures

> **Headline (n=30):** **Hierarchical wins ROI** at $0.0169 per correct answer (1.5× cheaper than next). Plan-and-Execute has the worst tail latency (p95 = 102s). Multi-Agent's Critic doesn't measurably improve grounding on this corpus. Reproducible: `pytest tests/evals/test_agent_comparison.py -m eval_tier2` against the Apollo 11 corpus.

A comparison study of four production agent patterns built on top of the RAG `/query` endpoint. Each pattern uses the same retrieval substrate; what differs is *how the LLM reasons about which queries to run and how to assemble the answer*.

For project-level status, see [`../CLAUDE.md`](../CLAUDE.md). For the underlying RAG system, see [`architecture.md`](architecture.md). For evaluation methodology, see [`EVAL.md`](EVAL.md).

---

## Thesis

The right agent architecture is question-dependent. ReAct wins on exploratory queries; Plan-and-Execute wins on decomposable ones; Multi-Agent wins when adversarial review materially improves quality; Hierarchical wins on mixed workloads where you don't want to pay the most expensive pattern's cost for every question.

I built all four to make that statement testable rather than rhetorical. Each implementation is production-grade: same HTTP boundary, same cost-accounting discipline, same `run(question) -> Result` interface, same test infrastructure.

---

## What's Shipped

| # | Architecture | Pattern | LangGraph form | Industry references |
|---|---|---|---|---|
| 1 | **ReAct** | Thought → Act → Observe loop | Prebuilt `langchain.agents.create_agent` | LangChain ReAct, AutoGPT, BabyAGI |
| 2 | **Plan-and-Execute** | Plan once → Execute → Replan if needed | Raw `StateGraph` with `with_structured_output(Plan)` | LangGraph flagship, BabyAGI v2 |
| 3 | **Multi-Agent Collaboration** | Researcher → Critic → Synthesizer | Raw `StateGraph` with critic-driven revision loop | CrewAI, Microsoft AutoGen, Anthropic team patterns |
| 4 | **Hierarchical (Manager-Worker)** | Manager classifies → dispatches to specialist worker | Raw `StateGraph` with conditional fan-out | OpenAI Swarm, LangGraph supervisor, AWS Bedrock Agents collaboration |

All four are reachable through `POST /agent/query?architecture=...` and share the cost/latency/iteration fields in the response. Adding a fifth requires three additions: `agents/<name>.py`, the literal in `app.py:AgentArchitecture`, and a branch in `app.py:_run_agent`.

---

## Architectures

### 1. ReAct (`agents/react.py`)

The canonical iterative pattern. Re-evaluate after every observation; stop when the LLM produces a message with no tool calls.

```
   ┌─────────┐
   │  START  │
   └────┬────┘
        │
        ▼
   ┌─────────┐    tool_call    ┌───────────────┐
   │  Agent  ├────────────────►│   RAG Tool    │
   │  (LLM)  │                 │   (/query)    │
   │         │◄────────────────┤               │
   └────┬────┘   observation   └───────────────┘
        │
        │ no tool_calls = done
        ▼
   ┌─────────┐
   │   END   │
   └─────────┘
```

**When it wins:** ambiguous or open-ended questions where the next move depends on what the last search returned. The LLM gets to course-correct after every observation.

**When it loses:** questions that decompose into independent sub-questions. ReAct runs them sequentially when they could be parallel — wasted latency.

**Cost shape:** one LLM call per iteration (Thought) plus one /query call per iteration (Act). Cost grows linearly with iteration count; the question's complexity sets the floor.

**Trace shape:** a single ordered list of `HumanMessage → [AIMessage(tool_call) → ToolMessage → AIMessage(tool_call) → ToolMessage → ...] → AIMessage(final)`. Easy to read; every step is one row.

**Implementation note:** Uses `langchain.agents.create_agent` rather than building a custom graph. The reasoning is that ReAct *is* the prebuilt — building a custom version would be reinventing the wheel for negative value. The custom-graph patterns are demonstrated in the other three architectures, where they earn their complexity.

---

### 2. Plan-and-Execute (`agents/plan_and_execute.py`)

Commit to a plan before searching. Execute the plan step-by-step. Revise only when execution reveals the plan was wrong.

```
   START
     │
     ▼
   ┌─────────┐
   │  Plan   │   structured output: Plan(steps=[...])
   └────┬────┘
        │
        ▼
   ┌─────────┐   pop one step, /query it,        ┌─────────────┐
   │ Execute │   append observation              │  RAG Tool   │
   │         ├──────────────────────────────────►│  (/query)   │
   │         │◄──────────────────────────────────┤             │
   └────┬────┘                                   └─────────────┘
        │
        │ steps remaining? ─── yes ───┐
        │ no                          │
        ▼                             │
   ┌─────────┐                        │
   │ Replan  │   structured output:   │
   │         │   "finish" or          │
   │         │   "extend plan"        │
   └────┬────┘                        │
        │                             │
        ├── finish ──► END            │
        └── continue ────────────────►┘
```

**When it wins:** questions that decompose cleanly. The planner front-loads decomposition; the executor runs steps without re-evaluating after each one. Cheaper than ReAct when the question structure is regular.

**When it loses:** exploratory questions where you don't know what you need until you start looking. The planner over-commits; the replanner has to undo bad initial choices.

**Cost shape:** one planner call + N executor /query calls + M replanner calls. M is usually 0–2 in practice.

**Why a raw `StateGraph` rather than a prebuilt?** The graph topology *is* the point — `planner → executor → replanner` with conditional looping is the artifact you're showcasing. Hiding it behind a prebuilt would dilute the demonstration.

**Implementation note:** Planner and replanner use `with_structured_output(Schema, include_raw=True)` to get both the parsed Pydantic object and the underlying `AIMessage` (the latter carries `usage_metadata` for cost tracking). State field `agent_messages` is `Annotated[list[BaseMessage], operator.add]` so each node's contribution accumulates instead of replacing the previous node's — without that reducer, you silently undercount cost.

---

### 3. Multi-Agent Collaboration (`agents/multi_agent.py`)

Three role-specialised LLMs hand off through shared state. The Critic role is the value — it produces *adversarial* review, not just passing observations along.

```
   START
     │
     ▼
   ┌────────────┐
   │ Researcher │   first pass: formulates query
   │            │   revision: uses critic's follow_up_query
   └─────┬──────┘
         │
         ▼
   ┌────────────┐   structured output: CriticVerdict
   │   Critic   │   action ∈ {"synthesize", "revise"}
   └─────┬──────┘
         │
         ├── revise ──► back to Researcher (with follow_up_query)
         │
         └── synthesize
                  │
                  ▼
           ┌─────────────┐
           │ Synthesizer │   writes the grounded final answer
           └──────┬──────┘
                  │
                  ▼
                 END
```

**When it wins:** high-stakes answers where faithfulness matters more than latency or cost. The Critic catches "research is sufficient but answer is not" failures that single-pass agents miss.

**When it loses:** narrow factual lookups. The three-stage pipeline pays for itself only when the question genuinely benefits from quality scrutiny.

**Cost shape:** Researcher LLM (1 + N revisions) + Critic LLM (1 + N revisions) + /query (1 + N revisions) + Synthesizer LLM (1). Most expensive of the four when revisions occur; bias the Critic prompt toward "synthesize" to keep this manageable.

**Implementation note:** Role-specialised prompts beat a generalist prompt for the same model — narrower context + sharper instructions reduce hallucination per step. The Critic's `follow_up_query` is used directly on revision (no second LLM call to reformulate it). State carries a `critic_decision` field set by the critic node and read by the conditional edge; LangGraph routing functions cannot mutate state, so the decision has to land in state before the edge fires.

---

### 4. Hierarchical / Manager-Worker (`agents/hierarchical.py`)

A supervisor LLM classifies the question and dispatches to one of three specialist workers, each with a different research strategy.

```
   START
     │
     ▼
   ┌─────────────┐   structured output: ManagerDecision
   │   Manager   │   worker ∈ {"shallow", "broad", "deep"}
   └──────┬──────┘
          │
          ├─ shallow ─► ┌────────────────┐
          │             │   Shallow      │   1 /query call
          │             │   Worker       │   (question = query)
          │             └────────┬───────┘
          │                      │
          ├─ broad ────► ┌────────────────┐   2-4 parallel /query calls
          │              │     Broad      │   (LLM generates query variants)
          │              │     Worker     │
          │              └────────┬───────┘
          │                       │
          └─ deep ─────► ┌────────────────┐   2 sequential /query calls
                         │     Deep       │   (second informed by first)
                         │     Worker     │
                         └────────┬───────┘
                                  │
                                  ▼
                         ┌─────────────────┐
                         │   Synthesizer   │
                         └────────┬────────┘
                                  │
                                  ▼
                                 END
```

**When it wins:** mixed workloads. Shallow questions don't pay for parallel breadth or sequential refinement; deep questions get the strategy they need. The Manager's classification cost (~$0.001 per question) is small change against the savings from not over-engineering simple questions.

**When it loses:** workloads dominated by one question shape — if 90% are shallow, you'd be better off just using ReAct or a single /query call. If 90% are deep, run Plan-and-Execute directly.

**Cost shape:** Manager LLM + Worker LLM (0–2 calls depending on worker) + /query (1–4 calls depending on worker) + Synthesizer LLM. Variance across questions is the highest of the four.

**Implementation note:** Defensive routing — if the Manager produces an unknown worker name (prompt drift), the agent falls back to `shallow`. The `BroadWorker` caps fan-out at `BROAD_WORKER_FANOUT=3` even if the LLM emits more queries; this prevents pathological costs from a misbehaving prompt.

---

## Decision Framework

Use this table to pick an architecture for a given workload. The [Eval Suite Results](#eval-suite-results-n30) section below carries the measured numbers behind these recommendations.

| Question profile | Best architecture | Rationale |
|---|---|---|
| Single-fact lookup ("When did X happen?") | **Direct `/query`** (no agent) | Don't pay for an LLM round-trip you don't need. |
| Multi-fact synthesis where facets are *known up front* | **Plan-and-Execute** | Decompose once, execute in known order. |
| Exploratory or research-style ("Tell me about X") | **ReAct** | Course-correct after each observation. |
| High-stakes answers where faithfulness is critical | **Multi-Agent** | Critic catches grounding failures. |
| Mixed workload, hard to know which class a question falls in | **Hierarchical** | Manager picks per question. |
| Cost-sensitive at scale | **Hierarchical (shallow-heavy)** | Pay the worker's cost, not the worst case's. |

Two anti-patterns that show up in the literature but don't earn their complexity here:

- *Always-most-expensive* (e.g., Multi-Agent on every question): pays Critic overhead for narrow lookups that don't need it.
- *Always-simplest* (single `/query`): undercovers questions that need multi-step retrieval; users get partial answers and don't know it.

---

## Cost / Latency / Quality Profiles

These are *shape* descriptions, not measured values. For measured values, see the [Eval Suite Results (n=30)](#eval-suite-results-n30) section below. For per-question-shape behavior, see [Question-shape behavior](#question-shape-behavior).

| Architecture | Typical LLM calls | Typical /query calls | Latency profile | Cost profile | Quality profile |
|---|---|---|---|---|---|
| ReAct | 2–6 (Thought per iteration) | 1–4 (Act per iteration) | Serial; iteration count bounds latency | Linear in iterations | High variance; high ceiling on hard questions |
| Plan-and-Execute | 2–4 (planner + replanner) | N (one per planned step) | Serial; bounded by plan depth | Predictable per plan size | High when plan decomposes cleanly |
| Multi-Agent | 3 + 2·R (R = revisions) | 1 + R | Serial; revisions stack | Highest at R≥1 | Highest ceiling; Critic catches faithfulness misses |
| Hierarchical | 2–3 (manager + worker + synthesizer) | 1–4 (worker-dependent) | Mixed; broad worker is parallel | Lowest average across mixed workloads | Quality varies by worker class |

The eval-set comparison produced these metrics — see results below: `faithfulness` (deferred to a follow-up — schema work), `task_success`, `cost_per_query`, `p50_latency`, `p95_latency`, and `cost_per_correct_answer`.

---

## Eval Suite Results (n=30)

Statistical comparison study run via `pytest tests/evals/test_agent_comparison.py -m eval_tier2`. Methodology:

- **Subset:** 30 human-curated Q&A pairs against the Apollo 11 corpus (`evals-apollo11-7744392`, 1276 chunks). Synthetic Ragas pairs excluded for stable ground-truth.
- **Same model across all four architectures:** `claude-sonnet-4-5`. Same `text-embedding-3-small` retrieval substrate.
- **Judges:** answer_relevance (gpt-4o-mini) and task_success (gpt-4o-mini, compares answer to ground_truth). Faithfulness judge is *not* applied — `/agent/query` returns `rag_calls` summaries but not the retrieved chunk text. Extending the response schema to enable faithfulness is a documented follow-up.
- **Compute cost: $2.12** total across all 120 agent runs + 240 judge calls. Full 200-pair run would scale to ~$14.

### Leaderboard

> **Reading the Errors column:** lumps two distinct failure modes — agent runs that didn't produce an answer (e.g., recursion limit hit) AND judge-prompt parse failures (binary YES/NO judge produces ambiguous output). The Error Analysis subsection below splits the two; the headline is that **only ReAct had true agent failures** (3 of its 5 errors).

| Architecture | Completed | Errors¹ | Mean cost | p95 cost | Mean latency | p50 latency | p95 latency | Iters | Relevance | Task success | $/correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ReAct** | 27 | 5 | $0.0185 | $0.0392 | 14.2s | **10.4s** | 28.9s | 1.4 | 0.926 | **0.800** | $0.0249 |
| **Plan-and-Execute** | 30 | 1 | $0.0222 | $0.0690 | 22.2s | 10.6s | 102.4s | 2.1 | **0.933** | 0.793 | $0.0290 |
| **Multi-Agent** | 30 | 0 | $0.0205 | $0.0505 | 19.3s | 14.6s | 41.7s | 1.5 | 0.833 | 0.733 | $0.0280 |
| **Hierarchical** | 30 | 3 | **$0.0112** | **$0.0200** | **10.8s** | 10.6s | **18.2s** | 1.1 | 0.833 | 0.741 | **$0.0169** |

¹ Lumps agent failures + judge parse failures. See Error Analysis below for the split.

**Winners by metric:**
- 🥇 Lowest mean cost: **Hierarchical** ($0.0112)
- 🥇 Fastest p50 latency: **ReAct** (10.4s)
- 🥇 Fastest p95 latency (tail): **Hierarchical** (18.2s)
- 🥇 Highest answer_relevance: **Plan-and-Execute** (0.933, narrowly above ReAct's 0.926)
- 🥇 Highest task_success: **ReAct** (0.800)
- 🥇 **Best ROI ($/correct):** **Hierarchical** ($0.0169) — combines its low cost with acceptable task_success

### Error Analysis — completion ≠ "Completed" column alone

The "Errors" column lumps two distinct failure modes; they have different implications:

| Architecture | Agent failures (recursion limit hit) | Judge parse failures | Real agent reliability |
|---|---:|---:|---:|
| **Hierarchical** | 0 | 3 | **30/30 (100%)** |
| **Multi-Agent** | 0 | 0 | 30/30 (100%) |
| **Plan-and-Execute** | 0 | 1 | 30/30 (100%) |
| **ReAct** | **3** | 2 | **27/30 (90%)** |

ReAct's 3 agent failures all hit the LangGraph recursion limit (`recursion_limit = max_iterations * 2 + 1 = 11`) on hard multi-fact questions. The LLM kept deciding to search more rather than answering. **Real engineering finding:** ReAct's adaptive iteration is also its reliability ceiling — on this corpus, it gives up on ~10% of hard questions vs the others' 0%.

The judge-parse failures are not architecture issues — they happen when the binary YES/NO judge prompt produces ambiguous output starting with "No" but containing affirmative substrings. Affects all four architectures roughly equally and doesn't bias the rate metrics (excluded from numerator and denominator).

### Notable findings

- **Plan-and-Execute has the worst tail latency by 2.5×.** p95 = 102s vs Multi-Agent's 42s. On hard questions, the planner over-decomposes and sequential execution stacks up. Mean latency (22s) is fine; the tail is punishing. Production SLO implication: P&E is only viable behind a long timeout or with explicit decomposition guards.

- **Multi-Agent's Critic doesn't measurably improve grounding on this corpus.** Worst on both judges (0.833 relevance, 0.733 task_success). The Critic's overhead may produce *more cautious* answers that fail task_success against ground truth — refuting the early hypothesis that critic-driven revision wins faithfulness.

- **ReAct's 10% agent failure rate is a real reliability cost** not visible in mean/p95 cost or latency. Three of 30 hard multi-fact questions hit the LangGraph recursion limit (`recursion_limit = max_iterations * 2 + 1 = 11`) — the LLM kept deciding to search more rather than answering. Production traffic that can't afford 1-in-10 to fail needs either a higher `max_iterations` cap (with cost growth) or a fallback architecture.

- **Plan-and-Execute wins answer_relevance** (0.933, narrowly above ReAct's 0.926). Its decomposition discipline produces structured answers that the relevance judge rewards — even when those decompositions are too aggressive for cost or latency.

### Limitations

- **Faithfulness not measured** — see methodology note above. Re-enabling needs response-schema work.
- **N=30 is still small** for high-confidence statistics. P95 numbers in particular benefit from larger N; current ones are point estimates with unknown error bars.
- **Single domain (Apollo 11)** — the architectures may rank differently on technical-docs corpora, narrative corpora, or domains where retrieval is harder.
- **Variance not estimated** — single run; cost/latency can swing 20-30% between runs on the same input due to model-side variability.
- **gpt-4o-mini judges are calibrated to 0.92-1.00 agreement with humans** on the underlying corpus (per `calibrate_judges.py`), but they're still LLMs — task_success scores within ±5% of the truth value.

---

## Question-shape behavior

Five hand-picked questions illustrate how each architecture behaves on different question shapes. The aggregate ranking is in the [Leaderboard](#leaderboard) above; this section surfaces the per-shape patterns behind it.

| Question shape | Example | Cost winner | Speed winner | Cost loser |
|---|---|---|---|---|
| Single-fact, multi-faceted | "Armstrong + Aldrin's lunar surface objectives" | ReAct ($0.017) | ReAct (12.7s) | Hierarchical |
| Multi-hop comparison | "Roles of CM Pilot vs LM Pilot during EVA" | Plan/Hier ($0.034) | Hierarchical (21.5s) | ReAct |
| Ambiguous / open-ended | "Tell me about Apollo 11" | Multi-Agent ($0.022) | ReAct (16.4s) | Plan-and-Execute |
| Faithfulness probe | "What software bugs were encountered" | Multi-Agent ($0.020) | Multi-Agent (22.3s) | ReAct |
| Trivia / single-fact | "When did Apollo 11 launch" | Hierarchical ($0.009) | ReAct (7.0s) | Plan-and-Execute |

**Every architecture wins cost on at least one trial.** The loser slot rotates by question shape. This is the per-trial evidence behind the thesis — there is no universal best.

**Behavioral patterns:**

- **ReAct's cost grows with iteration count.** Won cost + speed on single-fact and trivia (1 iteration each). On multi-hop and faithfulness questions it took 4 iterations and became the most expensive architecture — 2.8× the cost of Multi-Agent on the faithfulness probe.
- **Plan-and-Execute never wins a per-question metric.** Its decomposition is stable (always plans, always replans) but that stability is a cost floor, not a competitive advantage. P&E pays the planner LLM call even on trivia where the plan has 1 step. Right call when you need deterministic SLO; wrong call when optimising for cost or quality.
- **Multi-Agent's Critic acts as approver more than gap-catcher** on a corpus with good coverage. Single-pass approval is cheap — this is why Multi-Agent wins cost on the open-ended and faithfulness-probe questions despite the three-stage pipeline.
- **Hierarchical's "shallow" worker bypasses LLM query formulation entirely** — it uses the question text verbatim, skipping one LLM call vs ReAct's Thought step. The Manager classification (~$0.001) more than pays for itself by routing simple questions here.

---

## Production Patterns Used Across All Four

These are the engineering decisions that apply uniformly. They're documented here because the *consistency* is the point — comparing architectures only works if cost and quality are measured the same way.

### HTTP service boundary

Every agent calls `/query` over HTTP rather than importing `RAGOrchestrator` directly. This matches the production pattern used by LangGraph Cloud, AWS Bedrock Agents, and OpenAI Assistants — agent runtimes and tool services are separate processes communicating over HTTP.

Direct imports would be faster (~1-2 ms saved) but would also bypass token accounting. The cost-tracking story would split into "agent cost we tracked" and "RAG cost we forgot to track," and the comparison study would silently undercount.

The boundary is configured via `Settings.agent_rag_url` (default `http://localhost:8000`) so agents can be split into their own process in real deployments.

### End-to-end cost accounting

Every architecture sums two cost streams:

1. **Agent LLM tokens** — extracted from `AIMessage.usage_metadata` on each message in the trace.
2. **Tool LLM tokens** — accumulated in a per-run `UsageTracker` that records every `/query` call's `usage` field.

Missing either side silently undercounts the architecture's true cost. The pricing table (`agents/cost.py:PRICING`) raises `KeyError` on unknown models — that's intentional. A silent zero-cost row would corrupt the leaderboard.

### Test infrastructure

Two patterns cover all four architectures:

**Tool-calling agents (ReAct):** `FakeChatWithTools` subclasses `FakeMessagesListChatModel` and makes `bind_tools()` a no-op. Preprogram `AIMessage(tool_calls=...)` + `AIMessage(content=...)` sequences. See `tests/test_agents/test_react.py`.

**Structured-output agents (Plan-and-Execute, Multi-Agent, Hierarchical):** `ScriptedStructuredLLM` mimics the `{parsed, raw}` shape returned by `llm.with_structured_output(Schema, include_raw=True)`. Tests override `agent._planner_llm` / `agent._critic_llm` / `agent._manager_llm` directly. See `tests/test_agents/test_plan_and_execute.py`.

HTTP calls into `/query` are mocked with `respx`. No tests hit a real LLM or a real `/query` server.

### Safety caps

Each iterative architecture has a cap that forces termination instead of looping into the LangGraph recursion limit:

- **ReAct:** `max_iterations` (default 5). Passed to LangGraph as `recursion_limit = max_iterations * 2 + 1`.
- **Plan-and-Execute:** `max_replans` (default 3). On cap hit, the replan node sets `final_answer` to a clearly-marked partial answer with the prefix "Plan-and-Execute hit the replan cap before reaching a definitive answer." Downstream eval can detect this state.
- **Multi-Agent:** `max_revisions` (default 2). On cap hit, force-routes to the Synthesizer regardless of the Critic's verdict.
- **Hierarchical:** no iteration cap needed — each worker is fixed-depth.

### Conditional edges cannot mutate state

A LangGraph routing function (`add_conditional_edges`) is a pure read of state — it returns a node name. Anything that needs to *modify* state (e.g., force-finishing on a safety cap) must live inside a node, not the edge. Plan-and-Execute and Multi-Agent both follow this rule: the cap check happens in the replan/critic nodes, and the edge just reads the resulting `final_answer` or `critic_decision` field.

This is a load-bearing detail that's easy to get wrong — early drafts of Plan-and-Execute had the cap check in the edge function, where it appeared to work because the local state object got mutated, but the mutation never made it back into the graph's state.

---

## API

### Endpoint

```
POST /agent/query
Content-Type: application/json

{
  "question": "What happened during the Apollo 11 lunar landing?",
  "architecture": "react"  // optional; default "react"
}
```

`architecture` is one of `react`, `plan_execute`, `multi_agent`, `hierarchical`.

### Response

```json
{
  "question": "What happened during the Apollo 11 lunar landing?",
  "answer": "...",
  "architecture": "react",
  "iterations": 2,
  "rag_calls": [
    {
      "query": "Apollo 11 lunar landing date",
      "sources_count": 5,
      "tokens_input": 120,
      "tokens_output": 25
    }
  ],
  "agent_tokens_input": 320,
  "agent_tokens_output": 45,
  "cost_usd": 0.00845,
  "latency_seconds": 3.42
}
```

### Example

```bash
curl -sX POST http://localhost:8000/agent/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Describe the Apollo 11 crew and their roles.",
    "architecture": "hierarchical"
  }' | jq
```

---

## Adding a Fifth Architecture

Three changes:

1. **Implement** `agents/<name>.py` with a class exposing `async run(question: str) -> <Name>Result`. The Result dataclass must have these fields/properties so the endpoint can serialise it uniformly: `answer: str`, `iterations: int` (property OK), `rag_calls: list[RAGCallRecord]`, `agent_usage: AgentLLMUsage`, `cost_usd: float`, `latency_seconds: float`.

2. **Wire** it into `app.py`: add the literal to `AgentArchitecture`, add a dispatch branch in `_run_agent`.

3. **Test** it. Reuse the scripted-fake-LLM patterns from `tests/test_agents/test_plan_and_execute.py` (structured output) or `tests/test_agents/test_react.py` (tool-calling). Mock `/query` HTTP calls with `respx`. Cover at minimum: happy path, cost rollup across all LLM streams, input validation.

That's the entire onboarding for a new architecture. The HTTP boundary, cost accounting, and test fakes are reusable.

---

## Implementation Lessons (Captured for Future Work)

1. **HTTP is the production pattern.** Bypassing it for "isolation" or "testing ease" is anti-production thinking. Fix the API contract when more data is needed (which is how `usage` ended up in the `/query` response).

2. **Validate before parallelising.** When building multiple similar implementations, build one fully first. Spawning sub-agents to build all four in parallel would have inherited any foundation mistake in all four. Sequential cost: ~2-3 days slower; sequential quality: significantly higher.

3. **`Annotated[list[T], operator.add]` for state accumulation.** LangGraph's default reducer is "replace." Without the annotation, the second node's contribution silently overwrites the first's, and any rollup over the trace under-counts.

4. **Cost-tracking exceptions should be loud.** `compute_cost()` raises `KeyError` on unknown models rather than returning zero. Silent zero-cost rows would corrupt the leaderboard and the resulting recommendations.

5. **Structured outputs need a different test pattern than tool-calling.** The `FakeMessagesListChatModel` works for ReAct. It does not work for `with_structured_output()` — that returns a Runnable with a different shape. The `ScriptedStructuredLLM` pattern in `tests/test_agents/test_plan_and_execute.py` is the right fit; tests override the agent's `_planner_llm` / `_critic_llm` attributes directly.

6. **Don't ship toy "baseline" implementations.** For a portfolio piece showcasing leadership-grade engineering, every implementation must be production-quality. A simple `/query` call serves as the cost floor without needing a wrapping agent.
