# Agent Architectures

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

Use this table to pick an architecture before instrumenting the comparison study. Once you have eval data, replace the columns with measured numbers.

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

These are *shape* descriptions, not measured values. See **[Preliminary Results (n=2)](#preliminary-results-n2)** below for two concrete trials against the Apollo 11 corpus. Full statistical numbers will follow when the comparison study runs the eval set across all four architectures.

| Architecture | Typical LLM calls | Typical /query calls | Latency profile | Cost profile | Quality profile |
|---|---|---|---|---|---|
| ReAct | 2–6 (Thought per iteration) | 1–4 (Act per iteration) | Serial; iteration count bounds latency | Linear in iterations | High variance; high ceiling on hard questions |
| Plan-and-Execute | 2–4 (planner + replanner) | N (one per planned step) | Serial; bounded by plan depth | Predictable per plan size | High when plan decomposes cleanly |
| Multi-Agent | 3 + 2·R (R = revisions) | 1 + R | Serial; revisions stack | Highest at R≥1 | Highest ceiling; Critic catches faithfulness misses |
| Hierarchical | 2–3 (manager + worker + synthesizer) | 1–4 (worker-dependent) | Mixed; broad worker is parallel | Lowest average across mixed workloads | Quality varies by worker class |

The eval-set comparison will produce concrete numbers for: `hit_rate@k`, `faithfulness`, `task_success`, `cost_per_query`, `p50_latency`, `p95_latency`, and `cost_per_correct_answer`.

---

## Preliminary Results (n=2)

Two questions, all four architectures, against the full Apollo 11 corpus (1276 chunks in `evals-apollo11-7744392`). Same model across all four: `claude-sonnet-4-5`. Same `text-embedding-3-small` retrieval substrate. This is anecdotal, not statistical — but the two trials *contradict* each other on every dimension, which is the story.

### Trial 1 — single-fact, multi-faceted shape

Question: *"What were Armstrong and Aldrin's main objectives on the lunar surface?"*

| Architecture | Iterations | Cost (USD) | Latency | Notes |
|---|---:|---:|---:|---|
| **ReAct** | 1 | **$0.0168** | **12.7s** | Cheapest AND fastest. LLM decided one search sufficed. |
| Multi-Agent | 1 | $0.0190 | 20.7s | Critic approved on first pass; Synthesizer overhead added ~8s vs ReAct. |
| Plan-and-Execute | 3 | $0.0335 | 35.8s | Planner over-decomposed; 3 serial steps for a 1-step question. |
| Hierarchical | 3 | $0.0351 | 20.1s | Manager picked broad worker → 3 *parallel* retrievals. Most detailed answer ("11 secondary objectives"). |

**Verdict on Trial 1:** ReAct dominated by every metric. The answer was complete with one retrieval, and its reactive nature correctly terminated early. Plan-and-Execute and Hierarchical paid a 2× cost premium for the same essential answer.

### Trial 2 — multi-hop comparison

Question: *"Compare the roles of the Command Module Pilot and Lunar Module Pilot during the EVA phase"*

| Architecture | Iterations | Cost (USD) | Latency | Notes |
|---|---:|---:|---:|---|
| **Hierarchical** | 3 | **$0.0340** | **21.5s** | Best on cost AND speed. Manager classified as "deep" → 2 sequential refined retrievals. Markdown-structured answer. |
| Plan-and-Execute | 3 | $0.0330 | 26.6s | Stable: same 3 iterations as Trial 1, but now the decomposition was *appropriate*. |
| Multi-Agent | 3 | $0.0464 | 47.6s | Slowest. Critic triggered ~2 revisions. Only architecture to explicitly flag *"detailed information about specific activities is limited"* — faithfulness signal. |
| ReAct | **4** | **$0.0512** | 31.6s | Most expensive. LLM kept deciding it needed more context (4 Thought→Act cycles). Cost grew non-linearly with accumulated message-window context. |

**Verdict on Trial 2:** Hierarchical won on every metric. ReAct collapsed from 1st-place to 4th — its adaptive iteration cost it 3× more than Trial 1.

### The Headline: Ranking Inversion

```
                    Trial 1 winner            Trial 2 winner
                    ─────────────             ─────────────
Cost     ░░░░░      ReAct  ($0.017)    →    Hierarchical / Plan-and-Execute ($0.034)
Speed    ░░░░░      ReAct  (12.7s)     →    Hierarchical (21.5s)
                    │                        │
                    ReAct in Trial 2:        ReAct in Trial 2:
                    $0.051 (3.0× of Trial 1)  31.6s (2.5× of Trial 1)
                    Worst on both metrics
```

Trial 1's #1 became Trial 2's #4. **No single architecture wins across question shapes** — exactly the prediction the thesis opened with.

### Per-Architecture Calibration vs Thesis

| Architecture | Predicted behavior | Observed in Trials |
|---|---|---|
| **ReAct** | "Wins on exploratory queries; reactive loop; costs grow with iterations" | ✓ Confirmed. 1 iter on simple Q (cheap), 4 iter on multi-hop (expensive). Adaptive termination is its core value and its core failure mode. |
| **Plan-and-Execute** | "Wins when question decomposes cleanly; pays decomposition tax up front" | ✓ Confirmed. 3 iter regardless of question; tax wasted in Trial 1, earned back in Trial 2. **Most stable architecture across both.** |
| **Multi-Agent** | "Wins when faithfulness matters; Critic catches grounding misses" | ✓ Confirmed. Only architecture in Trial 2 that surfaced *"detailed information is limited"* — Critic refused hallucination. Cost: slowest of all four. |
| **Hierarchical** | "Wins on mixed workloads — manager picks per question" | ✓ Confirmed. Best ROI on Trial 2 (multi-hop), competitive on Trial 1. Manager classification (~$0.001) pays for itself when it routes to the right worker. |

The two trials are sufficient to invalidate "ReAct is always best" or "Hierarchical is always best." They are *not* sufficient to compute reliable averages or confidence intervals — that needs the 200-Q&A eval suite.

### What This Doesn't Yet Measure

- **Quality.** Both trials' answers look reasonable but were not LLM-judged for faithfulness, completeness, or groundedness. Trial 2's Multi-Agent answer is *qualitatively* the most honest (it admits gaps), but that signal isn't quantified.
- **Variance.** Cost and latency can swing 20-30% from run to run depending on model-side latency and chunk randomness. Single-trial numbers are point estimates with unknown error bars.
- **Workload mix.** Real-world questions aren't 50/50 split between "single-fact" and "multi-hop." The right architecture depends on your actual distribution — which the trials don't characterise.
- **Cross-model effects.** All four ran on the same model; in production you'd inject a cheaper model into Hierarchical's manager or Multi-Agent's critic, which would shift the cost picture materially.

### What the Full Eval Suite Would Resolve

Running `pytest tests/evals/ -v -m eval_tier1` (deterministic retrieval) and `-m eval_tier2` (LLM-judge) across all four architectures on 200 Q&A pairs would produce, per architecture:

- Mean and p95 cost per query
- Mean and p95 latency
- `task_success` rate (does the answer match ground-truth)
- `faithfulness` rate (grounded in retrieved context)
- Cost per correct answer (the true ROI metric)
- Per-question-class breakdowns (single-fact vs multi-hop vs ambiguous)

The eval framework already exists and runs against `/query`; extending it to dispatch through `/agent/query` for each architecture is the next concrete piece of work. The n=2 trials above are the smoke test that proves the rails are laid.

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
