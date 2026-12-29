# InsightForge

**A multi-agent AI data analyst.** Ask a business question in plain English. A team of LLM agents (Claude, or open models on Groq) plans the analysis, writes and runs SQL against a real database, has each result re-checked by an independent reviewer agent, and produces an executive report with charts. Every number in the report can be traced back to a query.

A real run on Groq's free tier (GPT-OSS-20B planner and analysts, Qwen3.8-27B reviewer and writer), with long lines trimmed:

```
$ insightforge ask "Why did North region revenue in the second half of 2025 fall compared with the same period of 2024, while the other regions grew?"
  · planning
  ·   T1: What is the net revenue for the North region in the second half of 2025 … and how does it compare …
  ·   T2: What is the return_rate for the North region in the second half of 2025 versus the second half of 2024 …
  ·   T3: What is the average discount_rate per delivered order in the North region …
  ·   T4: What is the average shipping_days for delivered orders in the North region …
  · [analyst] waiting ~60s for the openai/gpt-oss-20b rate limit
  · [T1] verified ✓
  · [T3] verified ✓
  · [T2] verified ✓
  · [T4] verified ✓
  · writing report

North region revenue fell in the second half of 2025 because of a sharp deterioration in shipping
speed, while discounts and return rates did not drive the decline. …
  2. Average shipping time for North region orders more than doubled, rising from 3.49 days in 2024
     to 7.52 days in 2025 … approximately 4 days slower than the 3.51-day average of all other regions
  3. Ruled out - discounting: the weighted-average discount rate actually decreased in North …
  4. Ruled out - return rates: … remained 0.92 percentage points lower than the 7.0% average of all other regions

4/4 sub-questions verified · 0 revision(s) · 22 queries · 37 model calls · $0.025 · 907.4s · grounding 27/28
```

Every figure in that report matches an independent recomputation against the database. The one number the grounding check flagged (0.28) is a difference the writer worked out itself rather than taking from a query; the report marks it. The cost line is what the same tokens would cost at Groq's paid prices; the free tier charges nothing.

**Two providers, one codebase:** Claude via the Anthropic SDK, or open models (GPT-OSS, Qwen) on **Groq's free tier**. **No agent framework:** the agent loop, orchestration, verification and tracing are plain, readable Python.

---

## Architecture

```mermaid
flowchart LR
    Q[Question] --> P[Planner<br/><i>structured output</i>]
    P -->|1-4 self-contained<br/>sub-questions| A1[Analyst T1]
    P --> A2[Analyst T2]
    P --> A3[Analyst Tn]
    subgraph parallel["parallel, bounded by a semaphore"]
      A1 --> V1[Verifier T1]
      A2 --> V2[Verifier T2]
      A3 --> V3[Verifier Tn]
      V1 -.fail + feedback.-> A1
    end
    V1 & V2 & V3 --> C[Charts<br/><i>from stored query rows</i>]
    C --> W[Writer<br/><i>structured output</i>]
    W --> G[Grounding check] --> R[report.md · result.json · trace.jsonl]
    DB[(SQLite<br/>read-only)] --- A1 & A2 & A3 & V1 & V2 & V3
```

| Agent | Job | Tools | Output |
|---|---|---|---|
| **Planner** | Breaks the question into 1-4 self-contained sub-questions; for "why" questions, one sub-question per plausible driver | none | `Plan` (Pydantic, structured outputs) |
| **Analyst** | Answers one sub-question with SQL | `run_sql`, `submit_finding` | `Finding`, citing the query IDs that back it |
| **Verifier** | Recomputes the headline number *blind* (before seeing the analyst's SQL), then inspects the analyst's queries if the results disagree | `run_sql`, `inspect_query`, `submit_verdict` | `Verdict` (pass/fail + actionable issues) |
| **Writer** | Turns verified findings into an executive report; may only use numbers from findings | none | `Report` (structured outputs) |

A rejected finding goes back to the analyst with the reviewer's issues for one revision (configurable), then is verified again.

## Engineering highlights

- **Grounded by construction.** Every query runs through the harness and is stored under an ID (`Q7`). A finding must cite IDs of the analyst's *own successful* queries, or the submission is rejected and sent back as a tool error. Charts are drawn from the stored rows, so a chart can't show a number no query returned.
- **Hallucination check on the final report.** Every number in the report text is extracted and matched, allowing for rounding, `1.2M`/`45%` formats and fraction-vs-percent, against query results. The report shows the score (e.g. `14/14 numbers traced to query results`) and lists any numbers it couldn't match.
- **Blind verification.** The verifier computes its own answer before it may look at the analyst's SQL, which reduces anchoring on the analyst's mistakes (join fan-out, wrong status filter, wrong date window).
- **Defense in depth for model-written SQL.** The database is opened read-only, a static check allows exactly one `SELECT`/`WITH` statement, an SQLite authorizer denies writes, `ATTACH` and `PRAGMA` even inside CTEs, a progress handler kills runaway queries, and results are capped at a maximum row count.
- **A semantic layer.** Metric definitions (net revenue, margin, return rate, AOV) live in one docs file that goes into every agent's prompt, so parallel agents don't each invent their own definition of "revenue".
- **Cost and reliability controls.** A hard per-run USD budget is checked before every model call. If it runs out, the run degrades to a deterministic report instead of crashing. Prompt caching keeps system prompts byte-stable and caches the conversation tail in tool loops. Server-side refusal fallbacks are enabled. Each role has its own model and effort setting, and a `TaskGroup` cancels sibling agents on API errors.
- **Honest about gaps.** The orchestrator, not the writer model, adds a caveat listing every sub-question that failed or was rejected. The writer may claim a cause only when a verified finding shows it, and must say "not established" otherwise.
- **Runs on free open models too.** The Groq backend translates the agents' message format to OpenAI-style chat completions. It paces calls with a token bucket matched to Groq's metering, trims long tool transcripts to fit small context budgets, and puts the reviewer on a different model family (Qwen) from the analysts (GPT-OSS).
- **Observability.** Every model call (tokens, cache hits, cost, latency, stop reason), SQL query, rejected submission and verdict is written to `trace.jsonl`.
- **Evaluated, not just demoed.** An eval harness compares the multi-agent pipeline with a single-agent baseline (same model, same tools) on accuracy, cost and latency (see below).
- **Tested offline.** 37 tests, including end-to-end pipeline tests against the real database with a scripted fake model (revision loop, ungrounded-evidence rejection, budget exhaustion, parallel fan-out). CI runs them with no API key.

## Quickstart

```bash
git clone https://github.com/Atomic00725/insightforge.git && cd insightforge
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Pick a provider:

```bash
export GROQ_API_KEY=...          # free: console.groq.com -> API Keys (open models)
```

```bash
ant auth login                   # or export ANTHROPIC_API_KEY=... (Claude)
```

With only `GROQ_API_KEY` set, InsightForge uses Groq automatically; otherwise pass `--provider groq|anthropic` or set `INSIGHTFORGE_PROVIDER`.

```bash
insightforge data        # build the demo database (deterministic, ~0.5s)
```

```bash
insightforge ask "Which product has a quality problem, and since when?"
```

The report lands in `runs/<timestamp>-<slug>/report.md` (with `charts/`, `result.json` and `trace.jsonl`).

Other commands:

```bash
insightforge schema                                   # the schema context the agents see
insightforge baseline "What was net revenue in 2025?" # single-agent answer, for comparison
insightforge eval --limit 5                            # quick eval run
pytest -q                                              # offline tests, no API key needed
```

## The dataset

`insightforge data` generates **ShopLens**, a synthetic UK online retailer: 6,000 customers, 31k orders, 52k line items, support tickets and marketing spend over 2024-2025. It is seeded, so every run produces the same data. Business stories are planted in it for the agents to discover:

| Planted insight | What the data shows |
|---|---|
| North fulfilment problem | Carrier change in Mar 2025: North shipping times rise to 5-10 days, delivery-delay tickets spike, and North orders fall ~30% YoY by December while other regions grow |
| Product defect | AeroBuds Pro returns jump from ~5% to ~30% from June 2025 |
| Marketplace margins | Discounts of ~15% vs ~5% on owned channels squeeze margin |
| Channel shift | Mobile App share of orders grows from 25% to 45% |
| Seasonality | Nov-Dec peak, July summer bump |

To point InsightForge at your own SQLite database, use `--db path/to/your.db`. Add a `your.docs.json` next to it (same shape as `data/shop.docs.json`) to give the agents table descriptions and metric definitions.

## Evaluation

`evals/questions.json` holds 23 questions:

- **20 precise questions** (numbers and entities), e.g. *"What was the return rate of orders containing AeroBuds Pro placed between July and December 2025?"*. Expected answers are computed from reference SQL at eval time, so they stay correct if the data is regenerated.
- **3 open-ended diagnostic questions** (*"Why did North revenue fall in H2 2025?"*), graded on whether the answer names the planted root cause.

Grading is deterministic, with no LLM judge: numbers must be within 1% of the expected value, and entities must match.

```bash
insightforge eval                         # multi-agent vs single-agent, all 23 questions
insightforge eval --systems multi --ids q03 q11 i01
```

Results go to `evals/results/<timestamp>/results.md`:

| System | Accuracy | Number | Entity | Insight | Avg cost | Avg latency |
|---|---|---|---|---|---|---|
| multi-agent | _run the eval_ | | | | | |
| single-agent baseline | _run the eval_ | | | | | |

Useful experiments: an effort sweep (`INSIGHTFORGE_EFFORT_ANALYST=medium|high|xhigh`), cheaper workers (`INSIGHTFORGE_MODEL_ANALYST=claude-sonnet-5-5`), or no verifier (`max_revisions=0`). Each one shows how accuracy trades against cost.

## Project layout

```
insightforge/
  orchestrator.py   plan -> parallel analyse/verify/revise -> charts -> write -> ground
  agents/
    loop.py         the manual agent loop (terminal submit tool, reminders, turn limit)
    planner.py analyst.py verifier.py writer.py baseline.py
    prompts.py      system prompts (byte-stable for prompt caching)
  llm.py            Anthropic backend: model/effort per role, caching, fallbacks, budget, tracing
  groq_llm.py       Groq backend: format translation, rate limiter, context fitting, strict JSON
  tools.py          run_sql tool, query log, submit-tool validation
  db.py             read-only guarded SQLite + schema context for prompts
  grounding.py      numeric hallucination check
  charts.py         matplotlib charts from stored query results
  report.py         markdown report
  evals.py          eval harness + deterministic graders
  datagen.py        ShopLens dataset with planted insights
evals/questions.json
tests/              offline tests with a scripted fake model
```

## Providers

| | Anthropic (Claude) | Groq (open models, free tier) |
|---|---|---|
| Default models | `claude-opus-5-5` for every role | planner + analysts + baseline: `openai/gpt-oss-120b` · verifier + writer: `qwen/qwen3.8-27b` |
| Default effort | high (writer medium) | medium for every role, to fit the daily token quota |
| Structured outputs | `messages.parse` with Pydantic | strict JSON-schema `response_format`, plus one validation-repair retry |
| Extras | prompt caching, adaptive thinking + effort, refusal fallbacks | client-side per-model rate limiter, context fitting, retries for malformed tool calls |

The agents work in one message format. `groq_llm.py` translates to and from OpenAI-style chat completions at the network boundary, so agent code is identical for both providers.

### Groq free tier in practice

- Limits are per model: 8,000 tokens a minute, refilled continuously, and 200,000 tokens a day. The client-side limiter is a token bucket that matches Groq's metering, measured against its rate-limit headers, so runs pace themselves instead of failing. If a model's daily quota runs out, that role stops cleanly and the report lists what could not be established.
- In measured runs, a four-part "why" question used 35-65k tokens on the analyst model and 20-50k on the reviewer model, so the free tier fits about three of them a day. Simple lookups use a fraction of that. The quota belongs to your Groq organization, so anything else using the same key draws from it too.
- Expect minutes rather than seconds: on the free tier, rate-limit pacing dominates. To spread the load, point roles at different models (`INSIGHTFORGE_MODEL_ANALYST=openai/gpt-oss-20b`). Groq's paid Developer tier raises the limits; set `INSIGHTFORGE_GROQ_TPM` to match.

On Groq, the verifier runs on a **different model family** (Qwen) from the analysts (GPT-OSS), so a second model checks each answer rather than the same model marking its own work. Spreading roles over models also multiplies throughput, because Groq's free-tier limits (8k tokens/minute) apply per model.

## Configuration

All settings are environment variables (see `.env.example`): provider, model per role (`INSIGHTFORGE_MODEL_ANALYST`, ...), effort per role, per-run budget (`INSIGHTFORGE_MAX_COST_USD`, default $3), concurrency and the Groq tokens-per-minute limit.

## Roadmap

- Streamlit/FastAPI front end with live agent progress
- Postgres/DuckDB backends
- Conversation memory for follow-up questions
- LLM-judge rubric for open-ended answers, alongside the keyword check
