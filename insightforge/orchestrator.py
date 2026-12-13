"""The multi-agent pipeline.

    question
       │
    Planner ──► Plan (1-4 self-contained sub-questions)
       │
       ├──► Analyst T1 ─► Verifier T1 ─┐  (fail → analyst revises with feedback → re-verify)
       ├──► Analyst T2 ─► Verifier T2 ─┤   sub-tasks run in parallel, bounded by a semaphore
       └──► Analyst Tn ─► Verifier Tn ─┘
                                       │
    Charts (rendered from stored query results)
       │
    Writer ──► Report ──► grounding check ──► report.md + result.json + trace.jsonl
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from .agents import run_analyst, run_baseline, run_planner, run_verifier, run_writer
from .charts import render_chart
from .config import Settings
from .context import RunContext
from .db import Database
from .grounding import GroundingReport, check_grounding
from .llm import LLM, BudgetExceeded, ModelStopped, make_llm
from .report import fallback_report, render_markdown
from .schemas import Finding, Plan, Report, SubTask, TaskOutcome
from .tracing import Tracer


@dataclass
class RunResult:
    question: str
    run_dir: Path
    plan: Plan
    outcomes: list[TaskOutcome]
    report: Report
    grounding: GroundingReport
    charts: dict[str, Path]
    summary: dict
    markdown: str


def _run_dir(settings: Settings, question: str) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:40]
    return settings.runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}-{slug}"


def make_context(settings: Settings, run_dir: Path | None, llm: LLM | None = None,
                 on_event: Callable[[str], None] | None = None) -> RunContext:
    tracer = Tracer(run_dir / "trace.jsonl" if run_dir else None)
    if llm is None:
        llm = make_llm(settings, tracer)
    else:
        llm.tracer = tracer
    tracer.on_progress = on_event
    db = Database(settings.db_path, timeout_s=settings.query_timeout_s)
    return RunContext(settings=settings, llm=llm, db=db, tracer=tracer, schema=db.schema_context(),
                      on_event=on_event or (lambda m: None))


async def _work(ctx: RunContext, question: str, task: SubTask, sem: asyncio.Semaphore) -> TaskOutcome:
    out = TaskOutcome(task=task)
    try:
        async with sem:
            ctx.say(f"[{task.id}] analysing: {task.question}")
            out.analyst_agent, out.finding = await run_analyst(ctx, question, task)
        if out.finding is None:
            out.error = "the analyst did not submit a finding"
            ctx.say(f"[{task.id}] no finding")
            return out
        for attempt in range(ctx.settings.max_revisions + 1):
            async with sem:
                ctx.say(f"[{task.id}] verifying" + (f" (revision {attempt})" if attempt else ""))
                out.verdict = await run_verifier(ctx, task, out.analyst_agent, out.finding, attempt)
            if out.verdict is None:
                ctx.say(f"[{task.id}] verifier gave no verdict")
                break
            if out.verdict.verdict == "pass":
                ctx.say(f"[{task.id}] verified ✓")
                break
            ctx.say(f"[{task.id}] rejected: {out.verdict.issues[0][:120]}")
            if attempt == ctx.settings.max_revisions:
                break
            async with sem:
                ctx.say(f"[{task.id}] revising")
                agent, revised = await run_analyst(ctx, question, task, attempt + 1, out.finding, out.verdict.issues)
            if revised is None:
                break  # keep the earlier finding together with its failing verdict
            out.analyst_agent, out.finding, out.revisions = agent, revised, attempt + 1
    except (BudgetExceeded, ModelStopped) as e:
        out.error = str(e)
        ctx.say(f"[{task.id}] stopped: {e}")
    return out


def _numeric_candidates(ctx: RunContext, outcomes: list[TaskOutcome]) -> list[float]:
    vals: list[float] = []
    for rec in ctx.log.records.values():
        if rec.error is None:
            for row in rec.rows:
                vals.extend(float(v) for v in row if isinstance(v, (int, float)))
    for o in outcomes:
        if o.finding:
            vals.extend(k.value for k in o.finding.key_numbers)
            if o.finding.answer_value is not None:
                vals.append(o.finding.answer_value)
    return vals


async def analyze(question: str, settings: Settings | None = None, *, llm: LLM | None = None,
                  on_event: Callable[[str], None] | None = None, save: bool = True) -> RunResult:
    settings = settings or Settings.from_env()
    run_dir = _run_dir(settings, question) if save else None
    ctx = make_context(settings, run_dir, llm, on_event)
    ctx.tracer.event("start", question=question, models=settings.models, effort=settings.effort)

    # 1. plan (fall back to answering the question directly if planning fails)
    ctx.say("planning")
    try:
        plan = await run_planner(ctx, question)
    except (ModelStopped, BudgetExceeded) as e:
        ctx.say(f"planner failed ({e}); answering directly")
        plan = Plan(restated_question=question, question_type="open_ended", answer_shape="narrative",
                    subtasks=[SubTask(id="T1", question=question, rationale="planner unavailable")])
    for t in plan.subtasks:
        ctx.say(f"  {t.id}: {t.question}")

    # 2. analyse + verify sub-tasks in parallel. A TaskGroup cancels siblings if one hits an API error.
    sem = asyncio.Semaphore(settings.max_parallel_agents)
    try:
        async with asyncio.TaskGroup() as tg:
            jobs = [tg.create_task(_work(ctx, question, t, sem)) for t in plan.subtasks]
    except ExceptionGroup as eg:
        raise eg.exceptions[0] from None
    outcomes = [j.result() for j in jobs]

    # 3. charts from stored query results (skip findings the reviewer rejected)
    charts: dict[str, Path] = {}
    if run_dir:
        for o in outcomes:
            if o.finding and o.finding.chart and o.status != "rejected":
                rec = ctx.log.get(o.finding.chart.query_id)
                if rec and (p := render_chart(o.finding.chart, rec, run_dir / "charts" / f"{o.task.id}.png")):
                    charts[o.task.id] = p

    # 4. write (degrade to a deterministic report if the budget is spent or the writer fails)
    ctx.say("writing report")
    try:
        report = await run_writer(ctx, question, plan, outcomes)
    except (BudgetExceeded, ModelStopped) as e:
        ctx.say(f"writer unavailable ({e}); building report from findings")
        report = fallback_report(question, outcomes)

    # Missing evidence is always disclosed, whatever the writer model does.
    gaps = [f"{o.task.id} ({o.task.question[:90]}): " + ("rejected by the reviewer" if o.status == "rejected" else o.error or "no finding")
            for o in outcomes if o.status in ("failed", "rejected")]
    if gaps:
        report.caveats.insert(0, "Not established, so not used in the conclusions: " + "; ".join(gaps))

    # 5. grounding check on everything the reader will see
    text = "\n".join([report.answer, *(f"{f.headline} {f.detail}" for f in report.key_findings)])
    grounding = check_grounding(text, _numeric_candidates(ctx, outcomes))
    ctx.tracer.event("grounding", checked=grounding.checked, grounded=grounding.grounded,
                     ungrounded=grounding.ungrounded)

    summary = ctx.tracer.summary()
    summary.update(subtasks=len(outcomes),
                   verified=sum(o.status == "verified" for o in outcomes),
                   revisions=sum(o.revisions for o in outcomes),
                   queries=len(ctx.log.records))
    md = render_markdown(question, plan, outcomes, report, ctx.log, charts, grounding, summary, run_dir)
    if run_dir:
        (run_dir / "report.md").write_text(md)
        (run_dir / "result.json").write_text(json.dumps({
            "question": question,
            "plan": plan.model_dump(),
            "outcomes": [o.model_dump() for o in outcomes],
            "report": report.model_dump(),
            "grounding": {"checked": grounding.checked, "grounded": grounding.grounded,
                          "ungrounded": grounding.ungrounded},
            "summary": summary,
        }, indent=2, default=str))
    ctx.tracer.event("done", **{k: v for k, v in summary.items() if k != "by_role"})
    return RunResult(question, run_dir or Path("."), plan, outcomes, report, grounding, charts, summary, md)


@dataclass
class BaselineResult:
    question: str
    finding: Finding | None
    summary: dict


async def analyze_baseline(question: str, settings: Settings | None = None, *, llm: LLM | None = None) -> BaselineResult:
    """Single-agent baseline used by the eval for comparison."""
    settings = settings or Settings.from_env()
    ctx = make_context(settings, None, llm)
    try:
        finding = await run_baseline(ctx, question)
    except (BudgetExceeded, ModelStopped):
        finding = None
    summary = ctx.tracer.summary()
    summary["queries"] = len(ctx.log.records)
    return BaselineResult(question, finding, summary)
