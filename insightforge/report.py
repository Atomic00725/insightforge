"""Markdown rendering of a finished run, plus a no-LLM fallback report."""

from __future__ import annotations

from pathlib import Path

from .grounding import GroundingReport
from .schemas import Plan, Report, ReportFinding, TaskOutcome
from .tools import QueryLog, _fmt

_BADGE = {"verified": "✅ verified", "rejected": "❌ rejected by reviewer",
          "unverified": "⚠️ unverified", "failed": "⛔ no finding"}


def fallback_report(question: str, outcomes: list[TaskOutcome]) -> Report:
    """Deterministic report built straight from findings (used when the writer is unavailable)."""
    usable = [o for o in outcomes if o.finding and o.status != "rejected"]
    first = usable[0].finding if usable else None
    return Report(
        title=question,
        answer=" ".join(o.finding.answer for o in usable) or "The team could not establish an answer.",
        answer_value=first.answer_value if first and len(usable) == 1 else None,
        answer_label=first.answer_label if first and len(usable) == 1 else None,
        key_findings=[ReportFinding(headline=o.task.question, detail=o.finding.answer, task_ids=[o.task.id])
                      for o in usable],
        caveats=["Report assembled automatically from analyst findings; the writer step did not run."],
        next_questions=[],
    )


def _table(cols: list[str], rows: list[tuple], limit: int = 15) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in rows[:limit]]
    if len(rows) > limit:
        out.append(f"\n_{len(rows) - limit} more rows not shown_")
    return "\n".join(out)


def render_markdown(question: str, plan: Plan, outcomes: list[TaskOutcome], report: Report, log: QueryLog,
                    charts: dict[str, Path], grounding: GroundingReport, summary: dict,
                    run_dir: Path | None) -> str:
    by_id = {o.task.id: o for o in outcomes}
    md = [f"# {report.title}", "", f"> **Question:** {question}", "", "## Answer", "", report.answer, ""]

    md += ["## Key findings", ""]
    shown_charts: set[str] = set()
    for i, f in enumerate(report.key_findings, 1):
        md += [f"### {i}. {f.headline}", "", f.detail, ""]
        srcs = [f"{t} ({_BADGE.get(by_id[t].status, '?')})" for t in f.task_ids if t in by_id]
        if srcs:
            md += [f"*Sources: {', '.join(srcs)}*", ""]
        for t in f.task_ids:
            if t in charts and t not in shown_charts:
                shown_charts.add(t)
                rel = charts[t].relative_to(run_dir) if run_dir else charts[t]
                rec = log.get(by_id[t].finding.chart.query_id)  # type: ignore[union-attr]
                md += [f"![{t} chart]({rel.as_posix()})", ""]
                if rec:
                    md += ["<details><summary>Chart data</summary>", "", _table(rec.columns, rec.rows, 40), "",
                           "</details>", ""]

    if report.caveats:
        md += ["## Caveats", ""] + [f"- {c}" for c in report.caveats] + [""]
    if report.next_questions:
        md += ["## Suggested next questions", ""] + [f"- {q}" for q in report.next_questions] + [""]

    md += ["---", "", "## How this answer was produced", "",
           f"Question type: **{plan.question_type}**. The planner split it into {len(outcomes)} sub-question(s); "
           "each was answered by an analyst agent and independently re-checked by a verifier agent.", "",
           "| Task | Sub-question | Review | Revisions | Evidence |", "|---|---|---|---|---|"]
    for o in outcomes:
        ev = ", ".join(o.finding.evidence_query_ids) if o.finding else "-"
        md.append(f"| {o.task.id} | {o.task.question} | {_BADGE[o.status]} | {o.revisions} | {ev} |")
    md.append("")

    g = f"{grounding.grounded}/{grounding.checked} numbers in the report traced to query results"
    if grounding.ungrounded:
        g += f" (unmatched: {', '.join(grounding.ungrounded[:8])})"
    md += [
        f"**Run stats:** ${summary['cost_usd']:.3f} · {summary['llm_calls']} model calls · "
        f"{summary['queries']} SQL queries · {summary['wall_time_s']}s · cache hit rate "
        f"{summary['cache_hit_rate']:.0%}", "", f"**Grounding:** {g}", "",
    ]

    md += ["<details><summary>SQL appendix (evidence queries)</summary>", ""]
    for o in outcomes:
        if not o.finding:
            continue
        for qid in o.finding.evidence_query_ids:
            rec = log.get(qid)
            if rec:
                md += [f"**{rec.id}** ({o.task.id}): {rec.purpose}", "", "```sql", rec.sql.strip(), "```", ""]
    md += ["</details>", ""]
    return "\n".join(md)
