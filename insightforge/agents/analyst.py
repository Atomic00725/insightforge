from __future__ import annotations

from typing import Callable

from ..context import RunContext
from ..schemas import FINDING_SCHEMA, Finding, SubTask
from ..tools import QueryLog, Toolbox
from . import prompts
from .loop import run_tool_loop


def finding_validator(log: QueryLog, agent: str) -> Callable[[dict], Finding]:
    """Grounding checks on a submitted finding: evidence must be the agent's own
    successful queries, and a chart must reference real numeric columns."""

    def validate(data: dict) -> Finding:
        f = Finding.model_validate(data)
        f.evidence_query_ids = [q.strip().upper() for q in f.evidence_query_ids]
        problems = []
        if not f.evidence_query_ids:
            problems.append("evidence_query_ids is empty: cite the queries that produced your numbers")
        for qid in f.evidence_query_ids:
            if not log.owned_ok(qid, agent):
                problems.append(f"{qid} is not one of your successful queries")
        if f.chart:
            f.chart.query_id = f.chart.query_id.strip().upper()
            rec = log.owned_ok(f.chart.query_id, agent)
            if rec is None:
                problems.append(f"chart.query_id {f.chart.query_id} is not one of your successful queries")
            else:
                missing = [c for c in [f.chart.x, *f.chart.y] if c not in rec.columns]
                if missing:
                    problems.append(f"chart columns {missing} are not in {rec.id}, which has {rec.columns}")
                else:
                    for col in f.chart.y:
                        i = rec.columns.index(col)
                        if not all(isinstance(r[i], (int, float)) or r[i] is None for r in rec.rows):
                            problems.append(f"chart y column {col!r} is not numeric")
        if problems:
            raise ValueError("; ".join(problems))
        return f

    return validate


def _user_message(question: str, task: SubTask, previous: Finding | None, issues: list[str] | None) -> str:
    msg = (f"Sub-question {task.id}: {task.question}\n\n"
           f"(Context: this is one part of answering the user's question: \"{question}\")")
    if previous is not None and issues:
        msg += ("\n\nA reviewer rejected your previous finding.\n"
                f"Previous answer: {previous.answer}\n"
                f"Previous assumptions: {previous.assumptions}\n"
                "Issues to fix:\n" + "\n".join(f"- {i}" for i in issues) +
                "\nRedo the analysis with fresh queries and fix every issue.")
    return msg


async def run_analyst(ctx: RunContext, question: str, task: SubTask, attempt: int = 0,
                      previous: Finding | None = None, issues: list[str] | None = None) -> tuple[str, Finding | None]:
    agent = f"analyst-{task.id}" + (f"-r{attempt}" if attempt else "")
    s = ctx.settings
    toolbox = Toolbox(
        db=ctx.db, log=ctx.log, tracer=ctx.tracer, agent=agent, rows_shown=s.rows_shown_to_model,
        submit_name="submit_finding",
        submit_description="Submit your final, evidence-backed answer to the sub-question. Ends your work.",
        submit_schema=FINDING_SCHEMA,
        validate_submit=finding_validator(ctx.log, agent),
    )
    system = prompts.ANALYST.format(rows=s.rows_shown_to_model, schema=ctx.schema,
                                    feedback_rule=prompts.ANALYST_FEEDBACK_RULE)
    result = await run_tool_loop(ctx.llm, role="analyst", agent=agent, system=system,
                                 user=_user_message(question, task, previous, issues),
                                 toolbox=toolbox, max_turns=s.analyst_max_turns)
    return agent, result.output  # type: ignore[return-value]
