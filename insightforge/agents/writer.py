from __future__ import annotations

from ..context import RunContext
from ..schemas import Plan, Report, TaskOutcome
from . import prompts


def _describe(o: TaskOutcome) -> str:
    lines = [f"## {o.task.id}: {o.task.question}", f"Review status: {o.status.upper()}"]
    if o.finding is None:
        lines.append(f"No finding: {o.error or 'the analyst could not complete this sub-question'}")
        return "\n".join(lines)
    f = o.finding
    lines.append(f"Answer: {f.answer}")
    if f.key_numbers:
        lines.append("Key numbers:")
        lines += [f"- {k.label}: {k.value:g} {k.unit}" for k in f.key_numbers]
    if f.assumptions:
        lines.append(f"Assumptions: {'; '.join(f.assumptions)}")
    lines.append(f"Analyst confidence: {f.confidence}")
    if o.verdict and o.verdict.issues:
        lines.append(f"Reviewer issues: {'; '.join(o.verdict.issues)}")
    if o.verdict and o.verdict.notes:
        lines.append(f"Reviewer notes: {o.verdict.notes}")
    return "\n".join(lines)


async def run_writer(ctx: RunContext, question: str, plan: Plan, outcomes: list[TaskOutcome]) -> Report:
    prompt = (
        f"User question: {question}\n"
        f"Question type: {plan.question_type}; expected answer shape: {plan.answer_shape}\n\n"
        "Findings:\n\n" + "\n\n".join(_describe(o) for o in outcomes)
    )
    return await ctx.llm.structured(role="writer", agent="writer", system=prompts.WRITER,
                                    prompt=prompt, output=Report)
