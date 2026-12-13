from __future__ import annotations

from ..context import RunContext
from ..schemas import Plan
from . import prompts


async def run_planner(ctx: RunContext, question: str) -> Plan:
    system = prompts.PLANNER.format(max_subtasks=ctx.settings.max_subtasks, schema=ctx.schema)
    plan = await ctx.llm.structured(role="planner", agent="planner", system=system,
                                    prompt=f"Question: {question}", output=Plan)
    # Enforce limits in code rather than trusting the prompt, and normalise ids.
    plan.subtasks = plan.subtasks[: ctx.settings.max_subtasks]
    for i, task in enumerate(plan.subtasks, start=1):
        task.id = f"T{i}"
    ctx.tracer.event("plan", plan=plan.model_dump())
    return plan
