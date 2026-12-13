from __future__ import annotations

import re

from ..context import RunContext
from ..schemas import Plan
from . import prompts

_TASK_REF = re.compile(r"\bT\d+\b")


def cross_references(plan: Plan) -> list[str]:
    """Ids of sub-questions whose text refers to another sub-question (e.g. "products found in T1")."""
    return [t.id for t in plan.subtasks if _TASK_REF.search(t.question)]


async def run_planner(ctx: RunContext, question: str) -> Plan:
    system = prompts.PLANNER.format(max_subtasks=ctx.settings.max_subtasks, schema=ctx.schema)
    prompt = f"Question: {question}"
    plan = await ctx.llm.structured(role="planner", agent="planner", system=system, prompt=prompt, output=Plan)

    # Sub-questions run in parallel and cannot see each other's results, so one that
    # depends on another would be answered blind. Send the plan back once to fix it.
    refs = cross_references(plan)
    if refs:
        ctx.tracer.event("plan_rejected", reason="sub-questions refer to other sub-questions", ids=refs)
        repair = (f"{prompt}\n\nYour previous plan is below. Sub-questions {', '.join(refs)} refer to other "
                  "sub-questions, but analysts work in parallel and never see each other's results. Rewrite the "
                  "plan so every sub-question stands alone: if one needs a list (for example, which products), "
                  "it must find that list itself.\n\n" + plan.model_dump_json(indent=1))
        plan = await ctx.llm.structured(role="planner", agent="planner", system=system, prompt=repair, output=Plan)

    # Enforce limits in code rather than trusting the prompt, and normalise ids.
    plan.subtasks = plan.subtasks[: ctx.settings.max_subtasks]
    for i, task in enumerate(plan.subtasks, start=1):
        task.id = f"T{i}"
    ctx.tracer.event("plan", plan=plan.model_dump())
    return plan
