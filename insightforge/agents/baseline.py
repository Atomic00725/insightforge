"""Single-agent baseline: one tool-using agent, no planner and no reviewer.

The eval compares the multi-agent pipeline against this baseline on accuracy,
cost and latency, with the same model and effort settings.
"""

from __future__ import annotations

from ..context import RunContext
from ..schemas import FINDING_SCHEMA, Finding
from ..tools import Toolbox
from . import prompts
from .analyst import finding_validator
from .loop import run_tool_loop


async def run_baseline(ctx: RunContext, question: str) -> Finding | None:
    agent = "baseline"
    s = ctx.settings
    toolbox = Toolbox(
        db=ctx.db, log=ctx.log, tracer=ctx.tracer, agent=agent, rows_shown=s.rows_shown_to_model,
        submit_name="submit_answer",
        submit_description="Submit your final, evidence-backed answer to the question. Ends your work.",
        submit_schema=FINDING_SCHEMA, validate_submit=finding_validator(ctx.log, agent),
    )
    system = prompts.BASELINE.format(rows=s.rows_shown_to_model, schema=ctx.schema)
    result = await run_tool_loop(ctx.llm, role="baseline", agent=agent, system=system,
                                 user=f"Question: {question}", toolbox=toolbox,
                                 max_turns=s.analyst_max_turns + 4)
    return result.output  # type: ignore[return-value]
