from __future__ import annotations

from ..context import RunContext
from ..schemas import VERDICT_SCHEMA, Finding, SubTask, Verdict
from ..tools import Toolbox, format_result
from . import prompts
from .loop import run_tool_loop


def _validate_verdict(data: dict) -> Verdict:
    v = Verdict.model_validate(data)
    if v.verdict == "fail" and not v.issues:
        raise ValueError("a failing verdict must list the issues")
    return v


async def run_verifier(ctx: RunContext, task: SubTask, analyst_agent: str, finding: Finding,
                       attempt: int = 0) -> Verdict | None:
    agent = f"verifier-{task.id}" + (f"-r{attempt}" if attempt else "")

    async def inspect_query(tool_input: dict) -> tuple[str, bool]:
        qid = str(tool_input.get("query_id", "")).strip().upper()
        rec = ctx.log.get(qid)
        if rec is None or rec.agent != analyst_agent:
            return f"{qid} is not one of the analyst's queries. Evidence: {finding.evidence_query_ids}", True
        return f"Purpose: {rec.purpose}\nSQL:\n{rec.sql}\n\nResult:\n{format_result(rec, 20)}", False

    inspect_spec = {
        "name": "inspect_query",
        "description": "Show the SQL and result of one of the analyst's queries. Use after your own independent check.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query_id": {"type": "string"}},
            "required": ["query_id"],
            "additionalProperties": False,
        },
    }
    toolbox = Toolbox(
        db=ctx.db, log=ctx.log, tracer=ctx.tracer, agent=agent, rows_shown=ctx.settings.rows_shown_to_model,
        submit_name="submit_verdict",
        submit_description="Submit your verdict on the analyst's finding. Ends your review.",
        submit_schema=VERDICT_SCHEMA, validate_submit=_validate_verdict,
        extra_tools=[(inspect_spec, inspect_query)],
    )
    key_numbers = "\n".join(f"  - {k.label}: {k.value} {k.unit}" for k in finding.key_numbers) or "  (none)"
    user = (
        f"Sub-question {task.id}: {task.question}\n\n"
        "Analyst's finding:\n"
        f"- answer: {finding.answer}\n"
        f"- answer_value: {finding.answer_value}\n"
        f"- answer_label: {finding.answer_label}\n"
        f"- key_numbers:\n{key_numbers}\n"
        f"- assumptions: {finding.assumptions}\n"
        f"- evidence queries: {', '.join(finding.evidence_query_ids)} (read them with inspect_query)"
    )
    result = await run_tool_loop(ctx.llm, role="verifier", agent=agent,
                                 system=prompts.VERIFIER.format(schema=ctx.schema), user=user,
                                 toolbox=toolbox, max_turns=ctx.settings.verifier_max_turns)
    return result.output  # type: ignore[return-value]
