"""The agent loop shared by every tool-using agent (analyst, verifier, baseline).

A manual loop instead of the SDK tool runner, because the harness needs to:
  * stop when a terminal "submit" tool receives a valid answer
  * remind the model when it ends a turn without submitting
  * warn the model before the turn limit and record every step in the trace
The transcript is append-only: assistant turns (thinking blocks included) go back
unchanged, which keeps prompt caching and thinking continuity working.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from ..llm import LLM
from ..tools import Toolbox


@dataclass
class LoopResult:
    output: BaseModel | None
    turns: int
    stop: str  # "submitted" | "max_turns" | "no_submit"


async def run_tool_loop(llm: LLM, *, role: str, agent: str, system: str, user: str,
                        toolbox: Toolbox, max_turns: int) -> LoopResult:
    messages: list[dict] = [{"role": "user", "content": user}]
    reminded = False
    for turn in range(1, max_turns + 1):
        resp = await llm.call(role=role, agent=agent, system=system, messages=messages, tools=toolbox.specs)
        messages.append({"role": "assistant", "content": resp.content})

        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        if not tool_uses:
            if resp.stop_reason == "pause_turn":
                continue
            if reminded:
                llm.tracer.event("loop_end", agent=agent, reason="no_submit", turns=turn)
                return LoopResult(None, turn, "no_submit")
            reminded = True
            messages.append({"role": "user", "content": f"Finish by calling the {toolbox.submit_name} tool."})
            continue

        results: list[dict] = []
        for tu in tool_uses:
            content, is_error = await toolbox.run(tu.name, tu.input)
            block = {"type": "tool_result", "tool_use_id": tu.id, "content": content}
            if is_error:
                block["is_error"] = True
            results.append(block)

        if toolbox.submitted is not None:
            llm.tracer.event("loop_end", agent=agent, reason="submitted", turns=turn)
            return LoopResult(toolbox.submitted, turn, "submitted")

        if turn == max_turns - 1:
            results.append({"type": "text", "text": (
                f"You have one turn left. Call {toolbox.submit_name} now with your best answer "
                "and note any open doubts under assumptions.")})
        messages.append({"role": "user", "content": results})

    llm.tracer.event("loop_end", agent=agent, reason="max_turns", turns=max_turns)
    return LoopResult(None, max_turns, "max_turns")
