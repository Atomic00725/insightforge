"""Lightweight tracing: every model call, tool call and agent step becomes a JSONL event.

The tracer also keeps running totals of tokens, cost and latency, which the LLM
wrapper uses to enforce the per-run cost budget.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import price_for


def usage_cost(model: str, usage: Any) -> float:
    p_in, p_out, p_cw, p_cr = price_for(model)
    inp = getattr(usage, "input_tokens", 0) or 0
    out = getattr(usage, "output_tokens", 0) or 0
    cw = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cr = getattr(usage, "cache_read_input_tokens", 0) or 0
    return (inp * p_in + out * p_out + cw * p_cw + cr * p_cr) / 1_000_000


class Tracer:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.events: list[dict] = []
        self.started = time.perf_counter()
        self.cost_usd = 0.0
        self.tokens = defaultdict(int)
        self.calls_by_role: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.on_progress = None  # optional callback for user-facing progress lines
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

    def event(self, kind: str, **data: Any) -> None:
        ev = {"t": round(time.perf_counter() - self.started, 3), "kind": kind, **data}
        self.events.append(ev)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(ev, default=str) + "\n")

    def llm_call(self, *, role: str, agent: str, model: str, usage: Any, latency_s: float, stop_reason: str | None) -> float:
        cost = usage_cost(model, usage)
        self.cost_usd += cost
        fields = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        tok = {f: getattr(usage, f, 0) or 0 for f in fields}
        for f, v in tok.items():
            self.tokens[f] += v
        stats = self.calls_by_role[role]
        stats["calls"] += 1
        stats["cost_usd"] += cost
        stats["latency_s"] += latency_s
        self.event(
            "llm_call", role=role, agent=agent, model=model, stop_reason=stop_reason,
            latency_s=round(latency_s, 2), cost_usd=round(cost, 5), **tok,
        )
        return cost

    def summary(self) -> dict:
        total_in = self.tokens["input_tokens"] + self.tokens["cache_read_input_tokens"] + self.tokens["cache_creation_input_tokens"]
        return {
            "wall_time_s": round(time.perf_counter() - self.started, 2),
            "cost_usd": round(self.cost_usd, 4),
            "llm_calls": int(sum(s["calls"] for s in self.calls_by_role.values())),
            "tokens": dict(self.tokens),
            "cache_hit_rate": round(self.tokens["cache_read_input_tokens"] / total_in, 3) if total_in else 0.0,
            "by_role": {r: {k: round(v, 4) for k, v in s.items()} for r, s in self.calls_by_role.items()},
        }
