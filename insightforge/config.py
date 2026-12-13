"""Runtime settings. Everything can be overridden with INSIGHTFORGE_* environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "claude-opus-5-5"

# Agent roles. Each role can use its own model and effort level.
ROLES = ("planner", "analyst", "verifier", "writer", "baseline")

# Effort trades thoroughness for tokens. SQL correctness is intelligence-sensitive,
# so the agents that write and check queries default to "high".
DEFAULT_EFFORT = {
    "planner": "high",
    "analyst": "high",
    "verifier": "high",
    "writer": "medium",
    "baseline": "high",
}

# USD per 1M tokens: (input, output, cache write (5m), cache read). Used for cost
# estimates in traces and eval reports, not billing. Unknown models fall back to Opus 5.5.
PRICING = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
    "claude-opus-5": (5.00, 25.00, 6.25, 0.50),
    "claude-opus-4-8": (5.00, 25.00, 6.25, 0.50),
    "claude-sonnet-5": (2.00, 10.00, 2.50, 0.20),
}

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _env(name: str, default: str) -> str:
    return os.environ.get(f"INSIGHTFORGE_{name}", default)


@dataclass
class Settings:
    db_path: Path = Path("data/shop.db")
    runs_dir: Path = Path("runs")
    models: dict[str, str] = field(default_factory=dict)
    effort: dict[str, str] = field(default_factory=dict)
    max_cost_usd: float = 3.0  # hard stop per run, enforced before every model call
    max_parallel_agents: int = 4
    analyst_max_turns: int = 10
    verifier_max_turns: int = 6
    max_revisions: int = 1  # how many times a rejected finding is sent back to the analyst
    max_subtasks: int = 4
    rows_shown_to_model: int = 40
    query_timeout_s: float = 10.0
    use_refusal_fallbacks: bool = True

    def __post_init__(self) -> None:
        for role in ROLES:
            self.models.setdefault(role, DEFAULT_MODEL)
            self.effort.setdefault(role, DEFAULT_EFFORT[role])

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        base_model = _env("MODEL", DEFAULT_MODEL)
        models = {r: _env(f"MODEL_{r.upper()}", base_model) for r in ROLES}
        effort = {r: _env(f"EFFORT_{r.upper()}", DEFAULT_EFFORT[r]) for r in ROLES}
        kwargs = dict(
            db_path=Path(_env("DB", "data/shop.db")),
            runs_dir=Path(_env("RUNS_DIR", "runs")),
            models=models,
            effort=effort,
            max_cost_usd=float(_env("MAX_COST_USD", "3.0")),
            max_parallel_agents=int(_env("MAX_PARALLEL", "4")),
        )
        kwargs.update(overrides)
        return cls(**kwargs)


def price_for(model: str) -> tuple[float, float, float, float]:
    return PRICING.get(model, PRICING[DEFAULT_MODEL])
