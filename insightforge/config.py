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

# Groq: approximate on-demand list prices (USD per 1M tokens, input/output) so cost
# estimates stay comparable. The free tier costs $0. Check groq.com/pricing.
# The qwen price is an assumption based on Groq's earlier Qwen3 pricing.
PRICING.update({
    "openai/gpt-oss-120b": (0.15, 0.60, 0.15, 0.075),
    "openai/gpt-oss-20b": (0.075, 0.30, 0.075, 0.0375),
    "qwen/qwen3.8-27b": (0.29, 0.59, 0.29, 0.145),
})

PROVIDERS = ("anthropic", "groq")

# Groq default routing. Each Groq model has its own free-tier rate limit, so spreading
# roles over models raises throughput. The verifier deliberately runs on a different
# model family from the analyst, so it doesn't share the analyst's blind spots.
GROQ_DEFAULT_MODELS = {
    "planner": "openai/gpt-oss-120b",
    "analyst": "openai/gpt-oss-120b",
    "verifier": "qwen/qwen3.8-27b",
    "writer": "qwen/qwen3.8-27b",
    "baseline": "openai/gpt-oss-120b",
}

# Groq's free tier allows 200k tokens/day per model, and reasoning tokens dominate
# usage, so Groq defaults to medium effort. Raise it with INSIGHTFORGE_EFFORT_<ROLE>.
GROQ_DEFAULT_EFFORT = {role: "medium" for role in ("planner", "analyst", "verifier", "writer", "baseline")}

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _env(name: str, default: str) -> str:
    return os.environ.get(f"INSIGHTFORGE_{name}", default)


def _default_provider() -> str:
    explicit = os.environ.get("INSIGHTFORGE_PROVIDER")
    if explicit:
        return explicit
    if os.environ.get("GROQ_API_KEY") and not os.environ.get("ANTHROPIC_API_KEY"):
        return "groq"
    return "anthropic"


@dataclass
class Settings:
    provider: str = "anthropic"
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
    # Groq-specific limits
    groq_tpm: int = 8000  # free-tier tokens per minute, per model
    max_completion_tokens: int = 4096
    context_budget_tokens: int = 5500

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"unknown provider {self.provider!r}; choose one of {PROVIDERS}")
        groq = self.provider == "groq"
        for role in ROLES:
            self.models.setdefault(role, GROQ_DEFAULT_MODELS[role] if groq else DEFAULT_MODEL)
            self.effort.setdefault(role, GROQ_DEFAULT_EFFORT[role] if groq else DEFAULT_EFFORT[role])

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        provider = overrides.pop("provider", None) or _default_provider()
        defaults = GROQ_DEFAULT_MODELS if provider == "groq" else {r: DEFAULT_MODEL for r in ROLES}
        base_model = os.environ.get("INSIGHTFORGE_MODEL")
        models = {r: _env(f"MODEL_{r.upper()}", base_model or defaults[r]) for r in ROLES}
        effort_defaults = GROQ_DEFAULT_EFFORT if provider == "groq" else DEFAULT_EFFORT
        effort = {r: _env(f"EFFORT_{r.upper()}", effort_defaults[r]) for r in ROLES}
        kwargs = dict(
            provider=provider,
            db_path=Path(_env("DB", "data/shop.db")),
            runs_dir=Path(_env("RUNS_DIR", "runs")),
            models=models,
            effort=effort,
            max_cost_usd=float(_env("MAX_COST_USD", "3.0")),
            max_parallel_agents=int(_env("MAX_PARALLEL", "4")),
            groq_tpm=int(_env("GROQ_TPM", "8000")),
        )
        if provider == "groq":  # smaller result previews keep prompts under free-tier limits
            kwargs["rows_shown_to_model"] = int(_env("ROWS_SHOWN", "20"))
        kwargs.update(overrides)
        return cls(**kwargs)


def price_for(model: str) -> tuple[float, float, float, float]:
    if model in PRICING:
        return PRICING[model]
    # An unlisted Claude model (e.g. a refusal fallback) is priced like the default; others as unknown.
    return PRICING[DEFAULT_MODEL] if model.startswith("claude") else (0.0, 0.0, 0.0, 0.0)
