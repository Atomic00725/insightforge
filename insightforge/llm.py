"""Thin wrapper over the Anthropic SDK shared by every agent.

Responsibilities:
  * pick model + effort for the calling role
  * prompt caching (stable system prompt + automatic caching of the conversation tail)
  * server-side refusal fallbacks
  * per-run cost budget, enforced before every call
  * tracing of tokens, cost and latency

`_create` and `_parse` are the only places that touch the network, so tests swap
in a scripted fake by overriding those two methods.
"""

from __future__ import annotations

import time
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel

from .config import FALLBACK_BETA, FALLBACK_MODELS, Settings
from .tracing import Tracer

T = TypeVar("T", bound=BaseModel)


class BudgetExceeded(RuntimeError):
    pass


class ModelStopped(RuntimeError):
    """The model stopped in a way the caller cannot use (refusal, truncation, no parsed output)."""


def cached_system(text: str) -> list[dict]:
    """System prompt as a single cacheable block. Keep it byte-stable across calls."""
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


class LLM:
    def __init__(self, settings: Settings, tracer: Tracer, client: anthropic.AsyncAnthropic | None = None):
        self.settings = settings
        self.tracer = tracer
        self._client = client

    @property
    def client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic()
        return self._client

    def _request(self, role: str, system: str, messages: list, max_tokens: int) -> dict:
        model = self.settings.models[role]
        kwargs: dict[str, Any] = dict(
            model=model,
            max_tokens=max_tokens,
            system=cached_system(system),
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.settings.effort[role]},
            cache_control={"type": "ephemeral"},  # caches the growing conversation tail in tool loops
        )
        if self.settings.use_refusal_fallbacks and model in FALLBACK_MODELS:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def _check_budget(self) -> None:
        if self.tracer.cost_usd >= self.settings.max_cost_usd:
            raise BudgetExceeded(
                f"run cost ${self.tracer.cost_usd:.2f} reached the ${self.settings.max_cost_usd:.2f} budget"
            )

    async def call(self, *, role: str, agent: str, system: str, messages: list, tools: list | None = None,
                   max_tokens: int = 16000):
        """One Messages API call (used inside tool loops). Returns the SDK message."""
        self._check_budget()
        kwargs = self._request(role, system, messages, max_tokens)
        if tools:
            kwargs["tools"] = tools
        t0 = time.perf_counter()
        resp = await self._create(role, kwargs)
        self.tracer.llm_call(role=role, agent=agent, model=resp.model, usage=resp.usage,
                             latency_s=time.perf_counter() - t0, stop_reason=resp.stop_reason)
        if resp.stop_reason == "refusal":
            raise ModelStopped(f"{agent}: model declined the request")
        return resp

    async def structured(self, *, role: str, agent: str, system: str, prompt: str, output: type[T],
                         max_tokens: int = 16000) -> T:
        """Single call whose answer is validated against a Pydantic model (structured outputs)."""
        self._check_budget()
        kwargs = self._request(role, system, [{"role": "user", "content": prompt}], max_tokens)
        kwargs["output_format"] = output
        t0 = time.perf_counter()
        resp = await self._parse(role, kwargs)
        self.tracer.llm_call(role=role, agent=agent, model=resp.model, usage=resp.usage,
                             latency_s=time.perf_counter() - t0, stop_reason=resp.stop_reason)
        if resp.stop_reason in ("refusal", "max_tokens") or resp.parsed_output is None:
            raise ModelStopped(f"{agent}: no structured output (stop_reason={resp.stop_reason})")
        return resp.parsed_output

    # --- network boundary (overridden in tests) -------------------------
    async def _create(self, role: str, kwargs: dict):
        return await self.client.beta.messages.create(**kwargs)

    async def _parse(self, role: str, kwargs: dict):
        return await self.client.beta.messages.parse(**kwargs)


def make_llm(settings: Settings, tracer: Tracer) -> LLM:
    """Pick the backend for the configured provider. Agent code is the same for both."""
    if settings.provider == "groq":
        from .groq_llm import GroqLLM

        return GroqLLM(settings, tracer)
    return LLM(settings, tracer)
