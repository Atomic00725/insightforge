"""Groq backend (open models such as GPT-OSS and Qwen, with a free tier).

The agents speak one message format (Anthropic-style content blocks). This
backend translates at the network boundary: requests go out as OpenAI-style
chat completions to Groq, and responses come back as the same block objects
the agent loop already understands. Agent code is identical for both providers.

Extra work this backend does, because free-tier limits are tight (8k tokens/min per model):
  * a client-side sliding-window rate limiter per model, so parallel agents queue
    instead of hammering the API into 429s
  * context fitting: old query results are elided when a conversation outgrows the budget
  * strict JSON-schema structured outputs with one validation-repair retry
  * retries for malformed tool calls (Groq's `tool_use_failed`)
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import time
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel, ValidationError

from .config import Settings
from .llm import LLM, ModelStopped
from .tracing import Tracer


# --- rate limiting -------------------------------------------------------------
class TokenRateLimiter:
    """Token bucket matching Groq's TPM metering: the allowance refills continuously at
    tokens_per_minute / 60 per second (measured: after a 1,594-token call Groq reported
    6,404 remaining and a full refill in 11.97s). Reserve an estimate, then settle to actual usage."""

    def __init__(self, tokens_per_minute: int, window_s: float = 60.0, recheck_s: float = 1.0):
        self.capacity = float(tokens_per_minute)
        self.rate = tokens_per_minute / window_s  # tokens per second
        # A reservation is corrected to actual usage when its call returns, which can make room
        # sooner than the refill alone, so waiters re-check this often.
        self.recheck_s = recheck_s
        self.level = self.capacity
        self.updated = time.monotonic()
        self.blocked_until = 0.0  # set when the server says "try again in Xs"
        self.lock = asyncio.Lock()

    def pause(self, seconds: float) -> None:
        self.blocked_until = max(self.blocked_until, time.monotonic() + seconds)

    def _refill(self, now: float) -> None:
        self.level = min(self.capacity, self.level + (now - self.updated) * self.rate)
        self.updated = now

    def _time_to_fit(self, now: float, tokens: float) -> float:
        self._refill(now)
        return max(0.0, (tokens - self.level) / self.rate)

    async def acquire(self, tokens: int, on_wait=None) -> tuple[list[float], float]:
        """Wait until `tokens` are available. Returns (reservation, seconds waited).
        `on_wait(seconds)` is called once, with the expected wait, if the caller has to wait."""
        tokens = min(float(tokens), self.capacity)
        t0 = time.monotonic()
        announced = False
        async with self.lock:  # FIFO: waiters queue behind the lock
            while True:
                now = time.monotonic()
                if now < self.blocked_until:
                    pause = step = self.blocked_until - now + 0.05  # the server's own retry time
                else:
                    pause = self._time_to_fit(now, tokens)
                    if pause <= 0:
                        self.level -= tokens
                        return [tokens], now - t0
                    step = min(pause + 0.02, self.recheck_s)
                if on_wait and not announced:
                    on_wait(pause)
                    announced = True
                await asyncio.sleep(step)

    def settle(self, reservation: list[float], actual_tokens: int) -> None:
        """Correct a reservation to the tokens the call really used (may go below zero)."""
        self._refill(time.monotonic())
        self.level = min(self.capacity, self.level + reservation[0] - actual_tokens)
        reservation[0] = float(actual_tokens)


_WAIT_RE = re.compile(r"try again in ([0-9.hms]+)", re.I)


def retry_after_seconds(err: Exception, default: float = 15.0) -> float:
    """Seconds to wait after a 429: `retry-after` header, else Groq's "try again in 1m2.5s" text."""
    headers = getattr(getattr(err, "response", None), "headers", None) or {}
    try:
        if headers.get("retry-after"):
            return float(headers["retry-after"])
    except ValueError:
        pass
    m = _WAIT_RE.search(str(err))
    if not m:
        return default
    text = m.group(1).rstrip(".")
    if re.fullmatch(r"[\d.]+ms", text):
        return float(text[:-2]) / 1000
    total = 0.0
    for value, unit in re.findall(r"([\d.]+)([hms])", text):
        total += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total or default


# --- format translation ----------------------------------------------------------
@dataclass
class Block:
    """Minimal stand-in for SDK content blocks (text / tool_use)."""
    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict | None = None


def _get(block: Any, key: str) -> Any:
    return block.get(key) if isinstance(block, dict) else getattr(block, key, None)


def to_openai_messages(system: Any, messages: list[dict]) -> list[dict]:
    sys_text = system if isinstance(system, str) else "".join(b["text"] for b in system)
    out: list[dict] = [{"role": "system", "content": sys_text}]
    for m in messages:
        role, content = m["role"], m["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
        elif role == "assistant":
            text = "\n".join(_get(b, "text") for b in content if _get(b, "type") == "text" and _get(b, "text"))
            calls = [b for b in content if _get(b, "type") == "tool_use"]
            msg: dict = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = [{"id": _get(c, "id"), "type": "function",
                                      "function": {"name": _get(c, "name"), "arguments": json.dumps(_get(c, "input"))}}
                                     for c in calls]
            out.append(msg)
        else:  # user turn: tool results first, then any text
            for b in content:
                if _get(b, "type") == "tool_result":
                    body = _get(b, "content")
                    out.append({"role": "tool", "tool_call_id": _get(b, "tool_use_id"),
                                "content": f"ERROR: {body}" if _get(b, "is_error") else body})
            texts = [_get(b, "text") for b in content if _get(b, "type") == "text"]
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
    return out


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t["input_schema"]}} for t in tools]


def from_openai_response(resp: Any) -> SimpleNamespace:
    choice = resp.choices[0]
    msg = choice.message
    blocks: list[Block] = []
    if msg.content:
        blocks.append(Block(type="text", text=msg.content))
    for tc in msg.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            args = {"_invalid_json": tc.function.arguments}
        blocks.append(Block(type="tool_use", id=tc.id, name=tc.function.name, input=args))
    stop = {"tool_calls": "tool_use", "length": "max_tokens"}.get(choice.finish_reason, "end_turn")
    if any(b.type == "tool_use" for b in blocks):
        stop = "tool_use"
    return SimpleNamespace(model=resp.model, content=blocks, stop_reason=stop, usage=_usage(resp.usage))


def _usage(u: Any) -> SimpleNamespace:
    details = getattr(u, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
    return SimpleNamespace(input_tokens=(u.prompt_tokens or 0) - cached, output_tokens=u.completion_tokens or 0,
                           cache_read_input_tokens=cached, cache_creation_input_tokens=0)


def estimate_tokens(req: dict) -> int:
    # Groq meters prompt tokens plus a small allowance, not max_completion_tokens.
    chars = len(json.dumps(req["messages"])) + len(json.dumps(req.get("tools", [])))
    return int(chars / 3.6) + 400


def fit_context(messages: list[dict], budget_tokens: int) -> list[dict]:
    """Elide old query results (keeping the newest two) until the prompt fits the budget."""
    def size(ms):
        return sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls", ""))) for m in ms) / 3.2

    if size(messages) <= budget_tokens:
        return messages
    ms = [dict(m) for m in messages]
    tool_ix = [i for i, m in enumerate(ms) if m["role"] == "tool"]
    for i in tool_ix[:-2]:
        head = (ms[i]["content"] or "").split("\n", 1)[0]
        ms[i]["content"] = head + " [rows elided to save context; re-run the query if you need them]"
        if size(ms) <= budget_tokens:
            break
    return ms


def strict_json_schema(model: type[BaseModel]) -> dict:
    """Pydantic schema -> strict JSON schema: refs inlined, all fields required, no extras."""
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
        # drop schema metadata ("title", "default"), but never field names inside "properties"
        out = {k: walk(v) for k, v in node.items() if k not in ("default", "title", "properties")}
        if "properties" in node:
            out["properties"] = {name: walk(sub) for name, sub in node["properties"].items()}
            out["required"] = list(node["properties"])
            out["additionalProperties"] = False
        return out

    return walk(raw)


# --- the backend -----------------------------------------------------------------
class GroqLLM(LLM):
    def __init__(self, settings: Settings, tracer: Tracer, client: Any = None):
        super().__init__(settings, tracer)
        self._groq = client
        self._limiters: dict[str, TokenRateLimiter] = {}
        self._completion_avg: dict[str, float] = {}

    @property
    def groq(self):
        if self._groq is None:
            from groq import AsyncGroq

            self._groq = AsyncGroq(max_retries=2, timeout=120.0)  # 429s are handled in _send
        return self._groq

    def _chat_request(self, kwargs: dict) -> dict:
        model = kwargs["model"]
        msgs = fit_context(to_openai_messages(kwargs["system"], kwargs["messages"]), self.settings.context_budget_tokens)
        req: dict = {"model": model, "messages": msgs,
                     "max_completion_tokens": min(kwargs["max_tokens"], self.settings.max_completion_tokens)}
        effort = kwargs.get("output_config", {}).get("effort", "medium")
        if model.startswith("openai/gpt-oss"):
            req["reasoning_effort"] = effort if effort in ("low", "medium") else "high"
        elif model.startswith("qwen/"):
            req["reasoning_format"] = "hidden"
        return req

    def _expected_completion(self, model: str) -> int:
        return int(self._completion_avg.get(model, 1200))

    def _record_completion(self, model: str, tokens: int) -> None:
        prev = self._completion_avg.get(model, 1200)
        self._completion_avg[model] = 0.7 * prev + 0.3 * tokens

    async def _send(self, req: dict, agent_role: str):
        import groq

        model = req["model"]
        limiter = self._limiters.setdefault(model, TokenRateLimiter(int(self.settings.groq_tpm * 0.95)))

        def announce(seconds: float) -> None:
            if seconds >= 3 and self.tracer.on_progress:
                self.tracer.on_progress(f"[{agent_role}] waiting ~{seconds:.0f}s for the {model} rate limit")

        malformed = 0
        for _ in range(8):
            # Reserve prompt + expected output (reasoning models write long outputs).
            est = estimate_tokens(req) + self._expected_completion(model)
            slot, waited = await limiter.acquire(est, on_wait=announce)
            if waited > 0.5:
                self.tracer.event("rate_limit_wait", role=agent_role, model=model, waited_s=round(waited, 1), estimate=est)
            try:
                resp = await self.groq.chat.completions.create(**req)
            except groq.RateLimitError as e:
                limiter.settle(slot, 0)  # the rejected request used nothing; the pause below governs
                wait = retry_after_seconds(e)
                message = str(e)
                self.tracer.event("rate_limited", role=agent_role, model=model, retry_in_s=round(wait, 1),
                                  message=message[:400])
                if re.search(r"per day|\b(TPD|RPD)\b", message):
                    raise ModelStopped(f"Groq daily quota reached for {model}: {message[:200]}") from e
                limiter.pause(min(wait, 120.0))
                continue
            except groq.BadRequestError as e:
                if "tool_use_failed" in str(e) and malformed < 2:
                    malformed += 1
                    self.tracer.event("retry", role=agent_role, reason="tool_use_failed")
                    continue
                raise
            except groq.APIStatusError as e:
                if e.status_code == 413:
                    raise ModelStopped(f"request too large for the {model} rate limit") from e
                raise
            limiter.settle(slot, resp.usage.total_tokens or est)
            self._record_completion(model, resp.usage.completion_tokens or 0)
            return resp
        raise ModelStopped(f"{model}: still rate limited or malformed after repeated retries")

    async def _create(self, role: str, kwargs: dict):
        req = self._chat_request(kwargs)
        if kwargs.get("tools"):
            req["tools"] = to_openai_tools(kwargs["tools"])
            req["tool_choice"] = "auto"
        return from_openai_response(await self._send(req, role))

    async def _parse(self, role: str, kwargs: dict):
        output: type[BaseModel] = kwargs["output_format"]
        req = self._chat_request(kwargs)
        req["response_format"] = {"type": "json_schema", "json_schema": {
            "name": output.__name__, "strict": True, "schema": strict_json_schema(output)}}
        inp = out = 0
        parsed, resp = None, None
        for attempt in range(2):
            resp = await self._send(req, role)
            inp += resp.usage.prompt_tokens or 0
            out += resp.usage.completion_tokens or 0
            text = resp.choices[0].message.content or ""
            try:
                parsed = output.model_validate_json(text)
                break
            except ValidationError as e:
                self.tracer.event("retry", role=role, reason="invalid structured output", error=str(e)[:300])
                req["messages"] = req["messages"] + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"That JSON failed validation:\n{e}\nReply with corrected JSON only."}]
        stop = "max_tokens" if resp.choices[0].finish_reason == "length" and parsed is None else "end_turn"
        usage = SimpleNamespace(input_tokens=inp, output_tokens=out, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        return SimpleNamespace(model=resp.model, usage=usage, stop_reason=stop, parsed_output=parsed)
