"""Groq backend: format translation, context fitting, rate limiting, and a full loop with a fake client."""

import asyncio
import json
import time
from types import SimpleNamespace as NS

from insightforge.config import Settings
from insightforge.groq_llm import (Block, GroqLLM, TokenRateLimiter, fit_context, from_openai_response,
                                   strict_json_schema, to_openai_messages)
from insightforge.orchestrator import analyze_baseline
from insightforge.schemas import Report
from insightforge.tracing import Tracer

TOTAL_SQL = ("SELECT SUM(oi.quantity*oi.unit_price*(1-oi.discount_rate)) AS revenue FROM orders o "
             "JOIN order_items oi USING(order_id) WHERE o.status='Delivered' AND o.order_date LIKE '2025-%'")


def completion(content=None, tool_calls=(), finish="stop", model="openai/gpt-oss-120b"):
    calls = [NS(id=i, function=NS(name=n, arguments=a)) for i, n, a in tool_calls]
    return NS(model=model, choices=[NS(finish_reason=finish, message=NS(content=content, tool_calls=calls or None))],
              usage=NS(prompt_tokens=900, completion_tokens=120, total_tokens=1020, prompt_tokens_details=None))


def test_message_translation_round_trip():
    msgs = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": [Block(type="text", text="let me check"),
                                          Block(type="tool_use", id="c1", name="run_sql", input={"query": "SELECT 1"})]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "bad", "is_error": True},
                                     {"type": "text", "text": "one turn left"}]},
    ]
    out = to_openai_messages([{"type": "text", "text": "SYS", "cache_control": {}}], msgs)
    assert out[0] == {"role": "system", "content": "SYS"}
    assert out[2]["tool_calls"][0]["function"] == {"name": "run_sql", "arguments": '{"query": "SELECT 1"}'}
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "ERROR: bad"}
    assert out[4] == {"role": "user", "content": "one turn left"}


def test_response_translation():
    r = from_openai_response(completion(tool_calls=[("c1", "run_sql", '{"query": "SELECT 1"}'), ("c2", "x", "{oops")],
                                        finish="tool_calls"))
    assert r.stop_reason == "tool_use"
    assert r.content[0].input == {"query": "SELECT 1"} and r.content[1].input == {"_invalid_json": "{oops"}
    assert r.usage.input_tokens == 900 and r.usage.output_tokens == 120
    assert from_openai_response(completion("hi", finish="length")).stop_reason == "max_tokens"


def test_fit_context_elides_old_results_only():
    big = "Q1: 40 rows\n" + "x | y\n" * 2000
    msgs = [{"role": "system", "content": "s"}] + [{"role": "tool", "tool_call_id": str(i), "content": big} for i in range(4)]
    fitted = fit_context(msgs, budget_tokens=4000)
    assert "elided" in fitted[1]["content"] and fitted[1]["content"].startswith("Q1: 40 rows")
    assert fitted[-1]["content"] == big and fitted[-2]["content"] == big
    assert msgs[1]["content"] == big  # original untouched


def test_strict_schema_keeps_field_names():
    s = strict_json_schema(Report)
    assert "title" in s["properties"] and s["required"] == list(s["properties"])
    assert s["additionalProperties"] is False and "$ref" not in json.dumps(s)
    item = s["properties"]["key_findings"]["items"]
    assert item["required"] == ["headline", "detail", "task_ids"] and item["additionalProperties"] is False


def test_rate_limiter_waits_for_refill():
    async def go():
        lim = TokenRateLimiter(100, window_s=1.0)  # refills 100 tokens/s
        a, waited = await lim.acquire(80)
        assert waited < 0.05
        lim.settle(a, 90)  # used 10 more than reserved: ~10 left
        announced = []
        _, waited = await lim.acquire(50, on_wait=announced.append)
        return waited, announced

    waited, announced = asyncio.run(go())
    assert 0.35 <= waited < 0.6  # needs ~40 more tokens at 100/s
    assert len(announced) == 1 and 0.3 < announced[0] < 0.45


def test_rate_limiter_admits_waiter_once_reservation_settles():
    """A waiter gets in as soon as an in-flight call settles below its estimate."""
    async def go():
        lim = TokenRateLimiter(100, window_s=5.0, recheck_s=0.05)  # refills 20 tokens/s
        a, _ = await lim.acquire(70)  # in-flight call, estimated high: 30 left

        async def call_returns():
            await asyncio.sleep(0.2)
            lim.settle(a, 30)  # it actually used less: 40 credited back

        asyncio.create_task(call_returns())
        _, waited = await lim.acquire(60)  # refill alone would take 1.5s
        return waited

    assert 0.15 <= asyncio.run(go()) < 0.6


def test_rate_limiter_refill_matches_groq_measurement():
    # Groq, 8,000 TPM: after 1,594 tokens it reported a full refill in 11.97s.
    lim = TokenRateLimiter(8000)
    lim.level, lim.updated = 8000 - 1594, 0.0
    assert abs(lim._time_to_fit(0.0, 8000) - 11.955) < 0.01
    assert lim._time_to_fit(0.0, 6000) == 0.0


def test_settings_pick_groq_models(monkeypatch):
    monkeypatch.delenv("INSIGHTFORGE_PROVIDER", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    s = Settings.from_env()
    assert s.provider == "groq" and s.models["analyst"] == "openai/gpt-oss-120b"
    assert s.models["verifier"].startswith("qwen/") and s.rows_shown_to_model == 20
    assert Settings().models["analyst"] == "claude-opus-5-5"


def test_full_tool_loop_through_groq_backend(settings):
    settings = Settings(provider="groq", db_path=settings.db_path, runs_dir=settings.runs_dir)
    requests = []

    def submit(req):
        tool_msg = req["messages"][-1]
        assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1"
        qid = tool_msg["content"].split(":")[0]
        args = {"answer": "£1.74M", "answer_value": 1738983.4, "answer_label": None,
                "key_numbers": [{"label": "rev", "value": 1738983.4, "unit": "GBP"}],
                "evidence_query_ids": [qid], "chart": None, "assumptions": [], "confidence": "high"}
        return completion(tool_calls=[("c2", "submit_answer", json.dumps(args))], finish="tool_calls")

    script = [lambda req: completion(tool_calls=[("c1", "run_sql", json.dumps({"purpose": "t", "query": TOTAL_SQL}))],
                                     finish="tool_calls"), submit]

    async def create(**req):
        requests.append(req)
        return script.pop(0)(req)

    fake = NS(chat=NS(completions=NS(create=create)))
    llm = GroqLLM(settings, Tracer(), client=fake)
    b = asyncio.run(analyze_baseline("What was net revenue in 2025?", settings, llm=llm))
    assert b.finding.answer_value == 1738983.4
    assert requests[0]["tools"][0]["function"]["name"] == "run_sql"
    assert requests[0]["reasoning_effort"] == "medium" and "fallbacks" not in requests[0]


def test_retry_after_parsing():
    from insightforge.groq_llm import retry_after_seconds

    assert abs(retry_after_seconds(Exception("Please try again in 35.5s. Need more")) - 35.5) < 1e-6
    assert retry_after_seconds(Exception("try again in 1m26.4s.")) == 86.4
    assert retry_after_seconds(Exception("try again in 770ms")) == 0.77
    assert retry_after_seconds(Exception("no hint"), default=9) == 9


def test_rate_limited_call_waits_and_retries(settings):
    import groq
    import httpx

    settings = Settings(provider="groq", db_path=settings.db_path, runs_dir=settings.runs_dir)
    calls = []

    async def create(**req):
        calls.append(time.monotonic())
        if len(calls) == 1:
            resp = httpx.Response(429, request=httpx.Request("POST", "https://x"))
            raise groq.RateLimitError("Rate limit reached ... Please try again in 0.3s.", response=resp, body=None)
        return completion("ok")

    llm = GroqLLM(settings, Tracer(), client=NS(chat=NS(completions=NS(create=create))))
    out = asyncio.run(llm._send({"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": "hi"}]}, "analyst"))
    assert out.choices[0].message.content == "ok"
    assert calls[1] - calls[0] >= 0.3
    assert any(e["kind"] == "rate_limited" for e in llm.tracer.events)
