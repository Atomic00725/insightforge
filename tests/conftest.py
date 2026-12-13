import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from anthropic.types.beta import BetaMessage

from insightforge.config import Settings
from insightforge.datagen import generate
from insightforge.llm import LLM
from insightforge.tracing import Tracer


@pytest.fixture(scope="session")
def db_path(tmp_path_factory) -> Path:
    return generate(tmp_path_factory.mktemp("data") / "shop.db")


@pytest.fixture
def settings(db_path, tmp_path) -> Settings:
    return Settings(db_path=db_path, runs_dir=tmp_path / "runs")


def message(content: list[dict], stop: str = "tool_use", inp: int = 1200, out: int = 300) -> BetaMessage:
    return BetaMessage.model_validate({
        "id": f"msg_{uuid.uuid4().hex[:8]}", "type": "message", "role": "assistant",
        "model": "claude-opus-5-5", "content": content, "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": inp, "output_tokens": out, "cache_read_input_tokens": 800},
    })


def tool_use(name: str, tool_input: dict) -> dict:
    return {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:10]}", "name": name, "input": tool_input}


def query_ids(kwargs: dict) -> list[str]:
    """Query ids returned to the model in the most recent tool results."""
    last = kwargs["messages"][-1]["content"]
    text = " ".join(b.get("content", "") for b in last if isinstance(b, dict)) if isinstance(last, list) else last
    return re.findall(r"\b(Q\d+): \d+", text)


class FakeLLM(LLM):
    """Scripted stand-in for the API. Each role has a queue of responses; an entry
    may be a callable that receives the request kwargs (to read query ids)."""

    def __init__(self, settings: Settings, scripts: dict[str, list]):
        super().__init__(settings, Tracer(), client=None)
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.requests: list[tuple[str, dict]] = []

    def _next(self, role: str, kwargs: dict):
        kwargs = {**kwargs, "messages": list(kwargs["messages"])}  # snapshot: the loop appends later
        self.requests.append((role, kwargs))
        item = self.scripts[role].pop(0)
        return item(kwargs) if callable(item) else item

    async def _create(self, role, kwargs):
        return self._next(role, kwargs)

    async def _parse(self, role, kwargs):
        parsed = self._next(role, kwargs)
        return SimpleNamespace(model="claude-opus-5-5", stop_reason="end_turn", parsed_output=parsed,
                               usage=SimpleNamespace(input_tokens=1500, output_tokens=400,
                                                     cache_creation_input_tokens=0, cache_read_input_tokens=0))
