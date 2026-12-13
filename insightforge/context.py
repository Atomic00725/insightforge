"""Shared state for one analysis run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .config import Settings
from .db import Database
from .llm import LLM
from .tools import QueryLog
from .tracing import Tracer


@dataclass
class RunContext:
    settings: Settings
    llm: LLM
    db: Database
    tracer: Tracer
    schema: str
    log: QueryLog = field(default_factory=QueryLog)
    on_event: Callable[[str], None] = lambda msg: None

    def say(self, msg: str) -> None:
        self.tracer.event("progress", message=msg)
        self.on_event(msg)
