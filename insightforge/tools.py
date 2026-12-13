"""Tools exposed to agents, and the shared query log.

Every query an agent runs is stored in the QueryLog under an ID (Q1, Q2, ...).
Findings must cite these IDs as evidence, and charts are rendered from the
stored rows. Numbers in reports can therefore be traced back to real query
results, not to text the model wrote.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, ValidationError

from .db import Database, SQLGuardError
from .tracing import Tracer


@dataclass
class QueryRecord:
    id: str
    agent: str
    purpose: str
    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0


class QueryLog:
    def __init__(self) -> None:
        self.records: dict[str, QueryRecord] = {}

    def add(self, rec_kwargs: dict) -> QueryRecord:
        qid = f"Q{len(self.records) + 1}"
        rec = QueryRecord(id=qid, **rec_kwargs)
        self.records[qid] = rec
        return rec

    def get(self, qid: str) -> QueryRecord | None:
        return self.records.get(qid.strip().upper())

    def owned_ok(self, qid: str, agent: str) -> QueryRecord | None:
        rec = self.get(qid)
        if rec and rec.agent == agent and rec.error is None:
            return rec
        return None


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) < 1e15 else str(v)
    return "NULL" if v is None else str(v)


def format_result(rec: QueryRecord, max_rows: int) -> str:
    if rec.error:
        return f"{rec.id} failed: {rec.error}"
    shown = rec.rows[:max_rows]
    lines = [" | ".join(rec.columns)]
    lines += [" | ".join(_fmt(v) for v in row) for row in shown]
    more = len(rec.rows) - len(shown)
    note = f"{rec.id}: {len(rec.rows)}{'+' if rec.truncated else ''} rows"
    if more > 0 or rec.truncated:
        note += f" (showing first {len(shown)}; aggregate further in SQL if you need the rest)"
    return note + "\n" + "\n".join(lines)


RUN_SQL_TOOL = {
    "name": "run_sql",
    "description": (
        "Run one read-only SQLite SELECT query against the database. Returns a query ID "
        "(e.g. Q4) followed by the result rows. Aggregate in SQL instead of pulling raw rows. "
        "Cite the query IDs as evidence when you submit."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "purpose": {"type": "string", "description": "What this query checks, in a few words."},
            "query": {"type": "string", "description": "A single SQLite SELECT or WITH ... SELECT statement."},
        },
        "required": ["purpose", "query"],
        "additionalProperties": False,
    },
}


Handler = Callable[[dict], Awaitable[tuple[str, bool]]]


class Toolbox:
    """The tools of one agent: run_sql, optional extras, and a terminal submit tool.

    The agent loop ends when the submit tool receives input that passes
    `validate_submit`. Invalid submissions go back to the model as tool errors.
    """

    def __init__(self, *, db: Database, log: QueryLog, tracer: Tracer, agent: str, rows_shown: int,
                 submit_name: str, submit_description: str, submit_schema: dict,
                 validate_submit: Callable[[dict], BaseModel],
                 extra_tools: list[tuple[dict, Handler]] | None = None):
        self.db, self.log, self.tracer, self.agent = db, log, tracer, agent
        self.rows_shown = rows_shown
        self.submit_name = submit_name
        self.validate_submit = validate_submit
        self.submitted: BaseModel | None = None
        self.handlers: dict[str, Handler] = {"run_sql": self._run_sql}
        self.specs: list[dict] = [RUN_SQL_TOOL]
        for spec, handler in extra_tools or []:
            self.specs.append(spec)
            self.handlers[spec["name"]] = handler
        self.specs.append({
            "name": submit_name, "description": submit_description,
            "strict": True, "input_schema": submit_schema,
        })

    async def run(self, name: str, tool_input: dict) -> tuple[str, bool]:
        if "_invalid_json" in tool_input:
            return "Your tool arguments were not valid JSON. Call the tool again with valid JSON arguments.", True
        if name == self.submit_name:
            return self._submit(tool_input)
        handler = self.handlers.get(name)
        if handler is None:
            return f"unknown tool {name!r}", True
        return await handler(tool_input)

    async def _run_sql(self, tool_input: dict) -> tuple[str, bool]:
        sql = str(tool_input.get("query", ""))
        purpose = str(tool_input.get("purpose", ""))
        try:
            res = await asyncio.to_thread(self.db.execute, sql)
            rec = self.log.add(dict(agent=self.agent, purpose=purpose, sql=sql, columns=res.columns,
                                    rows=res.rows, truncated=res.truncated, elapsed_ms=res.elapsed_ms))
        except (SQLGuardError, sqlite3.Error) as e:
            rec = self.log.add(dict(agent=self.agent, purpose=purpose, sql=sql, error=str(e)))
        self.tracer.event("sql", agent=self.agent, query_id=rec.id, purpose=purpose, sql=sql,
                          rows=len(rec.rows), error=rec.error, elapsed_ms=round(rec.elapsed_ms, 1))
        return format_result(rec, self.rows_shown), rec.error is not None

    def _submit(self, tool_input: dict) -> tuple[str, bool]:
        try:
            self.submitted = self.validate_submit(tool_input)
        except (ValidationError, ValueError) as e:
            self.tracer.event("submit_rejected", agent=self.agent, error=str(e))
            return f"Submission rejected, fix these problems and call {self.submit_name} again:\n{e}", True
        self.tracer.event("submit", agent=self.agent, output=json.loads(self.submitted.model_dump_json()))
        return "Submitted.", False
