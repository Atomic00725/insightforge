"""Read-only, guarded SQL access for agents.

Defense in depth. Model-written SQL is untrusted input:
  1. the database file is opened read-only (`mode=ro`)
  2. a static check allows only one SELECT/WITH statement
  3. an SQLite authorizer denies everything except reads and function calls
     (no ATTACH, PRAGMA, writes or schema changes, even inside a CTE)
  4. a progress handler cancels queries that run past the time limit
  5. result sets are capped at `max_rows`
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)


class SQLGuardError(ValueError):
    pass


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool
    elapsed_ms: float


def _strip_literals_and_comments(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    sql = re.sub(r'"(?:[^"]|"")*"', '""', sql)
    return sql


def validate_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise SQLGuardError("empty query")
    skeleton = _strip_literals_and_comments(cleaned)
    if ";" in skeleton:
        raise SQLGuardError("only one statement per query is allowed")
    first = skeleton.strip().split(None, 1)[0].upper() if skeleton.strip() else ""
    if first not in ("SELECT", "WITH"):
        raise SQLGuardError("only read-only SELECT (or WITH ... SELECT) queries are allowed")
    return cleaned


def _authorizer(action, arg1, arg2, db_name, trigger):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


class Database:
    def __init__(self, path: str | Path, timeout_s: float = 10.0, max_rows: int = 500):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} not found - run `python -m insightforge data` first")
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        docs = self.path.with_suffix(".docs.json")
        self.docs: dict = json.loads(docs.read_text()) if docs.exists() else {}

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        return conn

    def execute(self, sql: str, max_rows: int | None = None) -> QueryResult:
        """Run one guarded read-only query. Raises SQLGuardError or sqlite3.Error."""
        sql = validate_sql(sql)
        limit = max_rows or self.max_rows
        conn = self._connect()
        deadline = time.monotonic() + self.timeout_s
        try:
            conn.set_authorizer(_authorizer)
            conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
            t0 = time.perf_counter()
            try:
                cur = conn.execute(sql)
                rows = cur.fetchmany(limit + 1)
            except sqlite3.OperationalError as e:
                if "interrupted" in str(e):
                    raise SQLGuardError(f"query exceeded the {self.timeout_s:.0f}s time limit") from e
                raise
            except sqlite3.DatabaseError as e:
                if "not authorized" in str(e):
                    raise SQLGuardError("query uses an operation that is not allowed (read-only access)") from e
                raise
            columns = [d[0] for d in cur.description or []]
            return QueryResult(columns, rows[:limit], len(rows) > limit, (time.perf_counter() - t0) * 1000)
        finally:
            conn.close()

    # --- schema context for prompts -------------------------------------
    def _raw(self, sql: str) -> list[tuple]:
        conn = self._connect()
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()

    def tables(self) -> list[str]:
        rows = self._raw("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
        return [r[0] for r in rows]

    def schema_context(self) -> str:
        """Compact, deterministic description of the database for system prompts.

        Includes column types, row counts, value lists for low-cardinality text
        columns, date ranges, the docs sidecar and the metric definitions.
        """
        tdocs = self.docs.get("tables", {})
        out = []
        if self.docs.get("description"):
            out.append(self.docs["description"])
        for table in self.tables():
            n = self._raw(f'SELECT COUNT(*) FROM "{table}"')[0][0]
            doc = tdocs.get(table, {})
            out.append(f"\n### {table} ({n:,} rows)" + (f" - {doc['_']}" if doc.get("_") else ""))
            for _, col, ctype, *_ in self._raw(f'PRAGMA table_info("{table}")'):
                line = f"- {col} {ctype}"
                if ctype == "TEXT":
                    distinct = self._raw(f'SELECT COUNT(DISTINCT "{col}") FROM "{table}"')[0][0]
                    if distinct <= 12:
                        vals = [r[0] for r in self._raw(f'SELECT DISTINCT "{col}" FROM "{table}" ORDER BY 1')]
                        line += f" values: {vals}"
                    elif "date" in col or col == "month":
                        lo, hi = self._raw(f'SELECT MIN("{col}"), MAX("{col}") FROM "{table}"')[0]
                        line += f" range: {lo} .. {hi}"
                if doc.get(col):
                    line += f" -- {doc[col]}"
                out.append(line)
        metrics = self.docs.get("metrics")
        if metrics:
            out.append("\n### Metric definitions (always use these)")
            out.extend(f"- {k}: {v}" for k, v in metrics.items())
        return "\n".join(out)
