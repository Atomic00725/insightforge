"""Evaluation harness: multi-agent pipeline vs. single-agent baseline.

Expected answers come from reference SQL run against the same database, so the
eval stays correct if the dataset is regenerated. Grading is deterministic:
  number   headline answer_value within 1% (or 0.05 absolute); 0-1 vs 0-100 scale accepted
  entity   headline answer_label matches the expected entity (months accept names)
  insight  every keyword group is mentioned in the answer (checks the planted root cause)
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .config import Settings
from .db import Database
from .orchestrator import analyze, analyze_baseline

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]


@dataclass
class EvalCase:
    id: str
    kind: str
    question: str
    sql: str | None = None
    keywords: list[list[str]] = field(default_factory=list)
    expected: float | str | None = None


@dataclass
class CaseResult:
    id: str
    system: str
    kind: str
    correct: bool
    expected: float | str | None
    got: float | str | None
    cost_usd: float
    latency_s: float
    llm_calls: int
    error: str | None = None


def load_cases(path: Path, db: Database) -> list[EvalCase]:
    cases = []
    for raw in json.loads(path.read_text()):
        case = EvalCase(**raw)
        if case.sql:
            case.expected = db.execute(case.sql).rows[0][0]
        cases.append(case)
    return cases


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def grade_number(expected: float, got: float | None) -> bool:
    if got is None:
        return False
    for candidate in (got, got * 100, got / 100):
        if abs(candidate - expected) <= max(abs(expected) * 0.01, 0.05):
            return True
    return False


def grade_entity(expected: str, got: str | None) -> bool:
    if not got:
        return False
    exp, g = _norm(str(expected)), _norm(got)
    if exp and (exp == g or exp in g):
        return True
    m = re.fullmatch(r"(\d{4})-(\d{2})", str(expected))
    if m:  # "2025-12" also accepts "December 2025" / "Dec 2025"
        name = MONTHS[int(m.group(2)) - 1]
        return (name in g or name[:3] in g.split()) and (m.group(1) in g or len(g.split()) == 1)
    return False


def grade_insight(keywords: list[list[str]], text: str) -> bool:
    low = text.lower()
    return all(any(k in low for k in group) for group in keywords)


def grade(case: EvalCase, value: float | None, label: str | None, text: str) -> tuple[bool, float | str | None]:
    if case.kind == "number":
        return grade_number(float(case.expected), value), value
    if case.kind == "entity":
        return grade_entity(str(case.expected), label), label
    return grade_insight(case.keywords, text), None


async def _run_case(case: EvalCase, system: str, settings: Settings) -> CaseResult:
    t0 = time.perf_counter()
    try:
        if system == "multi":
            r = await analyze(case.question, settings, save=True)
            rep = r.report
            text = rep.answer + "\n" + "\n".join(f"{f.headline} {f.detail}" for f in rep.key_findings)
            ok, got = grade(case, rep.answer_value, rep.answer_label, text)
            s = r.summary
        else:
            b = await analyze_baseline(case.question, settings)
            f = b.finding
            ok, got = grade(case, f.answer_value if f else None, f.answer_label if f else None,
                            f.answer if f else "")
            s = b.summary
        return CaseResult(case.id, system, case.kind, ok, case.expected, got, s["cost_usd"],
                          round(time.perf_counter() - t0, 1), s["llm_calls"])
    except Exception as e:  # keep the eval running; record the failure
        return CaseResult(case.id, system, case.kind, False, case.expected, None, 0.0,
                          round(time.perf_counter() - t0, 1), 0, error=f"{type(e).__name__}: {e}")


def _summarise(results: list[CaseResult]) -> dict:
    out: dict = {}
    for system in sorted({r.system for r in results}):
        rs = [r for r in results if r.system == system]
        by_kind = {}
        for kind in ("number", "entity", "insight"):
            k = [r for r in rs if r.kind == kind]
            if k:
                by_kind[kind] = f"{sum(r.correct for r in k)}/{len(k)}"
        out[system] = {
            "accuracy": round(sum(r.correct for r in rs) / len(rs), 3),
            "correct": f"{sum(r.correct for r in rs)}/{len(rs)}",
            "by_kind": by_kind,
            "total_cost_usd": round(sum(r.cost_usd for r in rs), 3),
            "avg_cost_usd": round(sum(r.cost_usd for r in rs) / len(rs), 4),
            "avg_latency_s": round(sum(r.latency_s for r in rs) / len(rs), 1),
            "errors": sum(r.error is not None for r in rs),
        }
    return out


def _markdown(summary: dict, results: list[CaseResult], settings: Settings) -> str:
    lines = ["# InsightForge eval results", "",
             f"Models: {settings.models} · effort: {settings.effort}", "",
             "| System | Accuracy | Number | Entity | Insight | Avg cost | Avg latency | Errors |",
             "|---|---|---|---|---|---|---|---|"]
    for system, s in summary.items():
        bk = s["by_kind"]
        lines.append(f"| {system} | {s['correct']} ({s['accuracy']:.0%}) | {bk.get('number', '-')} | "
                     f"{bk.get('entity', '-')} | {bk.get('insight', '-')} | ${s['avg_cost_usd']:.3f} | "
                     f"{s['avg_latency_s']}s | {s['errors']} |")
    lines += ["", "| Case | System | Correct | Expected | Got | Cost | Latency | Error |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: (r.id, r.system)):
        exp = f"{r.expected:.4g}" if isinstance(r.expected, float) else (r.expected or "-")
        got = f"{r.got:.4g}" if isinstance(r.got, float) else (r.got or "-")
        lines.append(f"| {r.id} | {r.system} | {'✅' if r.correct else '❌'} | {exp} | {got} | "
                     f"${r.cost_usd:.3f} | {r.latency_s}s | {r.error or ''} |")
    return "\n".join(lines) + "\n"


async def run_eval(settings: Settings, questions: Path, systems: list[str], ids: list[str] | None = None,
                   limit: int | None = None, concurrency: int = 2, out_dir: Path = Path("evals/results"),
                   on_result=None) -> tuple[dict, Path]:
    db = Database(settings.db_path)
    cases = load_cases(questions, db)
    if ids:
        cases = [c for c in cases if c.id in ids]
    if limit:
        cases = cases[:limit]
    sem = asyncio.Semaphore(concurrency)

    async def one(case: EvalCase, system: str) -> CaseResult:
        async with sem:
            r = await _run_case(case, system, settings)
        if on_result:
            on_result(r)
        return r

    results = await asyncio.gather(*(one(c, s) for c in cases for s in systems))
    summary = _summarise(list(results))
    out = out_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"summary": summary, "settings": {"models": settings.models, "effort": settings.effort},
         "results": [asdict(r) for r in results]}, indent=2, default=str))
    (out / "results.md").write_text(_markdown(summary, list(results), settings))
    return summary, out
