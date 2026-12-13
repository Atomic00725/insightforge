"""Command line interface.

    python -m insightforge data                       # build the demo database
    python -m insightforge schema                     # print the schema context the agents see
    python -m insightforge ask "Why did North revenue fall in H2 2025?"
    python -m insightforge baseline "What was net revenue in 2025?"
    python -m insightforge eval --systems multi single --limit 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import anthropic

from .config import Settings


def _settings(args) -> Settings:
    overrides = {}
    if getattr(args, "db", None):
        overrides["db_path"] = Path(args.db)
    if getattr(args, "budget", None):
        overrides["max_cost_usd"] = args.budget
    if getattr(args, "provider", None):
        overrides["provider"] = args.provider
    return Settings.from_env(**overrides)


def cmd_data(args) -> None:
    from .datagen import generate

    path = generate(args.out)
    print(f"wrote {path} and {path.with_suffix('.docs.json')}")


def cmd_schema(args) -> None:
    from .db import Database

    print(Database(_settings(args).db_path).schema_context())


def cmd_ask(args) -> None:
    from .orchestrator import analyze

    settings = _settings(args)
    result = asyncio.run(analyze(args.question, settings, on_event=lambda m: print(f"  · {m}", flush=True)))
    r = result.report
    print("\n" + "=" * 72)
    print(r.title)
    print("=" * 72)
    print(r.answer + "\n")
    for i, f in enumerate(r.key_findings, 1):
        print(f"{i}. {f.headline}\n   {f.detail}")
    s = result.summary
    print(f"\n{s['verified']}/{s['subtasks']} sub-questions verified · {s['revisions']} revision(s) · "
          f"{s['queries']} queries · {s['llm_calls']} model calls · ${s['cost_usd']:.3f} · {s['wall_time_s']}s · "
          f"grounding {result.grounding.grounded}/{result.grounding.checked}")
    print(f"report: {result.run_dir / 'report.md'}")


def cmd_baseline(args) -> None:
    from .orchestrator import analyze_baseline

    b = asyncio.run(analyze_baseline(args.question, _settings(args)))
    print(json.dumps({"finding": b.finding.model_dump() if b.finding else None, "summary": b.summary}, indent=2))


def cmd_eval(args) -> None:
    from .evals import run_eval

    def show(r):
        mark = "✅" if r.correct else "❌"
        print(f"  {mark} {r.id:<4} {r.system:<6} expected={r.expected!s:.12} got={r.got!s:.12} "
              f"${r.cost_usd:.3f} {r.latency_s}s {r.error or ''}", flush=True)

    summary, out = asyncio.run(run_eval(
        _settings(args), Path(args.questions), args.systems, ids=args.ids, limit=args.limit,
        concurrency=args.concurrency, on_result=show))
    print(json.dumps(summary, indent=2))
    print(f"results: {out / 'results.md'}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="insightforge", description="Multi-agent data analyst")
    p.add_argument("--db", help="SQLite database (default data/shop.db or $INSIGHTFORGE_DB)")
    p.add_argument("--budget", type=float, help="max USD per run (default 3.0 or $INSIGHTFORGE_MAX_COST_USD)")
    p.add_argument("--provider", choices=["anthropic", "groq"],
                   help="model provider (default $INSIGHTFORGE_PROVIDER; groq if only GROQ_API_KEY is set)")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data", help="generate the demo database")
    d.add_argument("--out", default="data/shop.db")
    d.set_defaults(fn=cmd_data)

    sub.add_parser("schema", help="print the schema context given to agents").set_defaults(fn=cmd_schema)

    a = sub.add_parser("ask", help="answer a question with the multi-agent pipeline")
    a.add_argument("question")
    a.set_defaults(fn=cmd_ask)

    b = sub.add_parser("baseline", help="answer a question with the single-agent baseline")
    b.add_argument("question")
    b.set_defaults(fn=cmd_baseline)

    e = sub.add_parser("eval", help="run the eval set")
    e.add_argument("--questions", default="evals/questions.json")
    e.add_argument("--systems", nargs="+", default=["multi", "single"], choices=["multi", "single"])
    e.add_argument("--ids", nargs="*")
    e.add_argument("--limit", type=int)
    e.add_argument("--concurrency", type=int, default=2)
    e.set_defaults(fn=cmd_eval)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except FileNotFoundError as e:
        sys.exit(str(e))
    except Exception as e:  # provider errors (Groq) share Anthropic-like class names
        if type(e).__module__.split(".")[0] != "groq":
            raise_anthropic(e)
        status = getattr(e, "status_code", None)
        if status == 401:
            sys.exit("Groq authentication failed: set GROQ_API_KEY.")
        if status == 429:
            sys.exit("Groq rate limit still exceeded after retries; lower --concurrency or INSIGHTFORGE_GROQ_TPM.")
        sys.exit(f"Groq API error{f' {status}' if status else ''}: {e}")


def raise_anthropic(e: Exception) -> None:
    try:
        raise e
    except anthropic.AuthenticationError:
        sys.exit("Anthropic authentication failed: run `ant auth login` or set ANTHROPIC_API_KEY.")
    except anthropic.PermissionDeniedError as e:
        sys.exit(f"Permission denied by the API: {e.message}")
    except anthropic.NotFoundError as e:
        sys.exit(f"Model or endpoint not found (check INSIGHTFORGE_MODEL*): {e.message}")
    except anthropic.RateLimitError:
        sys.exit("Still rate limited after retries; lower INSIGHTFORGE_MAX_PARALLEL or --concurrency.")
    except anthropic.BadRequestError as e:
        sys.exit(f"Bad request: {e.message}")
    except anthropic.APIStatusError as e:
        sys.exit(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the Anthropic API (network error).")
