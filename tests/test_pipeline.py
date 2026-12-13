"""End-to-end pipeline tests against the real database with a scripted model."""

import asyncio
import json

from conftest import FakeLLM, message, query_ids, tool_use

from insightforge.orchestrator import analyze, analyze_baseline
from insightforge.schemas import Plan, Report, ReportFinding, SubTask

REVENUE_SQL = ("SELECT strftime('%Y-%m', o.order_date) AS month, "
               "SUM(oi.quantity*oi.unit_price*(1-oi.discount_rate)) AS revenue "
               "FROM orders o JOIN order_items oi USING(order_id) WHERE o.status='Delivered' "
               "AND o.order_date LIKE '2025-%' GROUP BY 1 ORDER BY 1")
TOTAL_SQL = ("SELECT SUM(oi.quantity*oi.unit_price*(1-oi.discount_rate)) AS revenue FROM orders o "
             "JOIN order_items oi USING(order_id) WHERE o.status='Delivered' AND o.order_date LIKE '2025-%'")
TOTAL = 1738983.4

PLAN = Plan(restated_question="Net revenue in 2025", question_type="lookup", answer_shape="number",
            subtasks=[SubTask(id="T1", question="Total net revenue in 2025?", rationale="direct lookup")])


def finding(qids, value=TOTAL, chart=True):
    return {
        "answer": f"Net revenue in 2025 was £{value:,.0f}.", "answer_value": value, "answer_label": None,
        "key_numbers": [{"label": "net revenue 2025", "value": value, "unit": "GBP"}],
        "evidence_query_ids": qids,
        "chart": {"query_id": qids[0], "type": "line", "x": "month", "y": ["revenue"], "title": "Net revenue by month"} if chart else None,
        "assumptions": [], "confidence": "high",
    }


def analyst_turns(value=TOTAL):
    return [
        message([tool_use("run_sql", {"purpose": "monthly revenue", "query": REVENUE_SQL})]),
        message([tool_use("run_sql", {"purpose": "total revenue", "query": TOTAL_SQL})]),
        lambda kw: message([tool_use("submit_finding", finding(query_ids(kw) and [_first_id(kw)] + query_ids(kw), value))]),
    ]


def _first_id(kw):
    # the monthly query ran one turn earlier; its id is one less than the total query's
    n = int(query_ids(kw)[0][1:])
    return f"Q{n - 1}"


def verifier_turns(verdict="pass", issues=()):
    return [
        message([tool_use("run_sql", {"purpose": "recompute", "query": TOTAL_SQL})]),
        message([tool_use("submit_verdict", {"verdict": verdict, "issues": list(issues),
                                             "recomputed_value": TOTAL, "notes": "independent check"})]),
    ]


REPORT = Report(title="2025 net revenue", answer="Net revenue in 2025 was £1,738,983.", answer_value=TOTAL,
                answer_label=None, key_findings=[ReportFinding(headline="£1.74M net revenue",
                                                               detail="December was the peak month.", task_ids=["T1"])],
                caveats=[], next_questions=["How did 2025 compare with 2024?"])


def test_happy_path(settings):
    llm = FakeLLM(settings, {"planner": [PLAN], "analyst": analyst_turns(), "verifier": verifier_turns(),
                             "writer": [REPORT]})
    result = asyncio.run(analyze("What was net revenue in 2025?", settings, llm=llm))

    o = result.outcomes[0]
    assert o.status == "verified" and o.revisions == 0
    assert o.finding.evidence_query_ids == ["Q1", "Q2"]
    assert result.summary["verified"] == 1 and result.summary["queries"] == 3
    assert result.summary["cost_usd"] > 0 and result.summary["llm_calls"] == 7
    assert result.grounding.ungrounded == [] and result.grounding.checked >= 1
    assert (result.run_dir / "report.md").exists() and (result.run_dir / "charts" / "T1.png").exists()
    md = (result.run_dir / "report.md").read_text()
    assert "✅ verified" in md and "charts/T1.png" in md and "SQL appendix" in md
    saved = json.loads((result.run_dir / "result.json").read_text())
    assert saved["report"]["answer_value"] == TOTAL
    # requests carry caching, adaptive thinking, effort and refusal fallbacks
    role, req = llm.requests[1]
    assert role == "analyst" and req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["thinking"] == {"type": "adaptive"} and req["output_config"] == {"effort": "high"}
    assert req["fallbacks"] == "default" and [t["name"] for t in req["tools"]] == ["run_sql", "submit_finding"]


def test_rejected_finding_is_revised(settings):
    wrong = [
        message([tool_use("run_sql", {"purpose": "total incl. returns", "query": TOTAL_SQL.replace("o.status='Delivered'", "o.status!='Cancelled'")})]),
        lambda kw: message([tool_use("submit_finding", finding(query_ids(kw), value=1.9e6, chart=False))]),
    ]
    llm = FakeLLM(settings, {
        "planner": [PLAN],
        "analyst": wrong + analyst_turns(),
        "verifier": verifier_turns("fail", ["Includes Returned orders; net revenue counts Delivered only."]) + verifier_turns(),
        "writer": [REPORT],
    })
    result = asyncio.run(analyze("What was net revenue in 2025?", settings, llm=llm))
    o = result.outcomes[0]
    assert o.status == "verified" and o.revisions == 1
    assert o.finding.answer_value == TOTAL and o.analyst_agent == "analyst-T1-r1"
    # the revising analyst saw the reviewer's issues
    revise_prompt = [r for role, r in llm.requests if role == "analyst"][2]["messages"][0]["content"]
    assert "Delivered only" in revise_prompt


def test_ungrounded_evidence_is_rejected_then_fixed(settings):
    turns = [
        message([tool_use("run_sql", {"purpose": "total", "query": TOTAL_SQL})]),
        message([tool_use("submit_finding", finding(["Q99"], chart=False))]),  # cites a query that never ran
        lambda kw: message([tool_use("submit_finding", finding(["Q1"], chart=False))]),
    ]
    llm = FakeLLM(settings, {"planner": [PLAN], "analyst": turns, "verifier": verifier_turns(), "writer": [REPORT]})
    result = asyncio.run(analyze("What was net revenue in 2025?", settings, llm=llm))
    assert result.outcomes[0].finding.evidence_query_ids == ["Q1"]
    rejection = [r for role, r in llm.requests if role == "analyst"][2]["messages"][-1]["content"][0]
    assert rejection["is_error"] and "Q99 is not one of your successful queries" in rejection["content"]


def test_budget_exhaustion_degrades_gracefully(settings):
    settings.max_cost_usd = 0.001  # the planner call alone uses it up
    llm = FakeLLM(settings, {"planner": [PLAN], "analyst": [], "verifier": [], "writer": []})
    result = asyncio.run(analyze("What was net revenue in 2025?", settings, llm=llm))
    assert result.outcomes[0].status == "failed" and "budget" in result.outcomes[0].error
    caveats = result.report.caveats
    assert caveats[0].startswith("Not established") and "T1" in caveats[0]
    assert any("writer step did not run" in c for c in caveats)


def test_parallel_subtasks(settings):
    plan = Plan(restated_question="x", question_type="comparison", answer_shape="narrative",
                subtasks=[SubTask(id="", question=f"q{i}", rationale="") for i in range(6)])
    settings.max_subtasks = 3

    def submit(kw):
        return message([tool_use("submit_finding", finding(query_ids(kw), chart=False))])

    run = message([tool_use("run_sql", {"purpose": "total", "query": TOTAL_SQL})])
    llm = FakeLLM(settings, {"planner": [plan], "analyst": [run, run, run, submit, submit, submit],
                             "verifier": verifier_turns() * 3, "writer": [REPORT]})
    result = asyncio.run(analyze("compare", settings, llm=llm))
    assert [o.task.id for o in result.outcomes] == ["T1", "T2", "T3"]  # capped and renumbered


def test_baseline(settings):
    llm = FakeLLM(settings, {"baseline": [
        message([tool_use("run_sql", {"purpose": "total", "query": TOTAL_SQL})]),
        lambda kw: message([tool_use("submit_answer", finding(query_ids(kw), chart=False))]),
    ]})
    b = asyncio.run(analyze_baseline("What was net revenue in 2025?", settings, llm=llm))
    assert b.finding.answer_value == TOTAL and b.summary["llm_calls"] == 2


def test_loop_reminds_then_gives_up(settings):
    text_only = message([{"type": "text", "text": "I think it's about £1.7M."}], stop="end_turn")
    llm = FakeLLM(settings, {"baseline": [text_only, text_only]})
    b = asyncio.run(analyze_baseline("What was net revenue in 2025?", settings, llm=llm))
    assert b.finding is None
    assert "submit_answer" in llm.requests[1][1]["messages"][-1]["content"]


def test_planner_repairs_cross_referencing_plan(settings):
    from insightforge.agents.planner import run_planner
    from insightforge.orchestrator import make_context

    bad = Plan(restated_question="x", question_type="diagnostic", answer_shape="narrative", subtasks=[
        SubTask(id="T1", question="Which products had a return rate above 20% in 2025?", rationale=""),
        SubTask(id="T2", question="For the products found in T1, count Damaged Item tickets by month.", rationale="")])
    good = Plan(restated_question="x", question_type="diagnostic", answer_shape="narrative", subtasks=[
        SubTask(id="T1", question="Which products had a return rate above 20% in 2025?", rationale=""),
        SubTask(id="T2", question="Which products had the most Damaged Item tickets per month in 2025?", rationale="")])
    llm = FakeLLM(settings, {"planner": [bad, good]})
    ctx = make_context(settings, None, llm=llm)
    plan = asyncio.run(run_planner(ctx, "Is any product showing a quality problem?"))
    assert [t.question for t in plan.subtasks] == [t.question for t in good.subtasks]
    assert "T2" in llm.requests[1][1]["messages"][0]["content"]
