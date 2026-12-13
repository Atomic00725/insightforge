"""Typed contracts passed between agents.

Pydantic models are used both for structured outputs (planner, writer) and to
validate the input of the "submit" tools that end each tool-using agent's loop.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel


# --- planner -----------------------------------------------------------------
class SubTask(BaseModel):
    id: str
    question: str
    rationale: str


class Plan(BaseModel):
    restated_question: str
    question_type: Literal["lookup", "comparison", "trend", "diagnostic", "open_ended"]
    answer_shape: Literal["number", "entity", "narrative"]
    subtasks: list[SubTask]


# --- analyst -----------------------------------------------------------------
class KeyNumber(BaseModel):
    label: str
    value: float
    unit: str


class ChartSpec(BaseModel):
    query_id: str
    type: Literal["bar", "line"]
    x: str
    y: list[str]
    title: str


class Finding(BaseModel):
    answer: str
    answer_value: Optional[float]
    answer_label: Optional[str]
    key_numbers: list[KeyNumber]
    evidence_query_ids: list[str]
    chart: Optional[ChartSpec]
    assumptions: list[str]
    confidence: Literal["high", "medium", "low"]


# --- verifier ----------------------------------------------------------------
class Verdict(BaseModel):
    verdict: Literal["pass", "fail"]
    issues: list[str]
    recomputed_value: Optional[float]
    notes: str


# --- writer ------------------------------------------------------------------
class ReportFinding(BaseModel):
    headline: str
    detail: str
    task_ids: list[str]


class Report(BaseModel):
    title: str
    answer: str
    answer_value: Optional[float]
    answer_label: Optional[str]
    key_findings: list[ReportFinding]
    caveats: list[str]
    next_questions: list[str]


# --- JSON schemas for strict submit tools ------------------------------------
# Hand-written (rather than generated) so they satisfy strict tool use:
# every property required, optional values expressed as nullable types.
_NUM = {"type": "number"}
_STR = {"type": "string"}

KEY_NUMBERS_SCHEMA = {
    "type": "array",
    "description": "Every number your answer relies on, exactly as computed by your queries.",
    "items": {
        "type": "object",
        "properties": {"label": _STR, "value": _NUM, "unit": {"type": "string", "description": "e.g. GBP, %, orders, units"}},
        "required": ["label", "value", "unit"],
        "additionalProperties": False,
    },
}

FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "Direct 1-3 sentence answer to the sub-question, citing the numbers."},
        "answer_value": {"type": ["number", "null"], "description": "The single headline number if the question asks for one (percentages as 0-100), else null."},
        "answer_label": {"type": ["string", "null"], "description": "The single headline entity (e.g. a region, product or month) if the question asks for one, else null."},
        "key_numbers": KEY_NUMBERS_SCHEMA,
        "evidence_query_ids": {"type": "array", "items": _STR, "description": "IDs (e.g. Q3) of your successful queries whose results support the answer."},
        "chart": {
            "anyOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "description": "Optional chart, rendered from the stored result of one of your queries.",
                    "properties": {
                        "query_id": _STR,
                        "type": {"type": "string", "enum": ["bar", "line"]},
                        "x": {"type": "string", "description": "column name for the x axis"},
                        "y": {"type": "array", "items": _STR, "description": "numeric column name(s) to plot"},
                        "title": _STR,
                    },
                    "required": ["query_id", "type", "x", "y", "title"],
                    "additionalProperties": False,
                },
            ]
        },
        "assumptions": {"type": "array", "items": _STR},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["answer", "answer_value", "answer_label", "key_numbers", "evidence_query_ids", "chart", "assumptions", "confidence"],
    "additionalProperties": False,
}

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "issues": {"type": "array", "items": _STR, "description": "Concrete, actionable problems. Empty if pass."},
        "recomputed_value": {"type": ["number", "null"], "description": "Your independently computed headline value, if applicable."},
        "notes": _STR,
    },
    "required": ["verdict", "issues", "recomputed_value", "notes"],
    "additionalProperties": False,
}


# --- per-subtask outcome (internal, not sent to the model as a schema) --------
class TaskOutcome(BaseModel):
    task: SubTask
    analyst_agent: Optional[str] = None
    finding: Optional[Finding] = None
    verdict: Optional[Verdict] = None
    revisions: int = 0
    error: Optional[str] = None

    @property
    def status(self) -> str:
        if self.finding is None:
            return "failed"
        if self.verdict is None:
            return "unverified"
        return "verified" if self.verdict.verdict == "pass" else "rejected"
