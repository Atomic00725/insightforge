"""Numeric grounding check: are the numbers in the report backed by query results?

Every number in the final report text is extracted and matched, allowing for
rounding, against the numeric cells of executed queries and the analysts' key
numbers. Unmatched numbers are flagged as possibly hallucinated. This is a
heuristic (it skips years, small integers and dates), but it catches the
common failure: a writer model inventing or mis-copying a figure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_NUM = re.compile(
    r"(?<![\w.\-])[£$€]?(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)\s?(%|k|K|m|M|bn|B)?(?![\w])"
)
_SCALE = {"k": 1e3, "K": 1e3, "m": 1e6, "M": 1e6, "bn": 1e9, "B": 1e9}


@dataclass
class GroundingReport:
    checked: int = 0
    grounded: int = 0
    ungrounded: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        return self.grounded / self.checked if self.checked else 1.0


def extract_numbers(text: str) -> list[tuple[str, float, float, bool]]:
    """Return (raw text, value, rounding tolerance, is_percent) for each number worth checking."""
    found = []
    for m in _NUM.finditer(text):
        raw, suffix = m.group(1), m.group(2) or ""
        digits = raw.replace(",", "")
        value = float(digits)
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        is_int = decimals == 0
        if not suffix and is_int and (abs(value) <= 31 or 1900 <= value <= 2100):
            continue  # days, months, counts of things, years
        scale = _SCALE.get(suffix, 1.0)
        tol = 0.5 * (10 ** -decimals) * scale
        found.append((m.group(0).strip(), value * scale, tol, suffix == "%"))
    return found


def check_grounding(text: str, candidates: list[float]) -> GroundingReport:
    rep = GroundingReport()
    cands = [c for c in candidates if c is not None]
    for raw, value, tol, is_pct in extract_numbers(text):
        rep.checked += 1
        tol = max(tol, abs(value) * 0.005)
        ok = any(abs(c - value) <= tol or abs(abs(c) - abs(value)) <= tol for c in cands)
        if not ok and is_pct:  # 23.4% may come from a 0.234 fraction
            ok = any(abs(c * 100 - value) <= tol for c in cands)
        if ok:
            rep.grounded += 1
        else:
            rep.ungrounded.append(raw)
    return rep
