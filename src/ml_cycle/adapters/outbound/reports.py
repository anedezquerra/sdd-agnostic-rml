"""Markdown report helpers shared by the three reports (FR-RPT-01, report-structure.md, SEC-08)."""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterable
from typing import Any

from ml_cycle.shared.config.loader import GENERATED
from ml_cycle.shared.errors import Finding

_CONTROL = re.compile(r"([\\`*_\[\]()#|<>!])")
ERROR_POLICY = GENERATED / "specs/behavior/matrices/error-policy.csv"
# Codes listed in the Leakage Audit Warning block: every I-LEAK-* and W-LEAK-* code of the error policy.
LEAKAGE_CODES = tuple(r["code"] for r in csv.DictReader(io.StringIO(ERROR_POLICY.read_text(encoding="utf-8")))
                      if re.fullmatch(r"[IW]-LEAK-\d{3}", r["code"]))
SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}


def escape(value: Any) -> str:
    """Escape data-derived text: Markdown control characters backslash-escaped, newlines become spaces."""
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return _CONTROL.sub(r"\\\1", text)


def metric(value: float | None) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.4f}"


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}%"


def count(value: int) -> str:
    return f"{value:,}"


def table(headers: list[str], rows: Iterable[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(" --- " for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def header(title: str, project: str, fields: list[tuple[str, str]]) -> str:
    return f"# {title} — {escape(project)}\n\n" + table(["Field", "Value"], [[k, v] for k, v in fields])


def leakage_section(findings: list[Finding]) -> str:
    rows = []
    for f in findings:
        if f.code not in LEAKAGE_CODES:
            continue
        variable = f.context.get("variable") or _variable_from(f.message)
        effect = {"W-LEAK-001": "included in X by explicit opt-in", "I-LEAK-001": "stripped from X",
                  "W-LEAK-002": "Test rows analysed"}[f.code]
        rows.append([f.code, escape(variable), escape(f.context.get("acquisition_time", _acquisition(f.code))), effect])
    body = table(["Code", "Variable", "Acquisition time", "Effect"], rows) if rows else "No leakage notices."
    return "## Leakage Audit Warning\n\n" + body


def _variable_from(message: str) -> str:
    return message.removeprefix("derived feature ").split(" ", 1)[0] if message else ""


def _acquisition(code: str) -> str:
    return {"W-LEAK-001": "near_target", "I-LEAK-001": "after_target", "W-LEAK-002": "n/a"}[code]


def notices_section(findings: list[Finding]) -> str:
    grouped: dict[str, list[Finding]] = {}
    for f in findings:
        grouped.setdefault(f.code, []).append(f)
    ordered = sorted(grouped.items(), key=lambda kv: (SEVERITY_ORDER[kv[1][0].severity], kv[0]))
    rows = [[code, items[0].severity, count(len(items)), escape(items[0].message)] for code, items in ordered]
    body = table(["Code", "Severity", "Count", "Message"], rows) if rows else "No notices."
    return "## Run Notices\n\n" + body
