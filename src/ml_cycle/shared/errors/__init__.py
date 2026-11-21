"""Error and notice types carrying the stable codes of specs/behavior/matrices/error-policy.csv."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130


def severity(code: str) -> str:
    """Severity implied by a code prefix: E- error, W- warning, I- info."""
    return {"E": "error", "W": "warning", "I": "info"}[code[0]]


def exit_code_for(code: str) -> int:
    """Process exit code for an error code (FR-CLI-03)."""
    if code == "E-CLI-001":
        return EXIT_USAGE
    if code == "E-RUN-005":
        return EXIT_INTERRUPTED
    return EXIT_ERROR


@dataclass(frozen=True)
class Finding:
    """One coded error, warning or info notice."""

    code: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)

    @property
    def severity(self) -> str:
        return severity(self.code)


class PipelineError(Exception):
    """A hard failure carrying one or more E- findings (all are reported together)."""

    def __init__(self, findings: list[Finding] | Finding) -> None:
        self.findings = [findings] if isinstance(findings, Finding) else list(findings)
        assert self.findings and all(f.code.startswith("E-") for f in self.findings)
        super().__init__("; ".join(f"{f.code}: {f.message}" for f in self.findings))

    @property
    def code(self) -> str:
        return self.findings[0].code

    @classmethod
    def of(cls, code: str, message: str, **context: Any) -> PipelineError:
        return cls(Finding(code, message, context))


class Notices:
    """Collects W- and I- findings raised while a stage runs."""

    def __init__(self) -> None:
        self.items: list[Finding] = []

    def add(self, code: str, message: str, **context: Any) -> None:
        assert not code.startswith("E-"), "errors are raised, not collected"
        self.items.append(Finding(code, message, context))

    def codes(self) -> list[str]:
        return list(dict.fromkeys(f.code for f in self.items))
