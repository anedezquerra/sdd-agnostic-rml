"""Paths the Claude Code hooks protect; shared by guard_files.py (file tools) and guard_commands.py (shell).

GENERATED: written by a generator; a hand edit is lost or causes drift, so it is refused.
RULE_FILES: the files that define the guardrails themselves (checks, CI, gates, hooks, instructions); a
change is allowed but always needs the user's approval first.
Prefixes are repository-relative, '/'-separated; a prefix ending in '/' covers a folder.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()

# prefix -> the command that regenerates it
GENERATED = {
    "src/ml_cycle/generated/": "python tools/generators/codegen.py (make codegen) after changing specs/",
    "tests/fixtures/invalid/config/": "python tools/generators/make_invalid_fixtures.py (make fixtures)",
    "assets/pipeline_config_intake_template.xlsx": "python tools/generators/make_intake_template.py (make intake-template)",
}

# prefix -> what it guards
RULE_FILES = {
    "tools/validators/": "spec-lint, spec-diff, the test guard and the rule oracle",
    "tests/contract/": "the contract tests that keep specs, schemas and fixtures in agreement",
    ".github/": "CI workflows, CODEOWNERS and the pull-request template",
    ".claude/": "Claude Code settings, permissions, hooks and skills",
    "CLAUDE.md": "the instructions Claude Code follows here",
    "pyproject.toml": "tool configuration: ruff rules, coverage floor, pytest options, import-linter contracts",
    "Makefile": "the commands behind every gate",
    ".pre-commit-config.yaml": "the pre-commit gates",
}


def relative(path: str, cwd: str | None = None) -> str | None:
    """Repository-relative '/' path, or None when the path is outside the repository."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(cwd or ROOT) / p
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return None


def match(rel: str, table: dict[str, str]) -> tuple[str, str] | None:
    """The (prefix, description) of the table entry covering rel, if any."""
    for prefix, what in table.items():
        if rel == prefix.rstrip("/") or rel.startswith(prefix if prefix.endswith("/") else prefix + "/"):
            return prefix, what
    return None
