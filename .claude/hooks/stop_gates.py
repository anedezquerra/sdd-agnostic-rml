"""Stop hook: before Claude Code ends a turn, the fast gates must pass on what it changed.

Runs only when files that the gates cover changed against origin/main (committed or not), and only
once per state of those changes (a passing fingerprint is remembered in .claude/.stop-gates-pass):
  ruff, spec-lint, import-linter (ADR-004) and the test guard (no weakened tests or gates).
On a failure the hook blocks the stop and hands Claude the output, so it fixes the problem or explains
it before handing back. It never blocks twice in a row (stop_hook_active), so it cannot loop.
mypy and the test suites are slower; they stay in `make typecheck` / `make coverage` and CI.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

from guard_paths import ROOT

STATE = ROOT / ".claude/.stop-gates-pass"
WATCHED = (".py", ".feature", ".csv", ".json", ".toml", ".yml", ".yaml", ".md")
BASE = "origin/main"
GATES = [
    ("ruff", [sys.executable, "-m", "ruff", "check", "."]),
    ("spec-lint", [sys.executable, "tools/validators/validate_specs.py"]),
    ("architecture (import-linter)", [sys.executable, "-c",
                                      "from importlinter.cli import lint_imports_command; lint_imports_command()"]),
    ("test guard", [sys.executable, "tools/validators/test_guard.py", "--base", BASE]),
]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, encoding="utf-8").stdout


def fingerprint() -> str | None:
    """Hash of the watched changes against the base, or None when nothing watched changed."""
    changed = set(_git("diff", "--name-only", BASE).split()) | set(
        _git("ls-files", "--others", "--exclude-standard").split())
    watched = sorted(p for p in changed if p.endswith(WATCHED) and not p.startswith(".claude/"))
    if not watched:
        return None
    digest = hashlib.sha256(_git("diff", BASE, "--", *watched).encode("utf-8"))
    for path in watched:
        f = ROOT / path
        if f.is_file() and path not in _git("ls-files", "--", path):
            digest.update(f.read_bytes())  # untracked files are not in git diff
    return digest.hexdigest()


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        payload = {}
    if payload.get("stop_hook_active"):
        return 0  # already blocked once this turn: let Claude hand back
    state = fingerprint()
    if state is None or (STATE.is_file() and STATE.read_text(encoding="utf-8").strip() == state):
        return 0
    failures = []
    for name, command in GATES:
        try:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
                                    timeout=240)
        except subprocess.TimeoutExpired:
            failures.append(f"## {name}: timed out")
            continue
        if result.returncode != 0:
            output = (result.stdout + result.stderr).strip().splitlines()
            failures.append(f"## {name} failed\n" + "\n".join(output[-30:]))
    if failures:
        print(json.dumps({"decision": "block", "reason": "The fast gates fail on your changes. Fix them (or tell "
                          "the user why they cannot pass) before handing back:\n\n" + "\n\n".join(failures)}))
        return 0
    STATE.write_text(state + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
