"""Fail when a change weakens the tests or the quality gates (`make test-guard`, CI workflow test-guard.yml).

Compares the working tree with a base git ref (default origin/main) and reports every change that makes
the verification weaker. A weakening is sometimes right (a test deleted with the feature it tested); the
maintainer then adds the `allow-test-weakening` label to the pull request, and CI reports instead of failing.

Checked:
  * a test function (tests/**/*.py, by name) or a Gherkin scenario (by name) disappears;
  * a scenario outline loses Examples rows;
  * skip/xfail markers or `pytest.skip`/`xfail` calls (in code, not strings) or `@skip`/`@wip` feature tags are added;
  * the number of `assert` statements under tests/ drops;
  * Hypothesis `max_examples` values drop;
  * the coverage floor (`fail_under`) drops, `--strict-markers` or mypy strict mode is removed, ruff rule families are removed
    or ignores added, import-linter contracts are removed;
  * a spec-lint check is removed, a code is added to ORACLE_GAPS or removed from CONFIG_ONLY_CODES;
  * a `make` step disappears from the CI workflows (moving one between workflows is fine).

Usage:
    python tools/validators/test_guard.py [--base origin/main]
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP_MARKERS = {"pytest.mark.skip", "pytest.mark.skipif", "pytest.mark.xfail", "pytest.skip", "pytest.xfail",
                "pytest.importorskip"}
SKIP_TAG_RE = re.compile(r"^\s*@(?:skip|wip)\b", re.M)  # feature-file tags
MAX_EXAMPLES_RE = re.compile(r"max_examples\s*=\s*(\d+)")
SCENARIO_RE = re.compile(r"^\s*Scenario(?: Outline)?:\s*(.+?)\s*$", re.M)
WORKFLOWS = ".github/workflows/*.yml"  # a make step moved between workflows is not a removal
VALIDATOR = "tools/validators/validate_specs.py"


class Tree:
    """Read access to the files of the working tree or of a git ref."""

    def __init__(self, ref: str | None) -> None:
        self.ref = ref

    def files(self, pattern: str) -> list[str]:
        if self.ref is None:
            out = _git("ls-files", "--cached", "--others", "--exclude-standard")
        else:
            out = _git("ls-tree", "-r", "--name-only", self.ref)
        return sorted(p for p in out.splitlines() if Path(p).match(pattern) and self.read(p) is not None)

    def read(self, path: str) -> str | None:
        if self.ref is None:
            f = ROOT / path
            return f.read_text(encoding="utf-8") if f.is_file() else None
        try:
            return _git("show", f"{self.ref}:{path}")
        except subprocess.CalledProcessError:
            return None


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True,
                          encoding="utf-8").stdout


def _python_tests(tree: Tree) -> tuple[set[str], int, int, list[int]]:
    """Test names, assert count, skip markers and Hypothesis max_examples under tests/."""
    names: set[str] = set()
    asserts = skips = 0
    examples: list[int] = []
    for path in tree.files("tests/**/*.py"):
        text = tree.read(path) or ""
        try:
            module = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(module):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith("test_"):
                names.add(node.name)
            elif isinstance(node, ast.Assert):
                asserts += 1
            elif isinstance(node, ast.Attribute) and ast.unparse(node) in SKIP_MARKERS:
                skips += 1  # code, not text: a string that mentions a marker does not count
        examples += [int(n) for n in MAX_EXAMPLES_RE.findall(text)]
    return names, asserts, skips, sorted(examples)


def _scenarios(tree: Tree) -> tuple[Counter[str], dict[str, int], int]:
    """Scenario names, Examples rows per scenario, and skip/wip tags in the feature files."""
    names: Counter[str] = Counter()
    rows: dict[str, int] = {}
    skips = 0
    for path in tree.files("specs/behavior/features/*.feature"):
        text = tree.read(path) or ""
        skips += len(SKIP_TAG_RE.findall(text))
        current = None
        in_examples = header_seen = False
        for line in text.splitlines():
            m = SCENARIO_RE.match(line)
            if m:
                current, in_examples = m.group(1), False
                names[current] += 1
            elif line.strip().startswith("Examples:"):
                in_examples, header_seen = True, False
            elif in_examples and line.strip().startswith("|") and current:
                if header_seen:
                    rows[current] = rows.get(current, 0) + 1
                header_seen = True
            elif line.strip() and not line.strip().startswith("#"):
                in_examples = in_examples and line.strip().startswith("|")
    return names, rows, skips


def _code_set(text: str, name: str) -> set[str]:
    """Error codes inside the `NAME = {...}` set literal of a module's text."""
    m = re.search(rf"{name}\s*=\s*\{{([^}}]*)\}}", text)
    return set(re.findall(r"[EWI]-[A-Z]+-\d{3}", m.group(1))) if m else set()


def _gates(tree: Tree) -> dict[str, object]:
    project = tomllib.loads(tree.read("pyproject.toml") or "")
    tool = project.get("tool", {})
    lint = tool.get("ruff", {}).get("lint", {})
    validator = tree.read(VALIDATOR) or ""
    checks = set(re.findall(r'^\s+"([a-z-]+)":\s*check_\w+,', validator, re.M))
    workflow = "\n".join(tree.read(p) or "" for p in tree.files(WORKFLOWS))
    return {
        "mypy_strict": bool(tool.get("mypy", {}).get("strict")),
        "fail_under": tool.get("coverage", {}).get("report", {}).get("fail_under", 0),
        "strict_markers": "--strict-markers" in tool.get("pytest", {}).get("ini_options", {}).get("addopts", []),
        "ruff_select": set(lint.get("select", [])),
        "ruff_ignore": set(lint.get("ignore", [])),
        "contracts": {c.get("name") for c in tool.get("importlinter", {}).get("contracts", [])},
        "checks": checks,
        "oracle_gaps": _code_set(validator, "ORACLE_GAPS"),
        "config_only": _code_set(validator, "CONFIG_ONLY_CODES"),
        "make_steps": Counter(re.findall(r"run:\s*make ([a-z-]+)", workflow)),
    }


def weakenings(base: Tree, head: Tree) -> list[str]:
    problems: list[str] = []
    b_tests, b_asserts, b_skips, b_examples = _python_tests(base)
    h_tests, h_asserts, h_skips, h_examples = _python_tests(head)
    problems += [f"test function removed: {n}" for n in sorted(b_tests - h_tests)]
    if h_asserts < b_asserts:
        problems.append(f"assert statements under tests/ dropped from {b_asserts} to {h_asserts}")
    if h_skips > b_skips:
        problems.append(f"skip/xfail markers under tests/ rose from {b_skips} to {h_skips}")
    if sum(h_examples) < sum(b_examples):
        problems.append(f"Hypothesis max_examples dropped from {b_examples} to {h_examples}")

    b_names, b_rows, b_tags = _scenarios(base)
    h_names, h_rows, h_tags = _scenarios(head)
    problems += [f"scenario removed: {n}" for n in sorted(set(b_names) - set(h_names))]
    problems += [f"scenario '{n}' lost Examples rows ({b_rows[n]} -> {h_rows.get(n, 0)})"
                 for n in sorted(b_rows) if n in h_names and h_rows.get(n, 0) < b_rows[n]]
    if h_tags > b_tags:
        problems.append(f"@skip/@wip tags in feature files rose from {b_tags} to {h_tags}")

    b, h = _gates(base), _gates(head)
    if h["fail_under"] < b["fail_under"]:  # type: ignore[operator]
        problems.append(f"coverage floor lowered from {b['fail_under']} to {h['fail_under']}")
    if b["strict_markers"] and not h["strict_markers"]:
        problems.append("pytest --strict-markers removed")
    if b["mypy_strict"] and not h["mypy_strict"]:
        problems.append("mypy strict mode turned off")
    for key, label in (("ruff_select", "ruff rule family removed"), ("contracts", "import-linter contract removed"),
                       ("checks", "spec-lint check removed"), ("config_only", "removed from CONFIG_ONLY_CODES")):
        problems += [f"{label}: {x}" for x in sorted(b[key] - h[key])]  # type: ignore[operator]
    problems += [f"ruff ignore added: {x}" for x in sorted(h["ruff_ignore"] - b["ruff_ignore"])]  # type: ignore[operator]
    problems += [f"added to ORACLE_GAPS: {x}" for x in sorted(h["oracle_gaps"] - b["oracle_gaps"])]  # type: ignore[operator]
    problems += [f"CI step removed: make {x}" for x in sorted(b["make_steps"] - h["make_steps"])]  # type: ignore[operator]
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="origin/main", help="git ref to compare with (default origin/main)")
    parser.add_argument("--report-only", action="store_true", help="print weakenings but exit 0 (approved)")
    args = parser.parse_args(argv)
    try:
        _git("rev-parse", "--verify", f"{args.base}^{{commit}}")
    except subprocess.CalledProcessError:
        print(f"[test-guard] base ref {args.base} not found; nothing to compare")
        return 0
    problems = weakenings(Tree(args.base), Tree(None))
    if not problems:
        print(f"[test-guard] OK: no weakening of tests or gates against {args.base}")
        return 0
    print(f"[test-guard] {len(problems)} weakening(s) against {args.base}:")
    for p in problems:
        print(f"  - {p}")
    if args.report_only:
        print("[test-guard] approved by the maintainer (allow-test-weakening); not failing")
        return 0
    print("[test-guard] restore the tests or gates, or ask the maintainer to add the allow-test-weakening label")
    return 1


if __name__ == "__main__":
    sys.exit(main())
