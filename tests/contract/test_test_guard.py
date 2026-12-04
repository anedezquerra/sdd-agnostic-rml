"""The test-weakening guard (tools/validators/test_guard.py) reports each kind of weakening, and nothing else."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("test_guard", ROOT / "tools/validators/test_guard.py")
assert _spec and _spec.loader
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)

BASE = {
    "tests/unit/test_a.py": (
        "import pytest\nfrom hypothesis import settings\n\n"
        "@settings(max_examples=50)\ndef test_one():\n    assert 1\n    assert 2\n\n"
        "def test_two():\n    assert 3\n"
    ),
    "specs/behavior/features/a.feature": (
        "Feature: A\n\n  Scenario: Plain\n    Given x\n\n"
        "  Scenario Outline: Many\n    Given <v>\n\n    Examples:\n      | v |\n      | 1 |\n      | 2 |\n"
    ),
    "pyproject.toml": (
        '[tool.pytest.ini_options]\naddopts = ["--strict-markers"]\n'
        "[tool.coverage.report]\nfail_under = 75\n"
        '[tool.ruff.lint]\nselect = ["E4", "F", "B"]\nignore = ["ISC003"]\n'
        "[tool.mypy]\nstrict = true\n"
        '[[tool.importlinter.contracts]]\nname = "core never imports adapters"\n'
    ),
    "tools/validators/validate_specs.py": (
        'ORACLE_GAPS = {"E-CFG-013"}\nCONFIG_ONLY_CODES = {"E-CFG-001", "E-CFG-002"}\n'
        'CHECKS = {\n    "schemas": check_schemas,\n    "feature-tags": check_feature_tags,\n}\n'
    ),
    ".github/workflows/sdd-ci.yml": "steps:\n  - run: make lint\n  - run: make coverage\n",
}


class FakeTree(guard.Tree):
    def __init__(self, files: dict[str, str]) -> None:
        super().__init__("fake")
        self.data = files

    def files(self, pattern: str) -> list[str]:
        return sorted(p for p in self.data if Path(p).match(pattern))

    def read(self, path: str) -> str | None:
        return self.data.get(path)


def _weakened(path: str, old: str, new: str) -> list[str]:
    head = dict(BASE)
    assert old in head[path], old
    head[path] = head[path].replace(old, new)
    return guard.weakenings(FakeTree(BASE), FakeTree(head))


def test_an_unchanged_tree_has_no_weakening():
    assert guard.weakenings(FakeTree(BASE), FakeTree(dict(BASE))) == []


def test_adding_tests_is_not_a_weakening():
    head = dict(BASE)
    head["tests/unit/test_b.py"] = "def test_three():\n    assert 4\n"
    assert guard.weakenings(FakeTree(BASE), FakeTree(head)) == []


def test_moving_a_ci_step_to_another_workflow_is_not_a_weakening():
    head = dict(BASE)
    head[".github/workflows/sdd-ci.yml"] = "steps:\n  - run: make lint\n"
    head[".github/workflows/nightly.yml"] = "steps:\n  - run: make coverage\n"
    assert guard.weakenings(FakeTree(BASE), FakeTree(head)) == []


@pytest.mark.parametrize(("path", "old", "new", "expected"), [
    ("tests/unit/test_a.py", "def test_two():\n    assert 3\n", "", "test function removed: test_two"),
    ("tests/unit/test_a.py", "    assert 2\n", "", "assert statements under tests/ dropped"),
    ("tests/unit/test_a.py", "def test_two", "@pytest.mark.skip\ndef test_two", "skip/xfail markers"),
    ("tests/unit/test_a.py", "max_examples=50", "max_examples=5", "Hypothesis max_examples dropped"),
    ("specs/behavior/features/a.feature", "  Scenario: Plain\n    Given x\n", "", "scenario removed: Plain"),
    ("specs/behavior/features/a.feature", "      | 2 |\n", "", "scenario 'Many' lost Examples rows"),
    ("specs/behavior/features/a.feature", "  Scenario: Plain", "  @wip\n  Scenario: Plain", "@skip/@wip tags"),
    ("pyproject.toml", "fail_under = 75", "fail_under = 60", "coverage floor lowered from 75 to 60"),
    ("pyproject.toml", '["--strict-markers"]', "[]", "--strict-markers removed"),
    ("pyproject.toml", "strict = true", "strict = false", "mypy strict mode turned off"),
    ("pyproject.toml", '"E4", "F", "B"', '"E4", "F"', "ruff rule family removed: B"),
    ("pyproject.toml", '["ISC003"]', '["ISC003", "B006"]', "ruff ignore added: B006"),
    ("pyproject.toml", "core never imports adapters", "", "import-linter contract removed"),
    ("tools/validators/validate_specs.py", '    "feature-tags": check_feature_tags,\n', "",
     "spec-lint check removed: feature-tags"),
    ("tools/validators/validate_specs.py", '{"E-CFG-013"}', '{"E-CFG-013", "E-CFG-001"}',
     "added to ORACLE_GAPS: E-CFG-001"),
    ("tools/validators/validate_specs.py", '"E-CFG-001", "E-CFG-002"', '"E-CFG-001"',
     "removed from CONFIG_ONLY_CODES: E-CFG-002"),
    (".github/workflows/sdd-ci.yml", "  - run: make coverage\n", "", "CI step removed: make coverage"),
])
def test_each_weakening_is_reported(path, old, new, expected):
    problems = _weakened(path, old, new)
    assert any(expected in p for p in problems), problems
