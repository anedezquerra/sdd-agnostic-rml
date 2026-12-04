"""The Claude Code skills (.claude/skills/*/SKILL.md) stay accurate as the repository changes.

A skill that names a file, a make target, an error code, a CLI flag, a function or a scenario that no
longer exists sends the agent down a wrong path, so every such reference is checked here.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKILLS = sorted((ROOT / ".claude/skills").glob("*/SKILL.md"))
FRONTMATTER = re.compile(r"\A---\nname: ([a-z0-9-]+)\ndescription: (.+?)\n---\n", re.S)
TOP_LEVEL = ("specs/", "src/", "tests/", "tools/", ".github/", ".claude/", "assets/")
ROOT_FILES = {"pyproject.toml", "Makefile", "constraints.txt", "CHANGELOG.md", "FILES.md", "CLAUDE.md", "README.md",
              "CONTRIBUTING.md", ".pre-commit-config.yaml"}
PLACEHOLDER = re.compile(r"[<>*…]|NNN|\{|\}")
CODE_RE = re.compile(r"\b[EWI]-[A-Z]+-\d{3}\b")
IDENT_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)(?:\(\))?`")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _corpus() -> str:
    """Every source, test, tool and specification text an identifier could be defined or used in."""
    parts = []
    for top in ("src", "tools", "tests", "specs"):
        for f in (ROOT / top).rglob("*"):
            if f.is_file() and f.suffix in {".py", ".json", ".csv", ".md", ".feature", ".yaml"}:
                parts.append(f.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


CORPUS = _corpus()
MAKE_TARGETS = set(re.findall(r"^([a-z][a-z-]*):", _text(ROOT / "Makefile"), re.M))
ERROR_CODES = {r["code"] for r in csv.DictReader(io.StringIO(_text(ROOT / "specs/behavior/matrices/error-policy.csv")))}
SCENARIOS = set(re.findall(r"^\s*Scenario(?: Outline)?:\s*(.+?)\s*$",
                           "\n".join(_text(f) for f in (ROOT / "specs/behavior/features").glob("*.feature")), re.M))
ARGPARSE_FLAGS = {
    "ml_cycle.cli": set(re.findall(r'add_argument\("(--[a-z-]+)"', _text(ROOT / "src/ml_cycle/adapters/inbound/cli.py"))),
    "intake_to_config.py": set(re.findall(r'"(--[a-z-]+)"', _text(ROOT / "tools/scripts/intake_to_config.py"))),
}


def _paths(text: str) -> set[str]:
    found = set()
    tokens = (re.findall(r"`([^`\n]+)`", text) + re.findall(r"(?:python|cat|cp)\s+([\w./-]+\.\w+)", text)
              + re.findall(r"[\"']((?:specs|src|tests|tools|assets)/[^\"'\n]+)[\"']", text))  # paths in code blocks
    for token in tokens:
        for word in token.split():
            word = word.strip("\"'(),;:").removeprefix("./")
            if PLACEHOLDER.search(word) or "=" in word or "://" in word:
                continue
            if word.startswith(TOP_LEVEL) and "/" in word or word in ROOT_FILES:
                found.add(word.split("::")[0].split("#")[0])
    return found


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_skill_frontmatter_names_the_skill_and_says_when_to_use_it(skill: Path) -> None:
    m = FRONTMATTER.match(_text(skill))
    assert m, "SKILL.md must start with name and description frontmatter"
    assert m.group(1) == skill.parent.name
    assert 40 <= len(m.group(2)) <= 1024 and "Use " in m.group(2), "the description must say when to use the skill"


def test_claude_md_lists_exactly_the_skills_that_exist() -> None:
    line = next(line for line in _text(ROOT / "CLAUDE.md").splitlines() if line.startswith("Project skills in"))
    assert set(re.findall(r"`([a-z0-9-]+)`", line)) == {s.parent.name for s in SKILLS}


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_every_file_a_skill_names_exists(skill: Path) -> None:
    missing = sorted(p for p in _paths(_text(skill)) if not (ROOT / p.rstrip("/")).exists())
    assert not missing, f"{skill.parent.name} names missing paths: {missing}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_every_make_target_a_skill_names_exists(skill: Path) -> None:
    named = set(re.findall(r"`make ([a-z][a-z-]*)`", _text(skill)))
    assert named <= MAKE_TARGETS, f"unknown make targets: {sorted(named - MAKE_TARGETS)}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_every_error_code_a_skill_names_is_defined(skill: Path) -> None:
    named = set(CODE_RE.findall(_text(skill)))
    assert named <= ERROR_CODES, f"undefined codes: {sorted(named - ERROR_CODES)}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_every_cli_flag_a_skill_uses_is_accepted(skill: Path) -> None:
    problems = []
    for line in _text(skill).splitlines():
        for program, flags in ARGPARSE_FLAGS.items():
            if program in line:
                problems += [f for f in re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", line) if f not in flags]
    assert not problems, f"flags the program does not accept: {sorted(set(problems))}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_every_identifier_a_skill_names_exists(skill: Path) -> None:
    missing = []
    for ident in IDENT_RE.findall(_text(skill)):
        last = ident.split(".")[-1]
        if "_" not in last and not re.search(r"[a-z][A-Z]", last) and not last.isupper():
            continue  # plain words (fit, predict, name) are not identifiers worth checking
        if not re.search(rf"\b{re.escape(last)}\b", CORPUS):
            missing.append(ident)
    assert not missing, f"{skill.parent.name} names identifiers found nowhere: {sorted(set(missing))}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_every_scenario_a_skill_quotes_exists(skill: Path) -> None:
    quoted = re.findall(r'(?:outline|scenario) "([^"]+)"', _text(skill), re.I)
    assert set(quoted) <= SCENARIOS, f"unknown scenarios: {sorted(set(quoted) - SCENARIOS)}"


def test_every_agent_eval_case_uses_an_existing_skill() -> None:
    spec = importlib.util.spec_from_file_location("skill_evals", ROOT / "tests/ai-evals/skill_evals.py")
    assert spec and spec.loader
    evals = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = evals  # dataclasses look their module up while the class is created
    spec.loader.exec_module(evals)
    names = {s.parent.name for s in SKILLS}
    assert evals.CASES and all(case.skill in names and case.checks for case in evals.CASES)
    assert all(case.skill in case.task for case in evals.CASES), "each task must name the skill it evaluates"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_every_commit_a_skill_cites_exists(skill: Path) -> None:
    for sha in re.findall(r"git show ([0-9a-f]{7,40})", _text(skill)):
        result = subprocess.run(["git", "cat-file", "-t", sha], cwd=ROOT, capture_output=True, encoding="utf-8")
        assert result.stdout.strip() == "commit", f"{skill.parent.name} cites missing commit {sha}"
