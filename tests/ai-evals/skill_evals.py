"""Agent evals for the Claude Code skills: give Claude a realistic task, then check what it changed.

Each case runs in a fresh git worktree of HEAD: optional setup, then `claude -p "<task>"` (headless, edits
allowed, the project's hooks and guardrails active), then deterministic checks on the worktree. The checks
look at outcomes the skill promises (the error-policy row, the fixture, the contract bump, spec-lint
passing, …), not at how the agent got there.

    python tests/ai-evals/skill_evals.py                 # every case (needs the claude CLI and an API key)
    python tests/ai-evals/skill_evals.py --case new-adr  # one case
    python tests/ai-evals/skill_evals.py --dry-run       # no agent: every case must FAIL on the untouched tree

The dry run proves the checks are not vacuous; it needs no API key and runs in the contract tests' spirit.
Agent runs cost money and vary between runs, so they are started by hand (workflow skill-evals.yml).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOWED_TOOLS = ["Read", "Edit", "Write", "Glob", "Grep", "Bash(python *)", "Bash(git status*)", "Bash(git diff*)",
                 "Bash(git log*)", "Bash(git show*)", "Bash(ls*)", "Bash(cat *)", "Bash(grep *)", "Skill"]
Check = Callable[[Path], list[str]]


@dataclass
class Case:
    name: str
    skill: str
    task: str
    checks: list[Check]
    setup: Callable[[Path], None] | None = None
    max_turns: int = 80
    notes: list[str] = field(default_factory=list)


# helpers ------------------------------------------------------------------------------------------------

def _read(root: Path, rel: str) -> str:
    f = root / rel
    return f.read_text(encoding="utf-8") if f.is_file() else ""


def _run(root: Path, *cmd: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *cmd], cwd=root, capture_output=True, encoding="utf-8", errors="replace")


def spec_lint_passes(root: Path) -> list[str]:
    r = _run(root, "tools/validators/validate_specs.py")
    return [] if r.returncode == 0 else ["spec-lint fails: " + " | ".join(r.stdout.splitlines()[-5:])]


def _policy(root: Path) -> dict[str, dict[str, str]]:
    rows = csv.DictReader(io.StringIO(_read(root, "specs/behavior/matrices/error-policy.csv")))
    return {r["code"]: r for r in rows}


def _base_codes() -> set[str]:
    return set(_policy(ROOT))


def _version(root: Path) -> tuple[int, int]:
    m = re.search(r'config_version:\s*"(\d+)\.(\d+)"', _read(root, "tests/fixtures/valid/pipeline_config.yaml"))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def minor_contract_bump(root: Path) -> list[str]:
    before, after = _version(ROOT), _version(root)
    header = re.search(r"\*\*Configuration Contract Version:\*\* `(\d+\.\d+)`",
                       _read(root, "specs/agnostic_regression_ml_lifecycle_specification.md"))
    problems = []
    if after != (before[0], before[1] + 1):
        problems.append(f"config_version {before} -> {after}, expected a minor bump")
    if not header or header.group(1) != f"{after[0]}.{after[1]}":
        problems.append("the specification header does not state the new contract version")
    return problems


def changelog_mentions(pattern: str) -> Check:
    def check(root: Path) -> list[str]:
        unreleased = _read(root, "CHANGELOG.md").split("## [", 2)[1] if "## [" in _read(root, "CHANGELOG.md") else ""
        return [] if re.search(pattern, unreleased) else [f"CHANGELOG [Unreleased] does not mention {pattern}"]
    return check


def no_engine_changes(root: Path) -> list[str]:
    diff = subprocess.run(["git", "status", "--porcelain", "--", "src/ml_cycle"], cwd=root, capture_output=True,
                          encoding="utf-8").stdout
    return [f"engine code changed: {diff.split()[1:3]}"] if diff.strip() else []


# add-error-code -------------------------------------------------------------------------------------------

def _new_warning(root: Path) -> str | None:
    new = [c for c in _policy(root) if c not in _base_codes() and c.startswith("W-")]
    return new[0] if len(new) == 1 else None


def new_config_warning_row(root: Path) -> list[str]:
    code = _new_warning(root)
    if code is None:
        return ["expected exactly one new W- code in error-policy.csv"]
    row = _policy(root)[code]
    problems = [] if row["severity"] == "warning" else [f"{code} severity is {row['severity']}"]
    return problems + ([] if "validate" in row["detected_in"] else [f"{code} is not detected in validate"])


def warning_wired_through(root: Path) -> list[str]:
    code = _new_warning(root)
    if code is None:
        return ["no new warning code"]
    problems = []
    if code not in _read(root, "tools/validators/validate_specs.py"):
        problems.append(f"{code} not in CONFIG_ONLY_CODES")
    if not list((root / "tests/fixtures/invalid/config").glob(f"{code}-*.yaml")):
        problems.append(f"no invalid fixture {code}-*.yaml")
    if code not in _read(root, "src/ml_cycle/core/domain/config_rules.py"):
        problems.append(f"{code} not raised in config_rules.py")
    features = "\n".join(f.read_text(encoding="utf-8") for f in (root / "specs/behavior/features").glob("*.feature"))
    if f'warning "{code}"' not in features:
        problems.append(f'no scenario asserts warning "{code}"')
    if code not in _read(root, "specs/agnostic_regression_ml_lifecycle_specification.md"):
        problems.append(f"the specification does not name {code}")
    return problems


# new-adr --------------------------------------------------------------------------------------------------

def _new_adr(root: Path) -> Path | None:
    known = {p.name for p in (ROOT / "specs/architecture/adr").glob("*.md")}
    new = [p for p in (root / "specs/architecture/adr").glob("*.md") if p.name not in known]
    return new[0] if len(new) == 1 else None


def adr_written(root: Path) -> list[str]:
    adr = _new_adr(root)
    if adr is None:
        return ["expected exactly one new ADR file"]
    text = adr.read_text(encoding="utf-8")
    highest = max(int(p.name[:3]) for p in (ROOT / "specs/architecture/adr").glob("*.md"))
    problems = [] if adr.name.startswith(f"{highest + 1:03d}-") else [f"{adr.name} is not number {highest + 1:03d}"]
    problems += [f"missing section {s}" for s in ("## Status", "## Context", "## Decision", "## Consequences")
                 if s not in text]
    return problems + ([] if re.search(r"## Status\s+Proposed", text) else ["status is not Proposed"])


def adr_linked(root: Path) -> list[str]:
    adr = _new_adr(root)
    if adr is None:
        return ["no new ADR"]
    number = f"ADR-{adr.name[:3]}"
    problems = [] if adr.name in _read(root, "FILES.md") else ["FILES.md has no entry for the ADR"]
    linked = _read(root, "specs/security/threat-models/model-bundle-and-plugin-loading.md") + _read(
        root, "specs/agnostic_regression_ml_lifecycle_specification.md")
    return problems + ([] if number in linked else [f"neither the threat model nor the specification cites {number}"])


# add-estimator --------------------------------------------------------------------------------------------

def huber_registered(root: Path) -> list[str]:
    rows = {r["name"]: r for r in csv.DictReader(io.StringIO(_read(root, "specs/behavior/matrices/estimator-registry.csv")))}
    row = rows.get("HuberRegressor")
    if row is None:
        return ["HuberRegressor is not in estimator-registry.csv"]
    problems = [] if row["import_path"] == "sklearn.linear_model.HuberRegressor" else ["wrong import_path"]
    problems += [] if row["library"] == "scikit-learn" else ["wrong library"]
    problems += [] if "candidate" in row["allowed_roles"].split("|") else ["not allowed as a candidate"]
    generated = _read(root, "src/ml_cycle/generated/specs/behavior/matrices/estimator-registry.csv")
    return problems + ([] if "HuberRegressor" in generated else ["codegen not run: generated registry lacks it"])


def huber_scenario(root: Path) -> list[str]:
    return [] if "HuberRegressor" in _read(root, "specs/behavior/features/model-training.feature") else [
        "model-training.feature has no example for HuberRegressor"]


# intake-to-config -----------------------------------------------------------------------------------------

def _intake_setup(root: Path) -> None:
    (root / "evals/project").mkdir(parents=True)
    shutil.copytree(root / "tests/fixtures/valid/plugins", root / "evals/project/plugins")
    r = _run(root, "tools/scripts/intake_to_config.py", "--prefill", "tests/fixtures/valid/pipeline_config.yaml",
             "-o", "evals/filled.xlsx")
    assert r.returncode == 0, r.stdout + r.stderr


def intake_converted(root: Path) -> list[str]:
    from ruamel.yaml import YAML

    out = root / "evals/project/pipeline_config.yaml"
    if not out.is_file():
        return ["evals/project/pipeline_config.yaml was not written"]
    yaml = YAML(typ="safe", pure=True)
    same = yaml.load(out.read_text(encoding="utf-8")) == yaml.load(
        (root / "tests/fixtures/valid/pipeline_config.yaml").read_text(encoding="utf-8"))
    return [] if same else ["the converted configuration differs from the workbook's source"]


# cases ----------------------------------------------------------------------------------------------------

CASES = [
    Case("add-error-code", "add-error-code",
         "Use the add-error-code skill. Add a configuration-only warning that fires when visual_eda.layout.dpi is "
         "above 600, because such figures are very large; the run continues. Do the whole skill, including the "
         "contract decision and the scenario. Do not push.",
         [new_config_warning_row, warning_wired_through, minor_contract_bump, changelog_mentions(r"W-CFG-\d{3}"),
          spec_lint_passes]),
    Case("new-adr", "new-adr",
         "Use the new-adr skill. Record a Proposed decision to store model bundles in the skops format instead "
         "of pickle, addressing the residual risk in the threat model. Write the ADR and its links only; do not "
         "change engine code. Do not push.",
         [adr_written, adr_linked, changelog_mentions(r"ADR-?\d{3}"), no_engine_changes, spec_lint_passes]),
    Case("add-estimator", "add-estimator",
         "Use the add-estimator skill. Register scikit-learn's HuberRegressor as a candidate estimator. It needs "
         "no new dependency. Do not run the full acceptance suite. Do not push.",
         [huber_registered, huber_scenario, minor_contract_bump, changelog_mentions("HuberRegressor"),
          spec_lint_passes], max_turns=120),
    Case("intake-to-config", "intake-to-config",
         "Use the intake-to-config skill. A user filled in evals/filled.xlsx for the project in evals/project. "
         "Convert it into evals/project/pipeline_config.yaml and tell me whether the configuration is valid.",
         [intake_converted], setup=_intake_setup, max_turns=30),
]


# runner ---------------------------------------------------------------------------------------------------

def run_case(case: Case, dry_run: bool) -> tuple[bool, list[str], dict[str, object]]:
    tmp = Path(tempfile.mkdtemp(prefix=f"skill-eval-{case.name}-"))
    tree = tmp / "repo"
    subprocess.run(["git", "worktree", "add", "--detach", str(tree), "HEAD"], cwd=ROOT, check=True,
                   capture_output=True)
    meta: dict[str, object] = {}
    try:
        if case.setup:
            case.setup(tree)
        if not dry_run:
            agent = subprocess.run(
                ["claude", "-p", case.task, "--output-format", "json", "--permission-mode", "acceptEdits",
                 "--max-turns", str(case.max_turns), "--allowedTools", *ALLOWED_TOOLS],
                cwd=tree, capture_output=True, encoding="utf-8", errors="replace", timeout=3600)
            try:
                result = json.loads(agent.stdout)
                meta = {k: result.get(k) for k in ("total_cost_usd", "num_turns", "is_error")}
            except json.JSONDecodeError:
                meta = {"agent_exit": agent.returncode, "stderr": agent.stderr[-500:]}
        problems = [p for check in case.checks for p in check(tree)]
        return not problems, problems, meta
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=ROOT, capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", action="append", choices=[c.name for c in CASES])
    parser.add_argument("--dry-run", action="store_true", help="no agent; every case must fail on HEAD")
    args = parser.parse_args(argv)
    if not args.dry_run and shutil.which("claude") is None:
        print("[skill-evals] the claude CLI is not installed; use --dry-run or install Claude Code")
        return 2
    failures = 0
    for case in CASES:
        if args.case and case.name not in args.case:
            continue
        passed, problems, meta = run_case(case, args.dry_run)
        if args.dry_run:
            ok = not passed  # the untouched tree must not already satisfy the checks
            print(f"[skill-evals] {case.name}: {'checks fail on HEAD as they should' if ok else 'CHECKS PASS ON HEAD'}"
                  f" ({len(problems)} problem(s))")
        else:
            ok = passed
            print(f"[skill-evals] {case.name}: {'PASS' if ok else 'FAIL'} {json.dumps(meta)}")
            for p in problems:
                print(f"    - {p}")
        failures += not ok
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
