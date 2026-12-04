"""Select the acceptance scenarios a change can affect (pull requests); the nightly workflow runs them all.

Each bound scenario (tests/acceptance/test_<stage>_scenarios.py) runs some pipeline stages, read from its
steps and its feature's Background (`runs with stage "train"`, `stage "all"`, a predict step needs a trained
run first). A change affects:

* a scenario whose feature file or binding module changed;
* every scenario running a stage whose import closure contains a changed engine module (the same import
  graph import-linter checks), the CLI and configuration loader counting for every stage;
* every scenario, when shared ground changed: the harness, step definitions, fixtures, dependencies,
  schemas, decision tables, generated files, the step catalogue, the CI workflow or this selector.
Anything else (documentation, specification prose, tools that do not run the engine) selects nothing.

Usage:
    python tools/ci/affected_acceptance.py --base origin/main --args-file selection.txt
Writes pytest arguments, one per line (node ids, or tests/acceptance for everything), to the args file,
and prints a summary. An empty file means no scenario is affected.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

from gherkin.parser import Parser
from gherkin.token_scanner import TokenScanner

ROOT = Path(__file__).resolve().parents[2]
FEATURES = "specs/behavior/features"
ACCEPTANCE = "tests/acceptance"
TRAINING = ("validate", "eda", "train", "evaluate")
STAGE_ENTRY = {
    "validate": "ml_cycle.core.use_cases.validate",
    "eda": "ml_cycle.adapters.inbound.eda_stage",
    "train": "ml_cycle.adapters.inbound.train_stage",
    "evaluate": "ml_cycle.adapters.inbound.evaluate_stage",
    "predict": "ml_cycle.adapters.inbound.predict_stage",
}
CLI = "ml_cycle.adapters.inbound.cli"
EVERYTHING = (
    "tests/acceptance/conftest.py", "tests/acceptance/harness.py", "tests/acceptance/steps_", "tests/conftest.py",
    "tests/fixtures/", "pyproject.toml", "constraints.txt", "specs/data/", "specs/behavior/matrices/",
    "specs/behavior/features/steps.md", "src/ml_cycle/generated/", ".github/workflows/sdd-ci.yml", "tools/ci/",
)
STAGE_RE = re.compile(r'stage "(\w+)"|--stage (\w+)')


def slug(feature: str, name: str) -> str:
    """The test function name tests/acceptance/test_*_scenarios.py gives a bound scenario."""
    return "test_" + re.sub(r"\W+", "_", f"{feature.removesuffix('.feature')}__{name}").strip("_").lower()


def bindings(root: Path) -> list[tuple[str, str, str]]:
    """(binding module path, feature file, scenario name) for every bound scenario."""
    out = []
    for module in sorted((root / ACCEPTANCE).glob("test_*_scenarios.py")):
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if isinstance(node, ast.AnnAssign | ast.Assign) and isinstance(node.value, ast.Dict):
                target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
                if isinstance(target, ast.Name) and target.id.endswith("_SCENARIOS"):
                    mapping = ast.literal_eval(node.value)
                    rel = module.relative_to(root).as_posix()
                    out += [(rel, feature, name) for feature, names in mapping.items() for name in names]
    return out


def scenario_stages(root: Path) -> dict[tuple[str, str], set[str]]:
    """Stages each scenario runs, from its steps and its feature's Background."""
    stages: dict[tuple[str, str], set[str]] = {}
    for path in sorted((root / FEATURES).glob("*.feature")):
        feature = Parser().parse(TokenScanner(path.read_text(encoding="utf-8")))["feature"]
        background = " ".join(s["text"] for c in feature["children"] if "background" in c
                              for s in c["background"]["steps"])
        for child in feature["children"]:
            sc = child.get("scenario")
            if not sc:
                continue
            text = background + " " + " ".join(s["text"] for s in sc["steps"])
            found = {a or b for a, b in STAGE_RE.findall(text)}
            runs: set[str] = set()
            for stage in found:
                runs |= set(TRAINING) if stage == "all" else {stage}
            if "predict" in runs or "bundle" in text:
                runs |= set(TRAINING) | {"predict"}  # a prediction needs a trained run first
            if "evaluate" in runs:
                runs |= set(TRAINING)  # evaluate continues a trained run
            if runs - {"predict"}:
                runs.add("validate")  # every training stage starts with validate
            stages[(path.name, sc["name"])] = runs or {"validate"}  # no stage named: CLI and configuration only
    return stages


def stage_closures() -> dict[str, set[str]]:
    """Engine modules each stage imports, transitively; the CLI's own imports count for every stage."""
    import grimp  # installed with import-linter

    graph = grimp.build_graph("ml_cycle")
    closures = {s: {m} | graph.find_upstream_modules(m) for s, m in STAGE_ENTRY.items()}
    stage_modules = set(STAGE_ENTRY.values())
    shared = {CLI}
    for imported in graph.find_modules_directly_imported_by(CLI) - stage_modules:
        shared |= {imported} | graph.find_upstream_modules(imported)
    return {s: c | shared for s, c in closures.items()}


def module_name(path: str) -> str | None:
    if not (path.startswith("src/ml_cycle/") and path.endswith(".py")):
        return None
    return path.removeprefix("src/").removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def select(changed: list[str], root: Path = ROOT, closures: dict[str, set[str]] | None = None) -> list[str] | None:
    """Node ids of the affected scenarios; None means run everything."""
    if any(p.startswith(EVERYTHING) for p in changed):
        return None
    affected_stages: set[str] = set()
    for path in changed:
        name = module_name(path)
        if name is None:
            continue
        closures = closures if closures is not None else stage_closures()
        hit = {s for s, modules in closures.items() if name in modules}
        if not hit:
            return None  # an engine module no stage imports (package init, a new module): be safe
        affected_stages |= hit
    features = {Path(p).name for p in changed if p.startswith(FEATURES + "/") and p.endswith(".feature")}
    modules = {p for p in changed if p.startswith(ACCEPTANCE + "/test_") and p.endswith("_scenarios.py")}
    runs = scenario_stages(root)
    selected = []
    for module, feature, name in bindings(root):
        if (feature in features or module in modules
                or runs.get((feature, name), set(TRAINING)) & affected_stages):
            selected.append(f"{module}::{slug(feature, name)}")
    return sorted(set(selected))


def changed_files(base: str) -> list[str]:
    def git(*args: str) -> list[str]:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, encoding="utf-8",
                              check=True).stdout.split()

    return sorted(set(git("diff", "--name-only", f"{base}...HEAD")) | set(git("diff", "--name-only", "HEAD"))
                  | set(git("ls-files", "--others", "--exclude-standard")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--args-file", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        changed = changed_files(args.base)
    except subprocess.CalledProcessError:
        print(f"[acceptance] base {args.base} not found: running every scenario")
        changed = ["tools/ci/"]
    selection = select(changed)
    total = len(bindings(ROOT))
    if selection is None:
        args.args_file.write_text(ACCEPTANCE + "\n", encoding="utf-8")
        print(f"[acceptance] shared ground changed: all {total} scenarios")
    else:
        args.args_file.write_text("".join(s + "\n" for s in selection), encoding="utf-8")
        print(f"[acceptance] {len(selection)} of {total} scenarios affected by {len(changed)} changed file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
