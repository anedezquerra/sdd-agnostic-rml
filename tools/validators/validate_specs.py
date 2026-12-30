"""Consistency checks for the specification set (run by `make spec-lint`).

Each check returns a list of problem strings; an empty list means the check passed.
The same functions are exercised by tests/contract/test_spec_consistency.py.

Usage:
    python tools/validators/validate_specs.py [repo_root]
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gherkin.parser import Parser
from gherkin.token_scanner import TokenScanner
from jsonschema import Draft202012Validator
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]


def _sibling(name: str) -> Any:
    """Import a module that sits next to this file, by path (no sys.path changes)."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_oracle = _sibling("config_semantics")  # the data-free rule oracle
config_semantics, errors = _oracle.config_semantics, _oracle.errors

SPEC = "specs/agnostic_regression_ml_lifecycle_specification.md"
THREAT_MODEL = "specs/security/threat-models/model-bundle-and-plugin-loading.md"
ERROR_POLICY = "specs/behavior/matrices/error-policy.csv"
OPTION_MATRIX = "specs/behavior/matrices/variable-option-compatibility.csv"
REFERENCE_CONFIG = "tests/fixtures/valid/pipeline_config.yaml"
BINARY_CONFIG = "tests/fixtures/valid/pipeline_config_binary.yaml"
SCHEMAS = {
    "pipeline_config": "specs/data/schemas/pipeline_config.schema.json",
    "hitl_overrides": "specs/data/schemas/hitl_overrides.schema.json",
    "run_manifest": "specs/data/schemas/run_manifest.schema.json",
}
# (schema, fixture, expected_valid)
FIXTURE_EXPECTATIONS = [
    ("pipeline_config", "tests/fixtures/valid/pipeline_config.yaml", True),
    ("pipeline_config", "tests/fixtures/invalid/bad_leakage_config.yaml", True),  # fails semantically, not structurally
    ("pipeline_config", BINARY_CONFIG, True),
    ("hitl_overrides", "tests/fixtures/valid/hitl_overrides.yaml", True),
    ("hitl_overrides", "tests/fixtures/invalid/hitl_overrides_forbidden_key.yaml", False),
]
# Paths that specs reference on purpose before they exist.
PLANNED_PATHS: set[str] = set()
# Files that describe history and may mention retired paths.
HISTORICAL_FILES = {"CHANGELOG.md", "specs/architecture/adr/004-package-layout.md"}

MOJIBAKE = chr(0xE2) + chr(0x20AC)  # how "—" etc. look after double UTF-8 encoding
CODE_RE = re.compile(r"\b[EWI]-[A-Z]+-\d{3}\b")
REQ_DEF_RE = re.compile(r"\*\*((?:FR|SEC)-[A-Z]*-?\d{2})\b")
PATH_RE = re.compile(r"((?:specs|tests)/[A-Za-z0-9_./-]+\.(?:md|json|csv|feature|yaml|py))")


def load_yaml(path: Path) -> Any:
    """Load YAML 1.2 safely, rejecting duplicate keys (FR-CFG-02)."""
    yaml = YAML(typ="safe", pure=True)
    yaml.allow_duplicate_keys = False
    return yaml.load(path.read_text(encoding="utf-8"))


def _text(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8")


def _spec_files(root: Path) -> list[Path]:
    return [p for p in root.glob("specs/**/*") if p.is_file() and p.suffix in {".md", ".feature", ".json", ".csv"}]


def check_schemas(root: Path) -> list[str]:
    problems = []
    for rel in SCHEMAS.values():
        try:
            Draft202012Validator.check_schema(json.loads(_text(root, rel)))
        except Exception as exc:
            problems.append(f"{rel}: invalid JSON Schema: {exc}")
    return problems


def check_fixtures(root: Path) -> list[str]:
    problems = []
    for schema_name, rel, expected in FIXTURE_EXPECTATIONS:
        validator = Draft202012Validator(json.loads(_text(root, SCHEMAS[schema_name])))
        try:
            doc = load_yaml(root / rel)
        except Exception as exc:
            problems.append(f"{rel}: not loadable as YAML 1.2: {exc}")
            continue
        errors = list(validator.iter_errors(doc))
        if expected and errors:
            problems += [f"{rel}: {'/'.join(map(str, e.absolute_path))}: {e.message}" for e in errors]
        if not expected and not errors:
            problems.append(f"{rel}: expected to violate {schema_name} schema but is valid")
    return problems


def check_reference_config_in_spec(root: Path) -> list[str]:
    spec = _text(root, SPEC)
    start = spec.find("```yaml\nproject:")
    if start < 0:
        return [f"{SPEC}: reference configuration block not found"]
    block = spec[start + len("```yaml\n"):]
    block = block[: block.index("```")].rstrip("\n")
    fixture = _text(root, REFERENCE_CONFIG)
    fixture = fixture[fixture.index("project:"):].rstrip("\n")
    return [] if block == fixture else [f"{SPEC} §3 YAML block differs from {REFERENCE_CONFIG}"]




def check_reference_config_semantics(root: Path) -> list[str]:
    """The reference configuration of every task passes every data-free rule (config_semantics oracle)."""
    return [f"{rel}: {finding}" for rel in (REFERENCE_CONFIG, BINARY_CONFIG)
            for finding in errors(config_semantics(load_yaml(root / rel), (root / rel).parent, root))]


INVALID_CONFIGS = "tests/fixtures/invalid/config"
EXPECT_RE = re.compile(r"^# expect: ([EWI]-[A-Z]+-\d{3})$", re.MULTILINE)
# Codes the oracle cannot decide from a configuration alone; their fixtures are only checked to be well-formed.
ORACLE_GAPS = {"E-CFG-013"}
# validate-stage codes that are decidable from configuration (and files next to it) and therefore need a fixture.
CONFIG_ONLY_CODES = {
    "E-CFG-001", "E-CFG-002", "E-CFG-003", "E-CFG-004", "E-CFG-005", "E-CFG-006", "E-CFG-007", "E-CFG-008",
    "E-CFG-009", "E-CFG-011", "E-CFG-012", "E-CFG-013", "E-CFG-014", "E-CFG-015", "E-CFG-016", "E-CFG-017",
    "E-CFG-018", "E-CFG-019", "E-CFG-020", "E-CFG-021", "W-CFG-001", "E-LEAK-001", "E-LEAK-002", "E-PLG-001", "E-PLG-002",
    "E-PLG-003", "E-PLG-005", "E-PLG-006", "E-PLG-007", "E-SEC-001", "W-PRT-001",
}


def check_invalid_fixtures(root: Path) -> list[str]:
    """Each invalid fixture fails for exactly the code it declares, and every config-only code has one."""
    problems: list[str] = []
    validator = Draft202012Validator(json.loads(_text(root, SCHEMAS["pipeline_config"])))
    covered: set[str] = set()
    for path in sorted((root / INVALID_CONFIGS).glob("*.yaml")):
        rel = path.relative_to(root).as_posix()
        m = EXPECT_RE.search(path.read_text(encoding="utf-8"))
        if not m:
            problems.append(f"{rel}: missing '# expect: <code>' header")
            continue
        code = m.group(1)
        covered.add(code)
        if not path.name.startswith(code):
            problems.append(f"{rel}: file name must start with its expected code {code}")
        try:
            cfg = load_yaml(path)
        except Exception as exc:
            if code != "E-CFG-001":
                problems.append(f"{rel}: not loadable ({exc.__class__.__name__}) but expects {code}")
            continue
        if code == "E-CFG-001":
            problems.append(f"{rel}: expects E-CFG-001 but loads as YAML 1.2")
            continue
        schema_errors = list(validator.iter_errors(cfg))
        if code == "E-CFG-002":
            if not schema_errors:
                problems.append(f"{rel}: expects E-CFG-002 but is schema-valid")
            continue
        if schema_errors:
            problems.append(f"{rel}: expects {code} but is not schema-valid: {schema_errors[0].message}")
            continue
        if code in ORACLE_GAPS:
            continue
        findings = config_semantics(cfg, path.parent, root)
        found = {f.split(":")[0] for f in findings}
        expected_errors = {code} if code.startswith("E-") else set()
        if {f for f in found if f.startswith("E-")} != expected_errors or code not in found:
            problems.append(f"{rel}: expected {code} alone, oracle found {sorted(f for f in found if f.startswith('E-') or f == code)}")
    problems += [f"no invalid fixture for config-only code {c}" for c in sorted(CONFIG_ONLY_CODES - covered)]
    return problems


def check_features(root: Path) -> list[str]:
    problems = []
    for f in sorted((root / "specs/behavior/features").glob("*.feature")):
        try:
            Parser().parse(TokenScanner(f.read_text(encoding="utf-8")))
        except Exception as exc:
            problems.append(f"{f.name}: {exc}")
    return problems


def check_matrices(root: Path) -> list[str]:
    problems = []
    for f in sorted((root / "specs/behavior/matrices").glob("*.csv")):
        rows = list(csv.reader(io.StringIO(f.read_text(encoding="utf-8"))))
        ragged = [i + 1 for i, r in enumerate(rows) if len(r) != len(rows[0])]
        if ragged:
            problems.append(f"{f.name}: rows {ragged} do not match the header width")
    return problems


def check_error_codes(root: Path) -> list[str]:
    rows = list(csv.DictReader(io.StringIO(_text(root, ERROR_POLICY))))
    defined = [r["code"] for r in rows]
    problems = [f"{ERROR_POLICY}: duplicate code {c}" for c in sorted({c for c in defined if defined.count(c) > 1})]
    for r in rows:
        prefix = r["code"][0]
        expected = {"E": "error", "W": "warning", "I": "info"}[prefix]
        if r["severity"] != expected:
            problems.append(f"{ERROR_POLICY}: {r['code']} has severity {r['severity']}, expected {expected}")
    used: dict[str, set[str]] = {}
    for f in _spec_files(root) + [p for p in root.glob("tests/**/*") if p.is_file() and p.suffix in {".yaml", ".py"}]:
        rel = f.relative_to(root).as_posix()
        if rel == ERROR_POLICY or rel.startswith("tests/contract/"):
            continue
        for code in CODE_RE.findall(f.read_text(encoding="utf-8")):
            used.setdefault(code, set()).add(rel)
    problems += [f"code {c} used in {sorted(used[c])} but not defined in {ERROR_POLICY}" for c in sorted(set(used) - set(defined))]
    problems += [f"code {c} defined in {ERROR_POLICY} but never used in specs" for c in sorted(set(defined) - set(used))]
    spec_ids = set(REQ_DEF_RE.findall(_text(root, SPEC) + _text(root, THREAT_MODEL)))
    for r in rows:
        for token in r["spec_ref"].split():
            if re.fullmatch(r"(FR|SEC)-[A-Z]*-?\d{2}", token) and token not in spec_ids:
                problems.append(f"{ERROR_POLICY}: {r['code']} references unknown requirement {token}")
    return problems


def check_paths(root: Path) -> list[str]:
    problems = []
    sources = _spec_files(root) + [root / n for n in ("STRUCTURE.md", "FILES.md", "CHANGELOG.md", "README.md") if (root / n).exists()]
    for f in sources:
        for rel in set(PATH_RE.findall(f.read_text(encoding="utf-8"))):
            rel = rel.rstrip(".")
            if "<" in rel or rel in PLANNED_PATHS:
                continue
            if not (root / rel).exists():
                problems.append(f"{f.relative_to(root).as_posix()} references missing {rel}")
    return problems


REQ_TAG_RE = re.compile(r"^@((?:FR|SEC)-[A-Z]*-?\d{2})$")


def check_traceability(root: Path) -> list[str]:
    """Every FR-/SEC- requirement is tagged on at least one scenario; requirement tags live on scenarios only."""
    defined = set(REQ_DEF_RE.findall(_text(root, SPEC) + _text(root, THREAT_MODEL)))
    tagged: set[str] = set()
    problems: list[str] = []
    for f in sorted((root / "specs/behavior/features").glob("*.feature")):
        feature = Parser().parse(TokenScanner(f.read_text(encoding="utf-8")))["feature"]
        problems += [f"{f.name}: requirement tag {t['name']} must be on a scenario, not the feature"
                     for t in feature.get("tags", []) if REQ_TAG_RE.match(t["name"])]
        for child in feature["children"]:
            for t in (child.get("scenario") or {}).get("tags", []):
                if m := REQ_TAG_RE.match(t["name"]):
                    tagged.add(m.group(1))
    problems += [f"requirement {r} has no scenario tagged @{r}" for r in sorted(defined - tagged)]
    problems += [f"tag @{r} does not match any requirement" for r in sorted(tagged - defined)]
    return problems


ASSERTION_RE = re.compile(r'(?<!no )(?:error|warning|notice) "([EWI]-[A-Z]+-\d{3})"')


def check_code_assertions(root: Path) -> list[str]:
    """Every catalogued code is positively asserted by at least one scenario step."""
    defined = [r["code"] for r in csv.DictReader(io.StringIO(_text(root, ERROR_POLICY)))]
    asserted = {c for _, _, text in concrete_steps(root) for c in ASSERTION_RE.findall(text)}
    return [f"code {c} is never asserted by a scenario" for c in defined if c not in asserted]


def repo_files(root: Path) -> list[Path]:
    """Files git tracks or would track (respecting .gitignore); every file outside .git when root is not a repository."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root, capture_output=True, check=True,
        ).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        return [f for f in root.rglob("*") if ".git" not in f.relative_to(root).parts and f.is_file()]
    return [root / rel for rel in sorted(set(out.split("\0"))) if rel and (root / rel).is_file()]


def check_text_hygiene(root: Path) -> list[str]:
    problems = []
    for f in repo_files(root):
        if f.suffix not in {".md", ".yml", ".yaml", ".toml", ".json", ".feature", ".csv", ".py"} and f.name not in {"Makefile", ".gitignore", ".gitattributes"}:
            continue
        rel = f.relative_to(root).as_posix()
        text = f.read_text(encoding="utf-8")
        if MOJIBAKE in text:
            problems.append(f"{rel}: mojibake (double-encoded UTF-8)")
        if rel not in HISTORICAL_FILES and rel != "tools/validators/validate_specs.py" and (
            re.search(r"src/(generated|core|adapters|shared)/", text) or "use-cases" in text
        ):
            problems.append(f"{rel}: stale pre-ADR-004 source path")
    return problems










STEP_CATALOGUE = "specs/behavior/features/steps.md"
STEP_PARAMS = {
    "string": r'"(?:[^"\\]|\\.)*"',
    "int": r"-?\d+",
    "number": r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?%?",
    "list": r"\[[^\]]*\]",
    "mapping": r"\{(?:[^{}]|\{[^{}]*\})*\}",  # one level of nesting
    "dir": r"[a-z_]+_dir",
}
STEP_PARAMS["value"] = "(?:" + "|".join([STEP_PARAMS["string"], STEP_PARAMS["number"], "true", "false", "null",
                                          STEP_PARAMS["list"], STEP_PARAMS["mapping"]]) + ")"


def step_pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a catalogue pattern ({param}, (a|b) alternation, literal text) into a regex."""
    out, i = [], 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "{" and (end := pattern.find("}", i)) > i and pattern[i + 1:end] in STEP_PARAMS:
            out.append(STEP_PARAMS[pattern[i + 1:end]])
            i = end + 1
            continue
        out.append({"(": "(?:", "|": "|", ")": ")"}.get(ch, re.escape(ch)))
        i += 1
    return re.compile("".join(out))


def load_step_catalogue(root: Path) -> list[str]:
    text = _text(root, STEP_CATALOGUE)
    text = text[text.index("## Setup"):]  # skip the syntax table
    return [m.group(1).replace("\\|", "|") for m in re.finditer(r"^\| `(.+?)` \|", text, re.MULTILINE)]


def concrete_steps(root: Path) -> list[tuple[str, int, str]]:
    """(file, line, text) for every step after Scenario Outline expansion."""
    from gherkin.pickles.compiler import Compiler

    result = []
    for f in sorted((root / "specs/behavior/features").glob("*.feature")):
        doc = Parser().parse(TokenScanner(f.read_text(encoding="utf-8")))
        doc["uri"] = f.name
        lines: dict[str, int] = {}
        for child in doc["feature"]["children"]:
            for node in (child.get("background"), child.get("scenario")):
                for step in (node or {}).get("steps", []):
                    lines[step["id"]] = step["location"]["line"]
        for pickle in Compiler().compile(doc):
            for step in pickle["steps"]:
                result.append((f.name, lines.get(step["astNodeIds"][0], 0), step["text"]))
    return result


def check_step_catalogue(root: Path) -> list[str]:
    """Every concrete step matches exactly one catalogue pattern; every pattern is used."""
    patterns = load_step_catalogue(root)
    problems = [f"{STEP_CATALOGUE}: duplicate pattern `{p}`" for p in sorted({p for p in patterns if patterns.count(p) > 1})]
    compiled = [(p, step_pattern_to_regex(p)) for p in dict.fromkeys(patterns)]
    used: set[str] = set()
    seen: set[tuple[str, int, str]] = set()
    for file, line, text in concrete_steps(root):
        hits = [p for p, rx in compiled if rx.fullmatch(text)]
        used.update(hits)
        if (file, line, text) in seen:
            continue
        seen.add((file, line, text))
        if not hits:
            problems.append(f"{file}:{line}: no catalogue pattern matches: {text}")
        elif len(hits) > 1:
            problems.append(f"{file}:{line}: ambiguous, matches {len(hits)} patterns: {text}")
    problems += [f"{STEP_CATALOGUE}: unused pattern `{p}`" for p, _ in compiled if p not in used]
    return problems


REGISTRY = "specs/behavior/matrices/estimator-registry.csv"
METRIC_DIRECTION = "specs/behavior/matrices/metric-direction.csv"
METRIC_DEFINITIONS = "specs/ai/evals/metric-definitions.md"
CLASSIFICATION_DEFINITIONS = "specs/ai/evals/classification-metric-definitions.md"
TASK_TABLE = "specs/behavior/matrices/task-compatibility.csv"




def check_versions(root: Path) -> list[str]:
    """The contract version in the spec header equals the reference configuration's config_version."""
    m = re.search(r"\*\*Configuration Contract Version:\*\* `(\d+\.\d+)`", _text(root, SPEC))
    cfg_version = load_yaml(root / REFERENCE_CONFIG)["project"]["config_version"]
    if not m:
        return [f"{SPEC}: header does not state the configuration contract version"]
    return [] if m.group(1) == cfg_version else [
        f"spec header states contract {m.group(1)} but {REFERENCE_CONFIG} has config_version {cfg_version}"]


def check_metric_lists(root: Path) -> list[str]:
    """The schema enum, metric-direction.csv and the two definition documents list the same metrics, per task."""
    schema = json.loads(_text(root, SCHEMAS["pipeline_config"]))
    in_schema = set(schema["$defs"]["builtinMetric"]["enum"])
    direction = list(csv.DictReader(io.StringIO(_text(root, METRIC_DIRECTION))))
    in_direction = {r["metric"] for r in direction} - {"custom:<name>"}
    defined = {
        "regression": set(re.findall(r"^\| `([a-z_0-9]+)` \| .*\$", _text(root, METRIC_DEFINITIONS), re.MULTILINE)),
        "binary": set(re.findall(r"^\| `([a-z_0-9]+)` \| binary\b", _text(root, CLASSIFICATION_DEFINITIONS), re.MULTILINE)),
    }
    in_definitions = defined["regression"] | defined["binary"]
    problems = []
    for label, found in (("metric-direction.csv", in_direction), ("the metric definitions", in_definitions)):
        if found != in_schema:
            problems.append(f"{label} metrics differ from the schema: missing {sorted(in_schema - found)}, extra {sorted(found - in_schema)}")
    for task, names in defined.items():
        tagged = {r["metric"] for r in direction if task in r["tasks"].split("|")} - {"custom:<name>"}
        if tagged != names:
            problems.append(f"metric-direction.csv and the {task} definitions disagree on {sorted(tagged ^ names)}")
    tasks = {r["task_type"] for r in csv.DictReader(io.StringIO(_text(root, TASK_TABLE)))}
    if tasks != set(schema["properties"]["project"]["properties"]["task_type"]["enum"]):
        problems.append(f"{TASK_TABLE} and the schema list different task types")
    return problems


ACCEPTANCE_TESTS = "tests/acceptance"
FEATURES_README = "specs/behavior/features/README.md"
STRUCTURED_TAG_RE = re.compile(r"P[1-3]|stage-(?:validate|eda|train|evaluate|predict)|acceptance-9\.2\.[1-4]"
                               r"|spec-\d+(?:\.\d+)*")


def feature_tags(root: Path) -> list[tuple[str, str]]:
    """(feature file, tag without @) for every feature and scenario tag."""
    found = []
    for f in sorted((root / "specs/behavior/features").glob("*.feature")):
        feature = Parser().parse(TokenScanner(f.read_text(encoding="utf-8")))["feature"]
        nodes = [feature] + [child.get("scenario") or {} for child in feature["children"]]
        found += [(f.name, t["name"].lstrip("@")) for node in nodes for t in node.get("tags", [])]
    return found


def check_feature_tags(root: Path) -> list[str]:
    """Every tag matches the vocabulary of the features README (requirement tags are checked by traceability)."""
    table = _text(root, FEATURES_README)
    topics = set(re.findall(r"`@([a-z0-9][a-z0-9-]*)`", next(line for line in table.splitlines() if "| Topic. |" in line)))
    # NFR areas are named in the main specification (section 9) and the NFR documents.
    nfr_text = _text(root, SPEC) + "".join(p.read_text(encoding="utf-8") for p in sorted((root / "specs/architecture/nfr").glob("*.md")))
    nfr_areas = set(re.findall(r"\b(NFR-[A-Z]+)\b", nfr_text))
    problems = []
    for name, tag in feature_tags(root):
        if REQ_TAG_RE.match("@" + tag) or tag in topics or tag in nfr_areas or STRUCTURED_TAG_RE.fullmatch(tag):
            continue
        problems.append(f"{name}: tag @{tag} is not in the tag table of {FEATURES_README}")
    return problems


def declared_scenarios(root: Path) -> set[tuple[str, str]]:
    """(feature file, scenario name) for every Scenario and Scenario Outline."""
    found = set()
    for f in sorted((root / "specs/behavior/features").glob("*.feature")):
        doc = Parser().parse(TokenScanner(f.read_text(encoding="utf-8")))
        for child in doc["feature"]["children"]:
            for node in [child, *child.get("rule", {}).get("children", [])]:
                if "scenario" in node:
                    found.add((f.name, node["scenario"]["name"].strip()))
    return found


def bound_scenarios(root: Path) -> list[tuple[str, str, str]]:
    """(test module, feature file, scenario name) from each `*_SCENARIOS` literal in tests/acceptance."""
    import ast

    found = []
    for f in sorted((root / ACCEPTANCE_TESTS).glob("test_*.py")):
        for node in ast.parse(f.read_text(encoding="utf-8")).body:
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0] if isinstance(node, ast.Assign) else None
            if isinstance(target, ast.Name) and target.id.endswith("_SCENARIOS") and node.value is not None:
                for feature, names in ast.literal_eval(node.value).items():
                    found += [(f.name, feature, name) for name in names]
    return found


def check_scenario_bindings(root: Path) -> list[str]:
    """Every scenario is bound exactly once, and every binding names a scenario that exists."""
    declared = declared_scenarios(root)
    bound = bound_scenarios(root)
    problems = [f"{module}: binds unknown scenario {feature}: {name!r}"
                for module, feature, name in bound if (feature, name) not in declared]
    counts: dict[tuple[str, str], int] = {}
    for _, feature, name in bound:
        counts[(feature, name)] = counts.get((feature, name), 0) + 1
    problems += [f"{feature}: scenario {name!r} is bound {n} times" for (feature, name), n in sorted(counts.items()) if n > 1]
    problems += [f"{feature}: scenario {name!r} is not bound in {ACCEPTANCE_TESTS}" for feature, name in sorted(declared - set(counts))]
    return problems


CHECKS: dict[str, Callable[[Path], list[str]]] = {
    "schemas": check_schemas,
    "fixtures": check_fixtures,
    "reference-config-in-spec": check_reference_config_in_spec,
    "reference-config-semantics": check_reference_config_semantics,
    "features": check_features,
    "matrices": check_matrices,
    "error-codes": check_error_codes,
    "paths": check_paths,
    "traceability": check_traceability,
    "code-assertions": check_code_assertions,
    "step-catalogue": check_step_catalogue,
    "scenario-bindings": check_scenario_bindings,
    "feature-tags": check_feature_tags,
    "invalid-fixtures": check_invalid_fixtures,
    "versions": check_versions,
    "metric-lists": check_metric_lists,
    "text-hygiene": check_text_hygiene,
}


def main(argv: list[str]) -> int:
    root = Path(argv[1]).resolve() if len(argv) > 1 else ROOT
    failed = 0
    for name, check in CHECKS.items():
        problems = check(root)
        print(f"[{'ok' if not problems else 'FAIL'}] {name}")
        for p in problems:
            print(f"    - {p}")
        failed += bool(problems)
    print(f"\n{len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
