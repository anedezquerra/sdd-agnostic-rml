"""Data-free configuration rules (shared by the engine and `make spec-lint`).

Evaluates every rule in specs/behavior/matrices/error-policy.csv that can be decided from a
configuration file alone (no dataset, no imports of project code) and returns findings as
"CODE: message". It exists to keep the specification's examples honest: the reference
configuration must produce no E- codes, and every invalid fixture must produce exactly the
E- code it is named after. It is not the engine; the engine implements the same rules.

Not covered here (need data, the filesystem or estimator introspection): E-CFG-013,
E-IO-001, and all E-ING-*, E-PRT-* data checks.
"""

from __future__ import annotations

import ast
import csv
import io
import re
import sys
from pathlib import Path
from typing import Any

from ml_cycle.core.domain.task import Task, task_for, task_rules

OPTION_MATRIX = "specs/behavior/matrices/variable-option-compatibility.csv"
OPERATIONS = "specs/behavior/matrices/derived-feature-operations.csv"
REGISTRY = "specs/behavior/matrices/estimator-registry.csv"
METRICS = "specs/behavior/matrices/metric-direction.csv"
SPLIT_CV = "specs/behavior/matrices/split-cv-compatibility.csv"
SPEC = "specs/agnostic_regression_ml_lifecycle_specification.md"
ACQUISITION_ORDER = {"long_before_target": 0, "near_target": 1, "after_target": 2}
PLUGIN_ALLOWED_IMPORTS = {"numpy", "pandas", "scipy", "sklearn", "__future__"} | set(sys.stdlib_module_names)


def _rows(root: Path, rel: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO((root / rel).read_text(encoding="utf-8"))))


def _arity_ok(spec: str, n: int) -> bool:
    lo, _, hi = spec.partition("..")
    return int(lo) <= n <= int(hi or lo)


def _types_ok(spec: str, types: list[str]) -> bool:
    if spec.startswith("any"):
        return True
    parts = [p.strip() for p in spec.split("+")]
    if len(parts) == 1:
        parts = parts * len(types)
    return len(parts) == len(types) and all(t in p.split("|") for t, p in zip(types, parts, strict=True))


def _engine_contract(root: Path) -> tuple[int, int]:
    generated = root / "contract.py"
    if generated.is_file():  # running inside the package: generated/contract.py
        m = re.search(r"\((\d+), (\d+)\)", generated.read_text(encoding="utf-8"))
        assert m
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"\*\*Configuration Contract Version:\*\* `(\d+)\.(\d+)`", (root / SPEC).read_text(encoding="utf-8"))
    assert m, "contract version not stated in the specification header"
    return int(m.group(1)), int(m.group(2))


def _inside(base: Path, rel: str) -> bool:
    try:
        return (base / rel).resolve().is_relative_to(base.resolve())
    except OSError:
        return False


def _module_tree(base: Path, rel: str) -> ast.Module | None:
    path = base / rel
    return ast.parse(path.read_text(encoding="utf-8")) if path.is_file() else None


def config_semantics(cfg: dict[str, Any], base: Path, root: Path) -> list[str]:
    """Return 'CODE: message' findings for a parsed, schema-valid configuration.

    Args:
        cfg: The parsed configuration.
        base: Directory of the configuration file (the project root).
        root: Directory containing ``specs/...``: the repository root, or ``ml_cycle/generated``.
    """
    out: list[str] = []

    def add(code: str, msg: str) -> None:
        out.append(f"{code}: {msg}")

    variables = cfg["variables"]
    by_name = {v["name"]: v for v in variables}
    names = [v["name"] for v in variables]

    # contract version
    major, minor = (int(x) for x in cfg["project"]["config_version"].split("."))
    e_major, e_minor = _engine_contract(root)
    if major != e_major or minor > e_minor:
        add("E-CFG-015", f"config_version {major}.{minor} not supported (engine {e_major}.{e_minor})")

    # variables
    if len(names) != len(set(names)):
        add("E-CFG-004", "duplicate variable names")
    if sum(v["dependency"] == "dependent" for v in variables) != 1:
        add("E-CFG-003", "not exactly one dependent variable")
    if sum(v["type"] == "sample_weight" for v in variables) > 1:
        add("E-CFG-016", "more than one sample_weight variable")
    options = {r["type"]: r for r in _rows(root, OPTION_MATRIX)}
    for v in variables:
        row = options[v["type"]]
        if v["dependency"] not in row["allowed_dependency"].split("|"):
            add("E-CFG-012", f"{v['name']}: dependency {v['dependency']} not allowed for type {v['type']}")
        for option, column in (("imputation", "allowed_imputation"), ("scaler", "allowed_scaler"), ("encoding", "allowed_encoding")):
            if option in v and v[option] not in row[column].split(" ")[0].split("|"):
                add("E-CFG-012", f"{v['name']}: {option}={v[option]} not allowed for type {v['type']}")
        if "min_value" in v and "max_value" in v and v["min_value"] > v["max_value"]:
            add("E-CFG-006", f"{v['name']}: min_value > max_value")
        if v["dependency"] != "dependent":
            if v["acquisition_time"] == "after_target":
                add("I-LEAK-001", f"{v['name']} stripped from X")
            elif v["acquisition_time"] == "near_target" and v["dependency"] == "independent":
                if v.get("allow_near_target_in_training"):
                    add("W-LEAK-001", f"{v['name']} included by opt-in")
                else:
                    add("E-LEAK-001", f"{v['name']} is near_target without opt-in")

    # task (spec §3.1)
    task = task_for(cfg)
    rules = task_rules(root, task)
    for v in variables:
        if v["dependency"] == "dependent":
            allowed_by_type = v["dependency"] in options[v["type"]]["allowed_dependency"].split("|")
            if v["type"] not in rules["target_types"].split("|"):
                if allowed_by_type:  # otherwise reported above
                    add("E-CFG-012", f"{v['name']}: type {v['type']} cannot be the target of a {task.name} task; "
                                     f"allowed: {rules['target_types'].replace('|', ', ')}")
            else:
                for problem in task.declaration_problems(v):
                    add("E-CFG-021", f"{v['name']}: {problem}")
            if rules["target_transform"] != "allowed" and v.get("target_transform", "none") != "none":
                add("E-CFG-012", f"{v['name']}: target_transform={v['target_transform']} not allowed for a {task.name} task")
        elif "positive_class" in v:
            add("E-CFG-012", f"{v['name']}: positive_class is allowed only on the target")

    # analytic EDA
    eda = cfg.get("analytic_eda", {})
    miss = eda.get("missingness", {})
    if miss.get("keep_max_pct", 5.0) > miss.get("impute_max_pct", 40.0):
        add("E-CFG-006", "keep_max_pct > impute_max_pct")
    methods = eda.get("outlier_detection", {}).get("methods", {})
    total = sum(m["weight"] for m in methods.values() if m["enabled"])
    if methods and abs(total - 1.0) > 1e-6:
        add("E-CFG-005", f"enabled outlier weights sum to {total:g}")
    tail = methods.get("tail_percentile", {})
    if tail and tail.get("lower_percentile", 1.5) >= tail.get("upper_percentile", 97.0):
        add("E-CFG-006", "lower_percentile >= upper_percentile")

    # references
    declared = set(names)
    for section in cfg.get("visual_eda", {}).get("combinations", {}).values():
        for chart in section:
            refs = chart.get("variables", []) + [chart[k] for k in ("x", "y", "hue") if k in chart]
            for r in refs:
                if r not in declared and r not in {d["name"] for d in cfg.get("feature_engineering", {}).get("derived_features", [])}:
                    add("E-CFG-007", f"chart references undeclared {r}")
    candidates = {c["name"]: c for c in cfg["modeling"]["candidates"]}
    for c in candidates.values():
        for b in c.get("base_estimators", []):
            if b not in candidates:
                add("E-CFG-007", f"{c['name']} references undeclared candidate {b}")
    tuning = cfg.get("hyperparameter_tuning", {})
    for cand, space in tuning.get("search_spaces", {}).items():
        if cand not in candidates:
            add("E-CFG-007", f"search space for undeclared candidate {cand}")
        for param, p in space.items():
            if p["type"] in ("int", "float"):
                if p["low"] > p["high"]:
                    add("E-CFG-006", f"{cand}.{param}: low > high")
                if p.get("log") and p["low"] <= 0:
                    add("E-CFG-006", f"{cand}.{param}: log scale with low <= 0")
                if p.get("log") and "step" in p:
                    add("E-CFG-006", f"{cand}.{param}: step combined with log")

    # partitioning
    part = cfg["partitioning"]
    split, cv = part["split_strategy"], part.get("cv_strategy", {})
    for col_key, needed, strategy in (("group_column", "group", "group"), ("temporal_column", "datetime", "temporal")):
        col = part.get(col_key)
        if col and col not in by_name:
            add("E-CFG-007", f"{col_key} references undeclared {col}")
        elif col and split == strategy and by_name[col]["type"] != needed:
            add("E-CFG-008", f"{col_key} {col} must be of type {needed}")
    fits = True
    for key, value, column in (("split_strategy", split, "split_strategies"),
                               ("cv_strategy.method", cv.get("method", "kfold") if cv.get("enabled") else None, "cv_methods")):
        if value is not None and value not in rules[column].split("|"):
            add("E-CFG-021", f"{key} {value} does not fit a {task.name} task; allowed: {rules[column].replace('|', ', ')}")
            fits = False
    if cv.get("enabled") and fits:
        verdict = {(r["split_strategy"], r["cv_method"]): r for r in _rows(root, SPLIT_CV)}[(split, cv.get("method", "kfold"))]
        if verdict["verdict"] == "error":
            add("E-CFG-008", f"{split} split with {cv.get('method')} CV: {verdict['reason']}")
        elif verdict["verdict"] == "warn":
            add("W-PRT-001", f"{split} split with {cv.get('method')} CV: {verdict['reason']}")
    if cv.get("enabled") and part.get("validation_size", 0.2):
        add("W-PRT-002", "validation_size ignored because CV is enabled")
    uses_groups = split == "group" or (cv.get("enabled") and cv.get("method") == "group_kfold")
    if any(v["type"] == "group" for v in variables) and not uses_groups:
        add("W-PRT-003", "group variable declared but not used for splitting")

    # metrics
    custom = {m["name"] for m in cfg["evaluation"].get("custom_metrics", [])}
    modeling = cfg["modeling"]
    for key in ("primary_metric", "tie_breaker_metric"):
        metric = modeling.get(key, "")
        if metric.startswith("custom:") and metric[7:] not in custom:
            add("E-CFG-009", f"{key} references undeclared custom metric {metric[7:]}")
    if modeling.get("tie_breaker_metric") == modeling["primary_metric"]:
        add("W-CFG-001", "tie_breaker_metric equals primary_metric")
    out += _task_metrics(cfg, root, task)

    # estimator registry
    registry = {r["name"]: r for r in _rows(root, REGISTRY)}
    has_weights = any(v["type"] == "sample_weight" for v in variables)
    balanced = modeling.get("class_weight", "none") != "none"
    if balanced and rules["class_weight"] != "allowed":
        add("E-CFG-021", f"class_weight {modeling['class_weight']} does not fit a {task.name} task")
        balanced = False
    uses = [(modeling["baseline"]["estimator"], "baseline", modeling["baseline"])]
    for c in candidates.values():
        if "estimator" in c:
            uses.append((c["estimator"], "candidate", c))
        if "meta_estimator" in c:
            uses.append((c["meta_estimator"]["estimator"], "meta", c["meta_estimator"]))
    for name, role, owner in uses:
        entry = registry.get(name)
        if entry is None:
            add("E-CFG-011", f"unregistered estimator {name}; supported estimators: {sorted(registry)}")
            continue
        if role not in entry["allowed_roles"].split("|"):
            add("E-CFG-018", f"{name} is not allowed as {role}")
        if task.name not in entry["tasks"].split("|"):
            add("E-CFG-021", f"estimator {name} does not fit a {task.name} task")
        if (has_weights or balanced) and entry["sample_weight"] != "true":
            add("E-CFG-018", f"{name} does not support sample weights"
                             + ("" if has_weights else ", which class_weight balanced needs"))
        if entry["seed_param"] and entry["seed_param"] in owner.get("params", {}):
            add("E-CFG-017", f"{name} sets {entry['seed_param']} in params")

    # custom metric plugin
    module = cfg["paths"].get("custom_metrics_module")
    if custom and not module:
        add("E-PLG-001", "custom metrics declared but paths.custom_metrics_module is not set")
    if module:
        if not _inside(base, module):
            add("E-SEC-001", f"custom_metrics_module {module} resolves outside the project root")
        elif (tree := _module_tree(base, module)) is None:
            add("E-PLG-001", f"custom_metrics_module {module} not found")
        else:
            functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
            for m in cfg["evaluation"].get("custom_metrics", []):
                fn = functions.get(m["function"])
                if fn is None:
                    add("E-PLG-002", f"function {m['function']} not defined in {module}")
                    continue
                positional = fn.args.posonlyargs + fn.args.args
                accepted = {a.arg for a in positional + fn.args.kwonlyargs}
                if len(positional) < 2 and fn.args.vararg is None:
                    add("E-PLG-003", f"{m['function']} cannot take (y_true, y_pred)")
                elif fn.args.kwarg is None and not set(m.get("kwargs", {})) <= accepted:
                    add("E-PLG-003", f"{m['function']} cannot bind kwargs {sorted(set(m['kwargs']) - accepted)}")

    # feature engineering
    out += _feature_engineering(cfg, base, root, by_name)

    # at least one feature
    features = [v for v in variables if v["dependency"] == "independent" and v["acquisition_time"] != "after_target"
                and not v.get("exclude_from_training")]
    derived = [d for d in (cfg.get("feature_engineering") or {}).get("derived_features", [])
               if not d.get("exclude_from_training")]
    if not features and not derived:
        add("E-CFG-014", "no feature remains in X")
    return out


def _task_metrics(cfg: dict[str, Any], root: Path, task: Task) -> list[str]:
    """Metrics of another task (E-CFG-021), and accuracy as the metric that decides (W-CFG-003)."""
    tasks = {r["metric"]: r["tasks"].split("|") for r in _rows(root, METRICS)}
    modeling = cfg["modeling"]
    named = [(key, modeling[key]) for key in ("primary_metric", "tie_breaker_metric") if modeling.get(key)]
    named += [("builtin_metrics", metric) for metric in cfg["evaluation"].get("builtin_metrics", [])]
    out = [f"E-CFG-021: {key} {metric} does not fit a {task.name} task" for key, metric in named
           if metric in tasks and task.name not in tasks[metric]]
    if modeling["primary_metric"] == "accuracy" and not any(m.startswith("primary_metric") for m in out):
        out.append("W-CFG-003: accuracy as primary_metric looks good on imbalanced classes even when no positive row is "
                   "found; pr_auc is recommended")
    return out


def _feature_engineering(cfg: dict[str, Any], base: Path, root: Path, variables: dict[str, Any]) -> list[str]:
    out: list[str] = []

    def add(code: str, msg: str) -> None:
        out.append(f"{code}: {msg}")

    fe = cfg.get("feature_engineering") or {}
    derived = fe.get("derived_features", [])
    if not derived:
        return out
    ops = {r["operation"]: r for r in _rows(root, OPERATIONS)}
    known = {n: (v["type"], v["acquisition_time"], v["dependency"] == "dependent") for n, v in variables.items()}
    generated = {f"{n}__{f}" for n, v in variables.items() if v["type"] == "datetime" for f in v.get("extract_features", [])}
    names = [d["name"] for d in derived]
    plugin_uses: list[dict[str, Any]] = []
    for name in set(variables) & (set(names) | generated):
        add("E-CFG-007", f"generated feature name {name} collides with a declared variable")
    for d in derived:
        name, op = d["name"], ops[d["operation"]]
        types, acquisitions, target_input, ok = [], [], False, True
        for i in d["inputs"]:
            if i in known:
                t, acq, is_target = known[i]
                types.append(t)
                acquisitions.append(acq)
                target_input |= is_target
            elif i in names:
                add("E-CFG-020", f"{name} uses {i}, which is defined later")
                ok = False
            else:
                add("E-CFG-007", f"{name} uses undeclared input {i}")
                ok = False
        if not _arity_ok(op["arity"], len(d["inputs"])):
            add("E-CFG-019", f"{name}: {d['operation']} takes {op['arity']} inputs")
        elif ok and not _types_ok(op["input_types"], types):
            add("E-CFG-019", f"{name}: input types {types} not allowed for {d['operation']}")
        if d["operation"] == "bin" and not 2 <= d.get("params", {}).get("n_bins", 0) <= 100:
            add("E-CFG-019", f"{name}: bin needs n_bins between 2 and 100")
        acquisition = max(acquisitions, key=lambda a: ACQUISITION_ORDER.get(a, -1), default="long_before_target")
        if target_input or acquisition == "after_target":
            add("E-LEAK-002", f"{name} is derived from the target or an after_target variable")
            acquisition = "after_target"
        elif acquisition == "near_target":
            if d.get("allow_near_target_in_training"):
                add("W-LEAK-001", f"derived feature {name} included by opt-in")
            else:
                add("E-LEAK-001", f"derived feature {name} inherits near_target without its own opt-in")
        if d["operation"] == "plugin":
            plugin_uses.append(d)
            for o in d["outputs"]:
                known[f"{name}__{o['name']}"] = (o["type"], acquisition, target_input)
        else:
            known[name] = (op["output_type"], acquisition, target_input)
    if plugin_uses:
        module = fe.get("plugins_module")
        if not module:
            add("E-PLG-005", "plugin derived features need feature_engineering.plugins_module")
        elif not _inside(base, module):
            add("E-SEC-001", f"plugins_module {module} resolves outside the project root")
        elif (tree := _module_tree(base, module)) is None:
            add("E-PLG-005", f"plugins_module {module} not found")
        else:
            classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
            for node in ast.walk(tree):
                imported = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                for n in imported:
                    if n.split(".")[0] not in PLUGIN_ALLOWED_IMPORTS:
                        add("E-PLG-007", f"{module} imports {n}, outside the allowed set")
            for d in plugin_uses:
                cls = classes.get(d["plugin_class"])
                if cls is None:
                    add("E-PLG-006", f"plugin class {d['plugin_class']} not defined in {module}")
                    continue
                methods = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}
                if not {"fit", "transform"} <= set(methods):
                    add("E-PLG-007", f"{cls.name} must define fit and transform")
                init = methods.get("__init__")
                accepted = {a.arg for a in (init.args.args[1:] + init.args.kwonlyargs)} if init else set()
                if init is not None and init.args.kwarg is None and not set(d.get("params", {})) <= accepted:
                    add("E-PLG-007", f"{cls.name} cannot bind params {sorted(set(d['params']) - accepted)}")
    return out


def errors(findings: list[str]) -> list[str]:
    return [f for f in findings if f.startswith("E-")]
