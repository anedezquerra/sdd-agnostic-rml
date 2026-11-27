"""Setup steps that build the scenario's configuration."""

from __future__ import annotations

import copy
import os
import re
from typing import Any

import pytest
from harness import (
    Project,
    _marker_module,
    cat,
    lit,
    s,
)
from pytest_bdd import step


# ================================================================ setup: configuration
@step(cat("the reference configuration {path:string}"))
@step(cat("the configuration {path:string}"))
def _use_config(project: Project, path: str) -> None:
    project.use_config(s(path))


@step(cat("the configuration key {key:string} is set to {value:value}"))
def _set_key(project: Project, key: str, value: str) -> None:
    project.set_key(s(key), lit(value))


@step(cat("the configuration key {key:string} is removed"))
def _remove_key(project: Project, key: str) -> None:
    project.remove_key(s(key))


@step(cat("the configuration key {key:string} is written as the unquoted literal {number:number}"))
def _unquoted(project: Project, key: str, number: str) -> None:
    project.set_key(s(key), "__RAW_LITERAL__")
    project.text_edits.append(lambda text: re.sub(r"'?__RAW_LITERAL__'?", number, text))


@step(cat("the configuration file contains invalid YAML syntax"))
def _invalid_yaml(project: Project) -> None:
    project.text_edits.append(lambda text: text + "\nbroken: [unclosed\n")


@step(cat("the configuration file contains the tag {tag:string}"))
def _yaml_tag(project: Project, tag: str) -> None:
    payload = f'\ninjected: {s(tag)} ["echo pwned > pwned.txt"]\n'
    project.text_edits.append(lambda text: text + payload)


@step(cat("the configuration file contains the key {key:string} twice under {section:string}"))
def _duplicate_key(project: Project, key: str, section: str) -> None:
    project.text_edits.append(lambda text: text.replace(f"{s(section)}:\n", f"{s(section)}:\n  {s(key)}: 1\n", 1))


@step(cat("the configuration declares {count:int} variables with dependency {dependency:string}"))
def _dependents(project: Project, count: str, dependency: str) -> None:
    target = project.var("target_yield")
    if int(count) == 0:
        target["dependency"] = "metadata"
        target.pop("target_transform", None)
    elif int(count) == 2:
        project.var("sensor_temp_c")["dependency"] = s(dependency)


@step(cat("the configuration declares the variable {name:string} twice"))
def _declare_twice(project: Project, name: str) -> None:
    project.cfg["variables"].append(copy.deepcopy(project.var(s(name))))


@step(cat("the configuration declares two variables of type {kind:string}"))
def _two_of_type(project: Project, kind: str) -> None:
    for n in ("weight_a", "weight_b"):
        project.cfg["variables"].append({"name": n, "type": s(kind), "dependency": "metadata", "acquisition_time": "long_before_target"})
        project.ensure_column(n)


@step(cat("the configuration declares a variable {name:string} of type {kind:string} with dependency {dependency:string} and acquisition_time {acq:string}"))
@step(cat("the configuration declares a variable {name:string} of type {kind:string} with dependency {dependency:string}"))
def _declare(project: Project, name: str, kind: str, dependency: str, acq: str = '"long_before_target"') -> None:
    project.cfg["variables"].append({"name": s(name), "type": s(kind), "dependency": s(dependency), "acquisition_time": s(acq)})
    project.ensure_column(s(name))


@step(cat("every independent variable is declared with dependency {dependency:string}"))
def _all_independent(project: Project, dependency: str) -> None:
    for v in project.cfg["variables"]:
        if v["dependency"] == "independent":
            v["dependency"] = s(dependency)


@step(cat("a candidate {name:string} with estimator {estimator:string} and a declared variable of type {kind:string}"))
def _candidate_with_weights(project: Project, name: str, estimator: str, kind: str) -> None:
    project.cfg["modeling"]["candidates"].append({"name": s(name), "type": "single", "estimator": s(estimator), "params": {}})
    project.cfg["variables"].append({"name": "row_weight", "type": s(kind), "dependency": "metadata", "acquisition_time": "long_before_target"})
    project.ensure_column("row_weight")


# Small static params (fast acceptance runs) and a search space for each estimator the scenario adds.
_ADDED_CANDIDATES: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "CatBoostRegressor": ({"iterations": 200, "depth": 6, "learning_rate": 0.1}, {
        "depth": {"type": "int", "low": 4, "high": 8},
        "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
        "l2_leaf_reg": {"type": "float", "low": 1.0, "high": 10.0, "log": True}}),
    "NGBRegressor": ({"n_estimators": 200, "learning_rate": 0.05}, {
        "n_estimators": {"type": "int", "low": 100, "high": 500, "step": 50},
        "learning_rate": {"type": "float", "low": 0.005, "high": 0.1, "log": True},
        "minibatch_frac": {"type": "float", "low": 0.5, "high": 1.0}}),
}


@step(cat("a candidate {name:string} with estimator {estimator:string} and a search space, added to the base estimators of {ensemble:string}"))
def _added_candidate(project: Project, name: str, estimator: str, ensemble: str) -> None:
    params, space = _ADDED_CANDIDATES[s(estimator)]
    candidates = project.cfg["modeling"]["candidates"]
    position = next(i for i, c in enumerate(candidates) if c["name"] == s(ensemble))
    candidates.insert(position, {"name": s(name), "enabled": True, "type": "single", "estimator": s(estimator),
                                 "params": dict(params)})
    candidates[position + 1]["base_estimators"].append(s(name))
    project.cfg["hyperparameter_tuning"].setdefault("search_spaces", {})[s(name)] = space


@step(cat("a derived feature {name:string} with operation {op:string} on inputs {inputs:list} and params {params:mapping}"))
@step(cat("a derived feature {name:string} with operation {op:string} on inputs {inputs:list}"))
def _derived(project: Project, name: str, op: str, inputs: str, params: str = "{}") -> None:
    fe = project.cfg.setdefault("feature_engineering", {}).setdefault("derived_features", [])
    fe.append({"name": s(name), "operation": s(op), "inputs": lit(inputs), "params": lit(params)})


@step(cat("a derived feature {name:string} with operation {op:string} on inputs {inputs:list} declared before derived feature {later:string}"))
def _derived_before(project: Project, name: str, op: str, inputs: str, later: str) -> None:
    fe = project.cfg.setdefault("feature_engineering", {}).setdefault("derived_features", [])
    fe.append({"name": s(name), "operation": s(op), "inputs": lit(inputs)})
    fe.append({"name": s(later), "operation": "square", "inputs": ["sensor_temp_c"]})


@step(cat("the split strategy is {split:string} and CV is disabled"))
def _split_no_cv(project: Project, split: str) -> None:
    project.set_key("partitioning.split_strategy", s(split))
    project.set_key("partitioning.cv_strategy.enabled", False)


@step(cat("the split strategy is {split:string} and the CV method is {method:string} with {n:int} splits"))
@step(cat("the split strategy is {split:string} and the CV method is {method:string}"))
def _split_cv(project: Project, split: str, method: str, n: str = "5") -> None:
    project.set_key("partitioning.split_strategy", s(split))
    project.set_key("partitioning.cv_strategy.enabled", True)
    project.set_key("partitioning.cv_strategy.method", s(method))
    project.set_key("partitioning.cv_strategy.n_splits", int(n))


@step(cat("the custom metrics module {path:string} defines {function:string}"))
def _metrics_defines(project: Project, path: str, function: str) -> None:
    assert f"def {s(function)}(" in (project.root / s(path)).read_text(encoding="utf-8")


@step(cat("the custom metrics module path is {path:string}"))
def _metrics_path(project: Project, path: str) -> None:
    project.set_key("paths.custom_metrics_module", s(path))
    _marker_module((project.root / s(path)).resolve())


@step(cat("the custom metrics module path is (?P<kind>an absolute path outside the project root|a symlink inside the project pointing outside of it)"))
def _metrics_path_outside(project: Project, kind: str) -> None:
    target = project.outside / "custom_metrics.py"
    _marker_module(target)
    if "symlink" in kind:
        link = project.root / "plugins" / "linked_metrics.py"
        try:
            link.symlink_to(target)
        except OSError:
            pytest.skip("creating symlinks needs extra privileges on this system")
        project.set_key("paths.custom_metrics_module", "plugins/linked_metrics.py")
    else:
        project.set_key("paths.custom_metrics_module", str(target))


@step(cat("the (?P<which>custom metrics|feature plugin) module (?P<problem>does not exist|raises ImportError on import)"))
def _module_problem(project: Project, which: str, problem: str) -> None:
    key = "feature_engineering.plugins_module" if which == "feature plugin" else "paths.custom_metrics_module"
    node, k = project.resolve(key)
    if problem == "does not exist":
        node[k] = "plugins/does_not_exist.py"
    else:
        module = project.root / node[k]
        module.write_text("raise ImportError('broken on purpose')\n" + module.read_text(encoding="utf-8"), encoding="utf-8")


@step(cat("the feature plugin module imports {package:string}"))
def _plugin_imports(project: Project, package: str) -> None:
    module = project.root / project.cfg["feature_engineering"]["plugins_module"]
    module.write_text(f"import {s(package)}\n" + module.read_text(encoding="utf-8"), encoding="utf-8")


@step(cat("the function {function:string} is not defined in the custom metrics module"))
def _function_missing(project: Project, function: str) -> None:
    module = project.root / project.cfg["paths"]["custom_metrics_module"]
    module.write_text(module.read_text(encoding="utf-8").replace(f"def {s(function)}(", "def renamed_metric("), encoding="utf-8")


@step(cat("the custom metric function accepts only y_true as a parameter"))
def _bad_signature(project: Project) -> None:
    module = project.root / project.cfg["paths"]["custom_metrics_module"]
    module.write_text(module.read_text(encoding="utf-8") + "\n\ndef asymmetric_underprediction_penalty(y_true):\n    return 0.0\n", encoding="utf-8")


@step(cat("the working directory is different from the configuration file directory"))
def _other_cwd(project: Project) -> None:
    project.cwd = project.tmp / "elsewhere"
    project.cwd.mkdir()


@step(cat("the directory configured as {key:string} is read-only"))
def _read_only(project: Project, key: str) -> None:
    if os.name == "nt":
        pytest.skip("read-only directories cannot be enforced through permissions on Windows")
    directory = project.root / project.cfg["paths"][s(key).split(".")[-1]]
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o500)


@step(cat("the local timezone is {tz:string}"))
def _local_tz(project: Project, tz: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", s(tz))
