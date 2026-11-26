"""Step definitions for the feature files (specs/behavior/features/steps.md).

Each step is declared in the catalogue's own syntax with named parameters, e.g.
`{key:string}`, so a definition can be compared with its catalogue entry at a glance.
The harness builds a fresh project directory per scenario, runs the real CLI in-process
and inspects the manifest, the daily log and the Parquet artifacts it produced.
"""

from __future__ import annotations

import copy
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pytest_bdd import parsers, step
from ruamel.yaml import YAML
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/fixtures/generators"))
from synthetic import make_inference_frame, make_synthetic_regression, write_dataset  # noqa: E402

from ml_cycle.adapters.inbound import cli, evaluate_stage, train_stage  # noqa: E402
from ml_cycle.core.use_cases import predict as predict_use_case  # noqa: E402
from ml_cycle.adapters.outbound import bundles as bundle_loader  # noqa: E402
from ml_cycle.adapters.outbound import run_store  # noqa: E402
from ml_cycle.shared.config import loader as config_loader  # noqa: E402
from ml_cycle.shared.config.loader import parse_yaml  # noqa: E402
from ml_cycle.core.use_cases import train as train_use_case  # noqa: E402
from ml_cycle.shared.errors import exit_code_for  # noqa: E402

# ---------------------------------------------------------------- catalogue-syntax parsers
_PARAM = {
    "string": r'"(?:[^"\\]|\\.)*"',
    "int": r"-?\d+",
    "number": r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?%?",
    "list": r"\[[^\]]*\]",
    "mapping": r"\{(?:[^{}]|\{[^{}]*\})*\}",
    "dir": r"[a-z_]+_dir",
}
_PARAM["value"] = "(?:" + "|".join([_PARAM["string"], _PARAM["number"], "true", "false", "null", _PARAM["list"], _PARAM["mapping"]]) + ")"


def cat(pattern: str) -> Any:
    """Turn a catalogue pattern with named parameters ({name:type}, (a|b)) into a pytest-bdd regex parser."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("(?P<", i):  # named alternatives pass through: (?P<name>a|b)
            end = pattern.index(">", i)
            out.append(pattern[i:end + 1])
            i = end + 1
            continue
        if pattern[i] == "{" and (m := re.match(r"\{(\w+):(\w+)\}", pattern[i:])):
            out.append(f"(?P<{m.group(1)}>{_PARAM[m.group(2)]})")
            i += m.end()
            continue
        out.append({"(": "(?:", "|": "|", ")": ")"}.get(pattern[i], re.escape(pattern[i])))
        i += 1
    return parsers.re("".join(out))


def lit(text: str) -> Any:
    """A step parameter written as a YAML literal (quoted strings, numbers, booleans, lists, mappings)."""
    return parse_yaml(text, "step value")


def s(text: str) -> str:
    return json.loads(text)


# ---------------------------------------------------------------- project harness
class Project:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.root = tmp / "project"
        self.root.mkdir(parents=True)
        self.cfg: dict[str, Any] = {}
        self.original: dict[str, Any] = {}
        self.text_edits: list[Any] = []
        self.frame: pd.DataFrame | None = None
        self.header_edits: list[tuple[str, str]] = []
        self.data_format = "csv"
        self.write_data = True
        self.edited_ids: list[str] = []
        self.edited_col = ""
        self.cwd: Path = self.root
        self.exit_codes: list[int] = []
        self.started_at: datetime | None = None
        self.last_key = ""
        self.log_mark = 0
        self.outside = tmp / "outside"
        self.outside.mkdir()
        self.compare_csv = False
        self.runs: dict[str, str] = {}  # run alias ("R1") -> run_id
        self.training_results: list[Any] = []  # TrainingResult of every train stage run in-process
        self.reads: list[str] = []  # files opened for reading during runs
        self.plugin_calls: list[dict[str, Any]] = []  # recorded feature-plugin fit/transform calls
        self.artifact_hashes: dict[str, dict[str, str]] = {}  # alias -> {path: sha256} after creation
        self.case: dict[str, Any] = {}  # synthetic promotion inputs for 'champion promotion is decided'
        self.decision: dict[str, Any] | None = None
        self.metric_calls: list[dict[str, Any]] = []  # custom metric calls: function, kwargs, stage
        self.unpickles: list[int] = []  # bundle unpickling passes during runs
        self.inference: pd.DataFrame | None = None  # inference dataset written before each predict run
        self.inference_rows: list[int] = []  # inference rows a step edited
        self.last_predict: list[str] = []  # argv of the last predict run
        self.scored: list[int] = []  # rows scored by a bundle pipeline during predict runs
        self.estimators: list[tuple[str, Any]] = []  # (registry name, estimator) built during runs
        self.trace_memory = False  # trace Python allocations during runs (tracemalloc)
        self.peak_memory: int | None = None  # peak traced bytes of the last traced run
        self.stdout = ""  # standard output of the last run

    # configuration --------------------------------------------------------
    def use_config(self, rel: str) -> None:
        src = ROOT / rel
        self.cfg = YAML(typ="safe", pure=True).load(src.read_text(encoding="utf-8"))
        self.original = copy.deepcopy(self.cfg)
        plugins = src.parent / "plugins"
        if plugins.is_dir():
            shutil.copytree(plugins, self.root / "plugins")

    def resolve(self, path: str, create: bool = False) -> tuple[Any, Any]:
        tokens = re.findall(r"([^.\[\]]+)|\[([^\]]+)\]", path)
        node: Any = self.cfg
        for idx, (key, sel) in enumerate(tokens[:-1]):
            nxt_is_sel = bool(tokens[idx + 1][1])
            if key:
                if key not in node and create:
                    node[key] = [] if nxt_is_sel else {}
                node = node[key]
            else:
                node = node[int(sel)] if sel.isdigit() else next(x for x in node if x.get("name") == sel)
        key, sel = tokens[-1]
        if sel:
            return node, int(sel) if sel.isdigit() else next(i for i, x in enumerate(node) if x.get("name") == sel)
        return node, key

    def set_key(self, path: str, value: Any) -> None:
        node, key = self.resolve(path, create=True)
        node[key] = value
        self.last_key = path

    def remove_key(self, path: str) -> None:
        node, key = self.resolve(path)
        if isinstance(node, dict):
            node.pop(key, None)  # removing an absent key leaves it absent
        else:
            del node[key]

    def var(self, name: str) -> dict[str, Any] | None:
        return next((v for v in self.cfg["variables"] if v["name"] == name), None)

    # data ----------------------------------------------------------------
    def data(self) -> pd.DataFrame:
        if self.frame is None:
            self.frame = make_synthetic_regression()
        return self.frame

    def ensure_column(self, col: str) -> None:
        frame = self.data()
        if col not in frame.columns:
            kind = (self.var(col) or {}).get("type", "string")
            frame[col] = 1.0 if kind in ("numerical", "sample_weight") else "true" if kind == "boolean" else "x"

    def pick_rows(self, col: str, count: int) -> list[int]:
        rng = np.random.default_rng(zlib.crc32(col.encode()))
        rows = sorted(rng.choice(np.arange(10, len(self.data())), size=count, replace=False).tolist())
        self.edited_ids = [str(self.data().loc[r, "record_id"]) for r in rows]
        self.edited_col = col
        return rows

    # running ---------------------------------------------------------------
    def config_path(self) -> Path:
        return self.root / "pipeline_config.yaml"

    def materialize(self) -> None:
        yaml = YAML(typ="safe", pure=True)
        yaml.default_flow_style = False
        buf = io.StringIO()
        yaml.dump(self.cfg, buf)
        text = buf.getvalue()
        for edit in self.text_edits:
            text = edit(text)
        self.config_path().write_text(text, encoding="utf-8")
        paths = self.cfg.get("paths")
        if not self.write_data or not isinstance(paths, dict) or "input_data" not in paths or "://" in str(paths["input_data"]):
            return
        target = self.root / self.cfg["paths"]["input_data"]
        if self.data_format != "csv":
            target = target.with_suffix(".xlsx" if self.data_format == "xlsx" else ".parquet")
            self.cfg["paths"]["input_data"] = str(Path(self.cfg["paths"]["input_data"]).with_suffix(target.suffix)).replace("\\", "/")
            self.config_path().write_text(text.replace("dataset.csv", target.name), encoding="utf-8")
        write_dataset(self.data(), target, self.data_format)
        if self.header_edits and self.data_format == "csv":
            lines = target.read_text(encoding="utf-8").split("\n", 1)
            for old, new in self.header_edits:
                lines[0] = lines[0].replace(old, new)
            target.write_text("\n".join(lines), encoding="utf-8")

    def run(self, argv: list[str]) -> int:
        self.materialize()
        self.log_mark = len(self.events())
        self.started_at = datetime.now(UTC)
        previous = Path.cwd()
        os.chdir(self.cwd)
        if self.trace_memory:
            import tracemalloc

            tracemalloc.start()
        import contextlib

        stdout = io.StringIO()
        try:
            with _spies(self), contextlib.redirect_stdout(stdout):
                code = cli.main(argv)
        finally:
            os.chdir(previous)
            self.stdout = stdout.getvalue()
            sys.stdout.write(self.stdout)
            if self.trace_memory:
                self.peak_memory = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
        self.exit_codes.append(code)
        return code

    # inspection ------------------------------------------------------------
    def events(self) -> list[dict[str, Any]]:
        out = []
        for d in {self.root / "logs", self.cwd / "logs"}:
            for f in sorted(d.glob("*.log")):
                out += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        return out

    def latest_events(self) -> list[dict[str, Any]]:
        return self.events()[self.log_mark:]

    def manifests(self) -> list[dict[str, Any]]:
        d = self.root / self.cfg["paths"].get("manifests_dir", "artifacts/manifests/")
        return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(d.glob("*-run-manifest.json"))] if d.is_dir() else []

    def manifest(self) -> dict[str, Any]:
        found = self.manifests()
        assert found, "no run manifest was created"
        return found[-1]

    def artifact(self, name: str) -> pd.DataFrame:
        run_id = self.manifest()["run_id"]
        return pd.read_parquet(self.root / self.cfg["paths"]["temp_parquet_dir"] / f"{run_id}-{name}.parquet")

    def snapshot(self) -> pd.DataFrame:
        return self.artifact("validated-data")

    # runs ------------------------------------------------------------------
    def manifest_file(self, alias: str) -> Path:
        d = self.root / self.cfg["paths"].get("manifests_dir", "artifacts/manifests/")
        return d / f"{self.runs[alias]}-run-manifest.json"

    def manifest_of(self, alias: str) -> dict[str, Any]:
        return json.loads(self.manifest_file(alias).read_text(encoding="utf-8"))

    def edit_manifest(self, alias: str, edit: Any) -> None:
        manifest = self.manifest_of(alias)
        edit(manifest)
        self.manifest_file(alias).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def new_run(self, alias: str, stage: str) -> None:
        """Run a new run to completion and bind its run_id to the alias."""
        before = {m["run_id"] for m in self.manifests()}
        code = self.run(["--config", str(self.config_path()), "--stage", stage])
        assert code == 0, (code, _codes(self.latest_events()))
        (run_id,) = {m["run_id"] for m in self.manifests()} - before
        self.runs[alias] = run_id
        self.artifact_hashes[alias] = {str(f): _sha(f) for f in (self.root / "artifacts").rglob("*")
                                       if f.is_file() and run_id in f.name}


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project(tmp_path)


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


def _marker_module(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("from pathlib import Path\nPath(__file__).with_name('imported.marker').write_text('x')\n"
                    "def asymmetric_underprediction_penalty(y_true, y_pred, **kw):\n    return 0.0\n", encoding="utf-8")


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


# ================================================================ setup: data
@step(cat("the synthetic regression dataset with {n:int} rows and {g:int} groups in {col:string}"))
@step(cat("the synthetic regression dataset with {n:int} rows"))
@step(cat("the synthetic regression dataset"))
def _dataset(project: Project, n: str = "1000", g: str = "50", col: str = '"entity_group_id"') -> None:
    project.frame = make_synthetic_regression(int(n), int(g))


@step(cat("the synthetic regression dataset saved as {fmt:string}"))
def _dataset_format(project: Project, fmt: str) -> None:
    project.data_format = s(fmt)
    project.compare_csv = True


@step(cat("the column {col:string} contains the raw value {value:value} in {n:int} (row|rows)"))
def _raw_value(project: Project, col: str, value: str, n: str) -> None:
    project.ensure_column(s(col))
    rows = project.pick_rows(s(col), int(n))
    raw = lit(value)
    project.data()[s(col)] = project.data()[s(col)].astype(object)
    project.data().loc[rows, s(col)] = "" if raw is None else raw


@step(cat("the column {col:string} contains the raw value {value:value} in {n:int} Train+Val rows"))
def _raw_value_train_val(project: Project, col: str, value: str, n: str) -> None:
    """Partitions depend only on the target, so a validate run of a twin shows which rows are Train+Val."""
    twin = Project(project.tmp / "twin")
    twin.cfg, twin.frame = copy.deepcopy(project.cfg), project.data().copy()
    shutil.copytree(project.root / "plugins", twin.root / "plugins")
    assert twin.run(["--config", str(twin.config_path()), "--stage", "validate"]) == 0
    temp = twin.root / twin.cfg["paths"]["temp_parquet_dir"]
    (test_path,) = temp.glob("*-test.parquet")
    held = set(pd.read_parquet(test_path)["record_id"])
    project.ensure_column(s(col))
    frame = project.data()
    candidates = frame.index[~frame["record_id"].isin(held)]
    rows = list(np.random.default_rng(zlib.crc32(s(col).encode())).choice(candidates, int(n), replace=False))
    frame[s(col)] = frame[s(col)].astype(object)
    frame.loc[rows, s(col)] = lit(value)


@step(cat("the column {col:string} is missing in {n:int} (row|rows)"))
def _missing_rows(project: Project, col: str, n: str) -> None:
    rows = project.pick_rows(s(col), int(n))
    project.data()[s(col)] = project.data()[s(col)].astype(object)
    project.data().loc[rows, s(col)] = ""


@step(cat("the column {col:string} is missing in {pct:number} of rows"))
def _missing_pct(project: Project, col: str, pct: str) -> None:
    """The share holds within Train+Val (rounded up, as EDA analyses those rows) and within Test."""
    share = float(pct.rstrip("%")) / 100
    frame = project.data()
    held = _held_ids(project)
    rng = np.random.default_rng(zlib.crc32(s(col).encode()))
    rows = []
    for in_test in (False, True):
        candidates = frame.index[frame["record_id"].isin(held) == in_test]
        k = int(round(share * len(candidates))) if in_test else int(np.ceil(share * len(candidates) - 1e-9))
        rows += list(rng.choice(candidates, k, replace=False))
    frame[s(col)] = frame[s(col)].astype(object)
    frame.loc[rows, s(col)] = ""


@step(cat("every value of the column {col:string} is {value:value}"))
def _every_value(project: Project, col: str, value: str) -> None:
    project.ensure_column(s(col))
    project.data()[s(col)] = lit(value)


@step(cat("{pct:number} of the column {col:string} values are {value:value}"))
def _share_value(project: Project, pct: str, col: str, value: str) -> None:
    n = int(round(len(project.data()) * float(pct.rstrip("%")) / 100))
    project.data()[s(col)] = project.data()[s(col)].astype(object)
    project.data().loc[: n - 1, s(col)] = lit(value)


@step(cat("the column {col:string} has {n:int} distinct values"))
def _distinct(project: Project, col: str, n: str) -> None:
    frame, k = project.data(), int(n)
    if s(col) == "target_yield":
        frame[s(col)] = [100.0 * (i % k + 1) for i in range(len(frame))]
    else:
        frame[s(col)] = [f"C{i % k:03d}" for i in range(len(frame))]


@step(cat("the column {col:string} uses the format {fmt:string}"))
def _column_format(project: Project, col: str, fmt: str) -> None:
    frame = project.data()
    frame[s(col)] = pd.to_datetime(frame[s(col)]).dt.strftime(s(fmt))


@step(cat("the dataset contains the column {col:string} equal to {source:string}"))
def _copy_column(project: Project, col: str, source: str) -> None:
    project.data()[s(col)] = project.data()[s(source)].astype(float)


@step(cat("the dataset contains the column {col:string} equal to {source:string} plus small noise"))
def _copy_column_noise(project: Project, col: str, source: str) -> None:
    frame = project.data()
    frame[s(col)] = frame[s(source)].astype(float)
    frame[s(col)] += np.random.default_rng(0).normal(0, 0.01 * frame[s(col)].std(), len(frame))


@step(cat("the dataset contains an undeclared column {col:string}"))
def _undeclared(project: Project, col: str) -> None:
    project.data()[s(col)] = "constant"


@step(cat("the dataset has no column {col:string}"))
def _drop_column(project: Project, col: str) -> None:
    project.frame = project.data().drop(columns=[s(col)])


@step(cat("the dataset header of {col:string} is {header:string}"))
def _header(project: Project, col: str, header: str) -> None:
    project.header_edits.append((s(col), s(header)))


@step(cat("the input file has two columns named {col:string}"))
def _duplicate_header(project: Project, col: str) -> None:
    project.data()[f"{s(col)}__dup"] = project.data()[s(col)]
    project.header_edits.append((f"{s(col)}__dup", s(col)))


@step(cat("the input file has a header row and no data rows"))
def _header_only(project: Project) -> None:
    project.frame = project.data().iloc[0:0]


@step(cat("the input file does not exist"))
def _no_input(project: Project) -> None:
    project.write_data = False


@step(cat("one row appears {n:int} times as exact duplicates"))
def _exact_duplicates(project: Project, n: str) -> None:
    frame = project.data()
    project.frame = pd.concat([frame] + [frame.iloc[[0]]] * (int(n) - 1), ignore_index=True)
    project.edited_ids = [str(frame.loc[0, "record_id"])]


@step(cat("two different rows share the {col:string} value {value:string}"))
def _shared_key(project: Project, col: str, value: str) -> None:
    frame = project.data()
    project.first_row = frame.loc[0].copy()
    frame.loc[[0, 1], s(col)] = s(value)


# ================================================================ setup: runs
@step(cat("the pipeline ran with stage {stage:string} and created run {alias:string}"))
def _ran(project: Project, stage: str, alias: str) -> None:
    project.new_run(s(alias), s(stage))


@step(cat("run {alias:string} has only stage {stage:string} completed"))
@step(cat("run {alias:string} has stage {stage:string} completed"))
def _stage_completed(project: Project, alias: str, stage: str) -> None:
    assert s(stage) == "validate", "only validate can be completed by this engine version"
    project.new_run(s(alias), "validate")


@step(cat("run {alias:string} has stage {stage:string} failed"))
def _stage_failed(project: Project, alias: str, stage: str) -> None:
    assert s(stage) == "validate", "only validate failures are simulated by this engine version"
    project.new_run(s(alias), "validate")

    def fail(manifest: dict[str, Any]) -> None:
        manifest["stages"]["validate"].update(status="failed", errors=["E-ING-002"])

    project.edit_manifest(s(alias), fail)


@step(cat("no run {alias:string} exists"))
def _no_run(project: Project, alias: str) -> None:
    project.runs[s(alias)] = "2000-01-01-000000"


@step(cat("two completed runs {first:string} and {second:string} exist"))
def _two_runs(project: Project, first: str, second: str) -> None:
    for alias in (first, second):
        project.new_run(s(alias), "validate")


@step(cat("another live process holds the lock of {alias:string}"))
def _live_lock(project: Project, alias: str) -> None:
    owner = {"host": socket.gethostname(), "pid": os.getppid(), "started_at": datetime.now(UTC).isoformat()}
    project.lock_owner = owner
    project.manifest_file(s(alias)).with_name(f"{project.runs[s(alias)]}.lock").write_text(json.dumps(owner))


@step(cat("the manifest of {alias:string} has schema_version {found:string} and the engine reads manifest version {reads:string}"))
def _manifest_version(project: Project, alias: str, found: str, reads: str) -> None:
    assert run_store.MANIFEST_SCHEMA_VERSION.split(".")[0] == s(reads).split(".")[0], run_store.MANIFEST_SCHEMA_VERSION
    project.edit_manifest(s(alias), lambda manifest: manifest.update(schema_version=s(found)))


@step(cat("the train partition of {alias:string} was modified"))
def _tamper_train(project: Project, alias: str) -> None:
    entry = next(a for a in project.manifest_of(s(alias))["stages"]["validate"]["artifacts"] if a["kind"] == "train_split")
    path = Path(entry["path"])
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)


# ================================================================ actions
@step(cat("the pipeline runs with stage {stage:string} and run id {alias:string}"))
def _continue_run(project: Project, stage: str, alias: str) -> None:
    project.run(["--config", str(project.config_path()), "--stage", s(stage), "--run-id", project.runs[s(alias)]])


@step(cat("the pipeline runs with stage {stage:string}"))
def _run_stage(project: Project, stage: str) -> None:
    project.run(["--config", str(project.config_path()), "--stage", s(stage)])
    if project.compare_csv:
        twin = Project(project.tmp / "twin")
        twin.cfg, twin.frame = copy.deepcopy(project.cfg), project.data().copy()
        shutil.copytree(project.root / "plugins", twin.root / "plugins")
        twin.cfg["ingestion"]["file_format"] = "csv"
        twin.cfg["paths"]["input_data"] = "data/raw/dataset.csv"
        twin.run(["--config", str(twin.config_path()), "--stage", s(stage)])
        project.twin = twin


@step(cat("the pipeline is executed"))
def _run_default(project: Project) -> None:
    project.run(["--config", str(project.config_path())])


@step(cat("the CLI is invoked with arguments {args:string}"))
def _run_args(project: Project, args: str) -> None:
    argv = [str(project.config_path()) if a == "cfg.yaml" else a for a in s(args).split()]
    project.run(argv)


@step(cat("two new runs start within the same second"))
def _same_second(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    frozen = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(run_store, "utc_now", lambda: frozen)
    for _ in range(2):
        project.run(["--config", str(project.config_path()), "--stage", "validate"])


# ================================================================ outcomes: status and codes
def _codes(events: list[dict[str, Any]]) -> list[str]:
    return [e["code"] for e in events if e.get("code")]


@step(cat("the exit code is {code:int}"))
def _exit_code(project: Project, code: str) -> None:
    assert project.exit_codes[-1] == int(code), (project.exit_codes, _codes(project.latest_events()))


@step(cat("both runs exit with code {code:int}"))
def _both_exit(project: Project, code: str) -> None:
    assert project.exit_codes[-2:] == [int(code)] * 2


@step(cat("the pipeline fails with error {code:string}"))
def _fails_with(project: Project, code: str) -> None:
    codes = _codes(project.latest_events())
    assert s(code) in codes, f"expected {s(code)}, logged {codes}"
    assert project.exit_codes[-1] == exit_code_for(s(code)), (project.exit_codes[-1], codes)


@step(cat("the run records (warning|notice) {code:string} with count {n:int} for {name:string}"))
@step(cat("the run records warning {code:string} with count {n:int}"))
@step(cat("the run records (warning|notice) {code:string} for {name:string}"))
@step(cat("the run records (warning|notice) {code:string}"))
def _records(project: Project, code: str, n: str | None = None, name: str | None = None) -> None:
    hits = [e for e in project.latest_events() if e.get("code") == s(code)]
    if project.decision is not None and not project.exit_codes:  # decided without a run
        hits = [{"code": f.code, "message": f.message, "context": f.context} for f in project.decision["notices"]
                if f.code == s(code)]
    assert hits, f"{s(code)} not recorded; logged {_codes(project.latest_events())}"
    if project.manifests() and project.exit_codes:
        stages = project.manifest()["stages"].values()
        recorded = [c for st in stages for c in st.get("warnings", []) + st.get("errors", [])]
        assert s(code) in recorded, project.manifest()["stages"]
    if name is not None:
        hits = [e for e in hits if s(name) in e["message"] or s(name) in json.dumps(e["context"])]
        assert hits, f"{s(code)} does not mention {s(name)}"
    if n is not None:
        assert any(e["context"].get("count") == int(n) for e in hits), [e["context"] for e in hits]


@step(cat("the run records no (error|warning) {code:string}"))
def _records_no(project: Project, code: str) -> None:
    assert s(code) not in _codes(project.latest_events())


def _messages(project: Project, level: str) -> list[str]:
    return [e["message"] for e in project.latest_events() if e["level"] == level]


def _index_form(project: Project, text: str) -> str:
    """variables[sensor_temp_c].type -> variables[3].type, resolved against the configuration before mutation.

    The engine names list items by their `name` unless that name is itself invalid, in which case it
    uses the index; a scenario's expected key path is accepted in either form.
    """
    out, node = "", project.original
    for key, sel in re.findall(r"([^.\[\]]+)|\[([^\]]+)\]", text):
        if key:
            out += f".{key}" if out else key
            node = node.get(key) if isinstance(node, dict) else None
        elif isinstance(node, list):
            idx = int(sel) if sel.isdigit() else next((i for i, x in enumerate(node) if isinstance(x, dict) and x.get("name") == sel), None)
            if idx is None:
                return text
            out += f"[{idx}]"
            node = node[idx]
        else:
            return text
    return out


@step(cat("the (error|warning) message names {first:string} and {second:string}"))
@step(cat("the (error|warning) message names {first:string}"))
def _message_names(project: Project, first: str, second: str | None = None) -> None:
    messages = [e["message"] for e in project.latest_events() if e["level"] in ("ERROR", "WARNING")]
    for expected in [s(first)] + ([s(second)] if second else []):
        forms = {expected, _index_form(project, expected)}
        assert any(f in m for m in messages for f in forms), f"{forms} not named in {messages}"


@step(cat("the error message names the variable and the option"))
def _names_var_option(project: Project) -> None:
    var, option = re.match(r"variables\[(\w+)\]\.(\w+)", project.last_key).groups()
    assert any(var in m and option in m for m in _messages(project, "ERROR")), _messages(project, "ERROR")


@step(cat("the error message reports the actual sum {total:number}"))
def _actual_sum(project: Project, total: str) -> None:
    assert any(total in m for m in _messages(project, "ERROR")), _messages(project, "ERROR")


@step(cat("the error message names the lock owner"))
def _names_lock_owner(project: Project) -> None:
    owner = project.lock_owner
    assert any(owner["host"] in m and str(owner["pid"]) in m for m in _messages(project, "ERROR")), \
        _messages(project, "ERROR")


@step(cat("the error message lists the supported estimators"))
def _lists_estimators(project: Project) -> None:
    assert any("RandomForestRegressor" in m and "Ridge" in m for m in _messages(project, "ERROR"))


@step(cat("the error message suggests rare_category_min_freq or frequency encoding"))
def _suggests(project: Project) -> None:
    assert any("rare_category_min_freq" in m and "frequency" in m for m in _messages(project, "ERROR"))


@step(cat("the error output lists {n:int} violations"))
def _violations(project: Project, n: str) -> None:
    assert sum(1 for e in project.latest_events() if e.get("code") == "E-CFG-002") == int(n)


# ================================================================ outcomes: runs, manifests, files
@step(cat("the manifest of {alias:string} records stage {stage:string} as {status:string}"))
@step(cat("the run manifest records stage {stage:string} as {status:string} with error {code:string}"))
@step(cat("the run manifest records stage {stage:string} as {status:string}"))
def _stage_status(project: Project, stage: str, status: str, code: str | None = None, alias: str | None = None) -> None:
    entry = (project.manifest_of(s(alias)) if alias else project.manifest())["stages"][s(stage)]
    assert entry["status"] == s(status), entry
    if code:
        assert s(code) in entry["errors"], entry


@step(cat("only the validate stage runs"))
def _only_validate(project: Project) -> None:
    assert list(project.manifest()["stages"]) == ["validate"]


@step(cat("the eda, train and evaluate stages are not started"))
def _not_started(project: Project) -> None:
    assert not {"eda", "train", "evaluate"} & set(project.manifest()["stages"])


@step(cat("no run manifest is created"))
def _no_manifest(project: Project) -> None:
    assert not list(project.root.rglob("*-run-manifest.json"))


@step(cat("no file is written outside logs_dir"))
def _nothing_written(project: Project) -> None:
    allowed = {"pipeline_config.yaml"}
    written = [p for p in project.root.rglob("*") if p.is_file() and p.name not in allowed
               and "logs" not in p.parts and "plugins" not in p.parts and "data" not in p.parts]
    assert not written, written


@step(cat("no code from the configuration is executed"))
def _no_code(project: Project) -> None:
    assert not (project.root / "pwned.txt").exists() and not (project.cwd / "pwned.txt").exists()


@step(cat("the module is not imported"))
def _not_imported(project: Project) -> None:
    assert not list(project.tmp.rglob("imported.marker"))


@step(cat("no network connection is attempted"))
def _no_network(project: Project) -> None:
    assert not getattr(project, "connections", [])


@step(cat("the parsed value is the number {number:number}"))
def _parsed_number(project: Project, number: str) -> None:
    cfg = parse_yaml(project.config_path().read_text(encoding="utf-8"), "config")
    value = cfg["hyperparameter_tuning"]["search_spaces"]["xgboost_reg"]["reg_alpha"]["low"]
    assert isinstance(value, float) and value == float(number)


@step(cat("the file {name:string} exists in {directory:dir}"))
def _file_exists(project: Project, name: str, directory: str) -> None:
    run_id = project.manifest()["run_id"]
    assert (project.root / project.cfg["paths"][directory] / s(name).replace("<run_id>", run_id)).is_file()


@step(cat("the run manifest lists them under stage {stage:string}"))
def _listed(project: Project, stage: str) -> None:
    kinds = {a["kind"] for a in project.manifest()["stages"][s(stage)]["artifacts"]}
    assert {"train_split", "test_split", "validated_data"} <= kinds, kinds


@step(cat("every artifact is written under the configuration file directory"))
def _under_config_dir(project: Project) -> None:
    for a in project.manifest()["stages"]["validate"]["artifacts"]:
        assert Path(a["path"]).resolve().is_relative_to(project.root.resolve()), a["path"]
    assert not [p for p in project.cwd.rglob("*") if p.is_file()], list(project.cwd.rglob("*"))


@step(cat("the run_id equals the UTC start time formatted as {fmt:string}"))
def _run_id_utc(project: Project, fmt: str) -> None:
    run_id = datetime.strptime(project.manifest()["run_id"], "%Y-%m-%d-%H%M%S").replace(tzinfo=UTC)
    assert abs((run_id - project.started_at).total_seconds()) < 5


@step(cat("their run_ids differ by at least one second"))
def _distinct_ids(project: Project) -> None:
    ids = [m["run_id"] for m in project.manifests()[-2:]]
    assert len(set(ids)) == 2, ids


@step(cat("every line of the daily log parses as a JSON object"))
def _jsonl(project: Project) -> None:
    for f in (project.root / "logs").glob("*.log"):
        for line in f.read_text(encoding="utf-8").splitlines():
            assert isinstance(json.loads(line), dict)


@step(cat("every object has the fields ts, level, run_id, stage, code and message"))
def _fields(project: Project) -> None:
    assert all({"ts", "level", "run_id", "stage", "code", "message"} <= set(e) for e in project.events())


# ================================================================ outcomes: data and partitions
def _rows_of(frame: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    return frame[frame["record_id"].astype(str).isin(ids)]


@step(cat("those {n:int} values are missing in the validated snapshot"))
def _values_missing(project: Project, n: str) -> None:
    rows = _rows_of(project.snapshot(), project.edited_ids)
    assert len(rows) == int(n) and rows[project.edited_col].isna().all(), rows[project.edited_col]


@step(cat("those {n:int} rows are absent from the validated snapshot"))
def _rows_absent(project: Project, n: str) -> None:
    assert len(project.edited_ids) == int(n) and _rows_of(project.snapshot(), project.edited_ids).empty


@step(cat("in the validated snapshot those rows are (?P<outcome>kept with value {value:number}|kept with a missing value|removed)"))
def _rows_outcome(project: Project, outcome: str, value: str | None = None) -> None:
    rows = _rows_of(project.snapshot(), project.edited_ids)
    if value is not None:
        assert len(rows) == len(project.edited_ids) and (rows[project.edited_col] == float(value)).all()
    elif "missing" in outcome:
        assert len(rows) == len(project.edited_ids) and rows[project.edited_col].isna().all()
    else:
        assert rows.empty


@step(cat("the validated value is ({value:value}|missing)"))
def _validated_value(project: Project, value: str | None = None) -> None:
    got = _rows_of(project.snapshot(), project.edited_ids)[project.edited_col].iloc[0]
    if value is None:
        assert pd.isna(got), got
    elif isinstance(got, pd.Timestamp):
        assert got == pd.Timestamp(s(value)), got
    else:
        assert got == lit(value), got


@step(cat("the validated snapshot contains 1 copy of that row"))
def _one_copy(project: Project) -> None:
    assert len(_rows_of(project.snapshot(), project.edited_ids)) == 1


@step(cat("only the first row with {col:string} {value:string} is in the validated snapshot"))
def _first_row_kept(project: Project, col: str, value: str) -> None:
    rows = project.snapshot()[project.snapshot()[s(col)] == s(value)]
    assert len(rows) == 1 and rows["sensor_temp_c"].iloc[0] == pytest.approx(float(project.first_row["sensor_temp_c"]))


@step(cat("the validated snapshot has no column {col:string}"))
def _no_column(project: Project, col: str) -> None:
    assert s(col) not in project.snapshot().columns


@step(cat("the validated snapshot equals the one produced from csv"))
def _equals_csv(project: Project) -> None:
    pd.testing.assert_frame_equal(project.snapshot(), project.twin.snapshot())


@step(cat("no validated snapshot is written"))
def _no_snapshot(project: Project) -> None:
    assert not list(project.root.rglob("*-validated-data.parquet"))


def _summary(project: Project) -> dict[str, Any]:
    return next(e["context"] for e in reversed(project.latest_events()) if e["message"] == "ingestion summary")


@step(cat("{col:string} reports {n:int} more missing values"))
def _more_missing(project: Project, col: str, n: str) -> None:
    assert _summary(project)["missing"][s(col)] == int(n)


@step(cat("{col:string} reports {n:int} out-of-range values for those rows"))
@step(cat("{col:string} reports {n:int} out-of-range values"))
def _out_of_range(project: Project, col: str, n: str) -> None:
    assert _summary(project)["out_of_range"][s(col)] == int(n)


@step(cat("{col:string} has a (?P<kind>datetime|categorical|float64) dtype"))
def _dtype(project: Project, col: str, kind: str) -> None:
    dtype = project.snapshot()[s(col)].dtype
    if kind == "datetime":
        assert pd.api.types.is_datetime64_any_dtype(dtype), dtype
    elif kind == "categorical":
        assert isinstance(dtype, pd.CategoricalDtype), dtype
    else:
        assert dtype == np.float64, dtype


@step(cat("{col:string} is an ordered categorical with categories {cats:list}"))
def _ordered(project: Project, col: str, cats: str) -> None:
    dtype = project.snapshot()[s(col)].dtype
    assert isinstance(dtype, pd.CategoricalDtype) and dtype.ordered and list(dtype.categories) == lit(cats)


@step(cat("the split was made at random"))
def _random_split(project: Project) -> None:
    snap, test = project.snapshot(), project.artifact("test")
    _, held = train_test_split(np.arange(len(snap)), test_size=project.cfg["partitioning"]["test_size"],
                               random_state=project.cfg["project"]["random_state"])
    assert set(snap.iloc[held]["record_id"]) == set(test["record_id"])


# ================================================================ train stage: instrumentation
def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


class _spies:
    """Record training results, files opened for reading and feature-plugin calls during one CLI run."""

    def __init__(self, project: Project) -> None:
        self.project = project
        self.saved: list[tuple[Any, str, Any]] = []

    def _patch(self, owner: Any, name: str, value: Any) -> None:
        self.saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def __enter__(self) -> _spies:
        project = self.project
        trainer_run = train_use_case.Trainer.run

        def run(trainer: Any, *args: Any, **kwargs: Any) -> Any:
            result = trainer_run(trainer, *args, **kwargs)
            project.training_results.append(result)
            return result

        read_parquet = pd.read_parquet

        def reading(path: Any, *args: Any, **kwargs: Any) -> Any:
            project.reads.append(str(Path(path).resolve()))
            return read_parquet(path, *args, **kwargs)

        path_open = Path.open

        def opening(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if "r" in mode:
                project.reads.append(str(path.resolve()))
            return path_open(path, mode, *args, **kwargs)

        register = train_stage.register_file

        def registering(path: Path) -> Any:
            name, entry = register(path)
            _record_plugin_calls(sys.modules[name])
            return name, entry

        def importing(stage: str, original: Any) -> Any:
            def import_module_file(path: Path) -> Any:
                module = original(path)
                for name, fn in list(vars(module).items()):
                    if callable(fn) and getattr(fn, "__module__", None) == module.__name__ and not isinstance(fn, type):
                        setattr(module, name, _recording(fn, name, stage, project.metric_calls))
                return module
            return import_module_file

        unpickle = bundle_loader.unpickle

        def unpickling(data: bytes, *, probe: bool) -> Any:
            project.unpickles.append(len(data))
            return unpickle(data, probe=probe)

        self._patch(train_stage, "import_module_file", importing("train", train_stage.import_module_file))
        self._patch(evaluate_stage, "import_module_file", importing("evaluate", evaluate_stage.import_module_file))
        score_rows = predict_use_case.score_rows

        def scoring(pipeline: Any, X: pd.DataFrame) -> Any:
            project.scored.append(len(X))
            return score_rows(pipeline, X)

        from ml_cycle.core.domain import estimators

        make_estimator = estimators.make_estimator

        def making(registry: Any, name: str, *args: Any, **kwargs: Any) -> Any:
            built = make_estimator(registry, name, *args, **kwargs)
            project.estimators.append((name, built))
            return built

        self._patch(estimators, "make_estimator", making)
        self._patch(bundle_loader, "unpickle", unpickling)
        self._patch(predict_use_case, "score_rows", scoring)
        self._patch(train_use_case.Trainer, "run", run)
        self._patch(pd, "read_parquet", reading)
        self._patch(Path, "open", opening)
        self._patch(train_stage, "register_file", registering)
        _PLUGIN_CALLS.clear()
        return self

    def __exit__(self, *exc: Any) -> None:
        for owner, name, value in reversed(self.saved):
            setattr(owner, name, value)
        self.project.plugin_calls += list(_PLUGIN_CALLS)


_PLUGIN_CALLS: list[dict[str, Any]] = []


def _recording(fn: Any, name: str, stage: str, calls: list[dict[str, Any]]) -> Any:
    import functools

    @functools.wraps(fn)
    def recorded(*args: Any, **kwargs: Any) -> Any:
        calls.append({"function": name, "kwargs": dict(kwargs), "stage": stage})
        return fn(*args, **kwargs)

    return recorded


def _record_plugin_calls(module: Any) -> None:
    """Wrap fit/transform of every plugin class once; calls are appended to _PLUGIN_CALLS."""
    for cls in [v for v in vars(module).values() if isinstance(v, type) and hasattr(v, "transform")]:
        if getattr(cls, "_recorded", False) or cls.__module__ != module.__name__:
            continue
        fit, transform = cls.fit, cls.transform

        def recorded_fit(self: Any, X: pd.DataFrame, y: Any = None, _fit: Any = fit, _cls: Any = cls) -> Any:
            _PLUGIN_CALLS.append({"call": f"{_cls.__name__}.fit", "index": list(X.index), "columns": list(X.columns),
                                  "y": None if y is None else [float(v) for v in np.asarray(y)]})
            return _fit(self, X, y)

        def recorded_transform(self: Any, X: pd.DataFrame, _transform: Any = transform, _cls: Any = cls) -> Any:
            _PLUGIN_CALLS.append({"call": f"{_cls.__name__}.transform", "index": list(X.index),
                                  "columns": list(X.columns)})
            return _transform(self, X)

        cls.fit, cls.transform, cls._recorded = recorded_fit, recorded_transform, True


def _result(project: Project) -> Any:
    assert project.training_results, f"no train stage ran; logged {_codes(project.latest_events())}"
    return project.training_results[-1]


def _cv(project: Project) -> pd.DataFrame:
    return project.artifact("cv-metrics")


def _train_artifacts(project: Project, kind: str) -> list[dict[str, Any]]:
    return [a for a in project.manifest()["stages"]["train"]["artifacts"] if a["kind"] == kind]


def _bundles(project: Project) -> list[dict[str, Any]]:
    import joblib

    return [joblib.load(a["path"]) for a in _train_artifacts(project, "model_bundle")]


def _training_report(project: Project) -> str:
    (artifact,) = _train_artifacts(project, "training_report")
    return Path(artifact["path"]).read_text(encoding="utf-8")


def _partition(project: Project, name: str) -> pd.DataFrame:
    return project.artifact(name)


def _project_module(project: Project, key: str) -> Path:
    node, k = project.resolve(key)
    return project.root / node[k]


# ================================================================ train stage: setup
@step(cat("the CV method is {method:string} with {n:int} splits"))
def _cv_method(project: Project, method: str, n: str) -> None:
    project.set_key("partitioning.cv_strategy.enabled", True)
    project.set_key("partitioning.cv_strategy.method", s(method))
    project.set_key("partitioning.cv_strategy.n_splits", int(n))


@step(cat("CV is disabled"))
def _cv_disabled(project: Project) -> None:
    project.set_key("partitioning.cv_strategy.enabled", False)


@step(cat("the validation and test partitions contain extreme values for {col:string}"))
def _extreme_values(project: Project, col: str) -> None:
    """Partitions depend only on the target, so a validate run of a twin shows which rows are held out."""
    twin = Project(project.tmp / "twin")
    twin.cfg, twin.frame = copy.deepcopy(project.cfg), project.data().copy()
    shutil.copytree(project.root / "plugins", twin.root / "plugins")
    assert twin.run(["--config", str(twin.config_path()), "--stage", "validate"]) == 0
    temp = twin.root / twin.cfg["paths"]["temp_parquet_dir"]
    held = {r for name in ("test", "val") for path in temp.glob(f"*-{name}.parquet")  # no val partition under CV
            for r in pd.read_parquet(path)["record_id"]}
    assert held
    frame = project.data()
    frame[s(col)] = frame[s(col)].astype(object)
    frame.loc[frame["record_id"].isin(held), s(col)] = (project.var(s(col)) or {}).get("max_value", 1e6) - 1


@step(cat("the column {col:string} (?P<has>has|has no) missing values in the training rows"))
def _training_missing(project: Project, col: str, has: str) -> None:
    if has == "has":
        _missing_rows(project, col, "50")  # 5% of the rows: some always land in every fold's training rows
    else:
        assert not project.data()[s(col)].astype(str).isin(["", "nan", "None"]).any()


@step(cat("{col:string} is replaced by random noise independent of every feature"))
def _noise_target(project: Project, col: str) -> None:
    frame = project.data()
    frame[s(col)] = np.random.default_rng(123).normal(1000.0, 100.0, len(frame)).clip(1.0, 9999.0)


@step(cat("one CV fold contains a single distinct target value"))
def _constant_fold(project: Project) -> None:
    """Time-ordered folds: the first 40% of rows (by time) cover the first two validation blocks."""
    project.set_key("partitioning.split_strategy", "temporal")
    project.set_key("partitioning.cv_strategy.method", "time_series_split")
    frame = project.data()
    frame.loc[: int(len(frame) * 0.4), "target_yield"] = 1000.0


@step(cat("a row where {a:string} is {x:number} and {b:string} is {y:number}"))
@step(cat("a row where {a:string} is {x:number}"))
def _a_row(project: Project, a: str, x: str, b: str | None = None, y: str | None = None) -> None:
    frame = project.data()
    row = 10
    project.edited_ids = [str(frame.loc[row, "record_id"])]
    for col, value in ((a, x), (b, y)):
        if col is not None:
            frame[s(col)] = frame[s(col)].astype(object)
            frame.loc[row, s(col)] = float(value)


@step(cat("the (?P<which>candidate {name:string}|baseline) is configured with parameters that make fitting fail"))
def _failing_params(project: Project, which: str, name: str | None = None) -> None:
    if name is None:
        project.cfg["modeling"]["baseline"]["params"]["alpha"] = -1.0  # rejected by Ridge when fitting
    else:
        candidate = next(c for c in project.cfg["modeling"]["candidates"] if c["name"] == s(name))
        candidate["params"]["max_depth"] = -5  # rejected by the estimator's parameter validation at fit


@step(cat("the candidate {name:string} produces a NaN prediction on one fold"))
def _nan_prediction(project: Project, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from ml_cycle.core.domain.estimators import load_registry
    from ml_cycle.shared.config.loader import GENERATED

    estimator = next(c for c in project.cfg["modeling"]["candidates"] if c["name"] == s(name))["estimator"]
    module_name, _, cls_name = load_registry(GENERATED)[estimator]["import_path"].rpartition(".")
    cls = getattr(__import__(module_name, fromlist=[cls_name]), cls_name)
    predict, calls = cls.predict, {"n": 0}

    def flaky(self: Any, X: Any) -> np.ndarray:
        out = np.asarray(predict(self, X), dtype=float)
        calls["n"] += 1
        if calls["n"] == 2:
            out = out.copy()
            out[0] = np.nan
        return out

    monkeypatch.setattr(cls, "predict", flaky)


_PLUGIN_FAULTS = {
    "returns two columns while one output is declared":
        "def _t(self, X):\n    out = _orig_transform(self, X)\n    out['extra'] = 1.0\n    return out\n",
    "returns one row fewer than it received":
        "def _t(self, X):\n    return _orig_transform(self, X).iloc[1:]\n",
    "returns text for a numerical output":
        "def _t(self, X):\n    out = _orig_transform(self, X)\n    return out.assign(**{c: 'text' for c in out.columns})\n",
    "adds random noise in transform":
        "import numpy as _np\ndef _t(self, X):\n    out = _orig_transform(self, X)\n"
        "    return out + _np.random.default_rng().normal(size=out.shape)\n",
}


@step(cat("the {cls:string} plugin (?P<fault>returns two columns while one output is declared|returns one row fewer than it "
          "received|returns text for a numerical output|adds random noise in transform|stores an open file handle when fitted)"))
def _plugin_fault(project: Project, cls: str, fault: str) -> None:
    module = _project_module(project, "feature_engineering.plugins_module")
    name = s(cls)
    if fault == "stores an open file handle when fitted":
        code = (f"_orig_fit = {name}.fit\ndef _f(self, X, y=None):\n    _orig_fit(self, X, y)\n"
                f"    self.handle_ = open(__file__ if '__file__' in globals() else 'x', 'a')\n    return self\n{name}.fit = _f\n")
    else:
        code = f"_orig_transform = {name}.transform\n" + _PLUGIN_FAULTS[fault] + f"{name}.transform = _t\n"
    module.write_text(module.read_text(encoding="utf-8") + "\n\n" + code, encoding="utf-8")


@step(cat("the custom metric (?P<fault>raises an exception|returns NaN) at compute time"))
def _metric_fault(project: Project, fault: str) -> None:
    module = project.root / project.cfg["paths"]["custom_metrics_module"]
    body = "raise RuntimeError('metric failed on purpose')" if fault == "raises an exception" else "return float('nan')"
    module.write_text(module.read_text(encoding="utf-8") + "\n\ndef asymmetric_underprediction_penalty(y_true, y_pred, "
                      f"**kwargs):\n    {body}\n", encoding="utf-8")


@step(cat("an estimator raises an unexpected exception outside the fitting guard"))
def _unexpected(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    from ml_cycle.core.domain import estimators

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("unexpected failure while building an estimator")

    monkeypatch.setattr(estimators, "make_estimator", boom)


@step(cat("run {alias:string} has stage {done:string} completed and stage {failed:string} failed"))
def _completed_and_failed(project: Project, alias: str, done: str, failed: str) -> None:
    assert s(done) == "validate"
    project.new_run(s(alias), "validate")

    def fail(manifest: dict[str, Any]) -> None:
        manifest["stages"]["eda"] = {"status": "skipped"}
        manifest["stages"][s(failed)] = {"status": "failed", "errors": ["E-TRN-001"], "warnings": [], "artifacts": []}

    project.edit_manifest(s(alias), fail)


@step(cat("the lock of {alias:string} belongs to a process on this host that no longer exists"))
def _stale_lock(project: Project, alias: str) -> None:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    owner = {"host": socket.gethostname(), "pid": dead.pid, "started_at": datetime.now(UTC).isoformat()}
    project.manifest_file(s(alias)).with_name(f"{project.runs[s(alias)]}.lock").write_text(json.dumps(owner))


# ---------------------------------------------------------------- promotion inputs (no training run)
@step(cat("the baseline selection score is {base:number} and the top candidate selection score is {cand:number}"))
def _scores(project: Project, base: str, cand: str) -> None:
    project.case = {"baseline": [float(base)] * 5, "candidates": {"lightgbm_reg": [float(cand)] * 5}}


@step(cat("candidates {a:string} and {b:string} have the same rmse and mae to 6 decimals"))
@step(cat("candidates {a:string} and {b:string} have the same rmse to 6 decimals"))
def _tied(project: Project, a: str, b: str) -> None:
    project.case = {"baseline": [20.0] * 5, "candidates": {s(a): [9.5] * 5, s(b): [9.5000001] * 5},
                    "mae": {s(a): 7.0, s(b): 7.0}}


@step(cat("{name:string} has the lower mae"))
def _lower_mae(project: Project, name: str) -> None:
    project.case["mae"][s(name)] -= 0.5


@step(cat("the top candidate beats the baseline by {pct:number} but its fold scores have a standard deviation larger "
          "than the difference"))
def _noisy(project: Project, pct: str) -> None:
    lift = float(pct.rstrip("%")) / 100
    mean = 10.0 * (1 - lift)
    project.case = {"baseline": [10.0] * 5, "candidates": {"lightgbm_reg": [mean - 2, mean + 2, mean - 1, mean + 1, mean]}}


@step(cat("champion promotion is decided"))
def _decide(project: Project) -> None:
    from ml_cycle.core.domain.estimators import ModelFactory, load_registry
    from ml_cycle.core.domain.metrics import metric_suite
    from ml_cycle.shared.config.loader import GENERATED
    from ml_cycle.shared.errors import Notices

    cfg = copy.deepcopy(project.cfg)
    notices = Notices()
    suite = metric_suite(cfg, GENERATED, None)
    trainer = train_use_case.Trainer(cfg, ModelFactory(cfg, load_registry(GENERATED), 42), suite, notices, None,
                                     lambda *_: None)
    primary, tie = cfg["modeling"]["primary_metric"], cfg["modeling"].get("tie_breaker_metric")
    worst = -1e9 if suite.greater_is_better[primary] else 1e9

    def scores(name: str, role: str, values: list[float], mae: float | None = None) -> Any:
        folds = {primary: list(values)}
        if tie and tie != primary:
            folds[tie] = [mae if mae is not None else 0.0] * len(values)
        return train_use_case.ModelScores(name, role, {}, folds=folds)

    case = project.case
    candidates = [scores(n, "candidate", v, case.get("mae", {}).get(n)) for n, v in case["candidates"].items()]
    order = [c["name"] for c in cfg["modeling"]["candidates"]]
    candidates.sort(key=lambda c: order.index(c.name))
    promotion, ranking = trainer.decide(scores(cfg["modeling"]["baseline"]["name"], "baseline", case["baseline"]),
                                        candidates, scores("naive_reference", "naive", [worst] * 5), True)
    project.decision = {"promotion": promotion, "ranking": ranking, "notices": notices.items}


# ================================================================ train stage: actions
def _seeded_run(project: Project, stage: str, seed: int | None) -> None:
    if seed is not None:
        project.set_key("project.random_state", seed)
    project.run(["--config", str(project.config_path()), "--stage", s(stage)])
    project.__dict__.setdefault("seeded_runs", []).append((int(project.cfg["project"]["random_state"]),
                                                           project.manifest()["run_id"]))


@step(cat("the pipeline runs with stage {stage:string} twice with random_state {seed:int}"))
def _twice_seeded(project: Project, stage: str, seed: str) -> None:
    for _ in range(2):
        _seeded_run(project, stage, int(seed))


@step(cat("the pipeline runs with stage {stage:string} once with random_state {seed:int}"))
def _once_seeded(project: Project, stage: str, seed: str) -> None:
    _seeded_run(project, stage, int(seed))


@step(cat("the pipeline runs with stage {stage:string} twice"))
def _twice(project: Project, stage: str) -> None:
    for _ in range(2):
        _seeded_run(project, stage, None)


# ================================================================ train stage: outcomes
@step(cat("the training log shows {name:string} finished before any candidate started"))
def _baseline_first(project: Project, name: str) -> None:
    events = [e for e in project.latest_events() if e.get("stage") == "train"]
    finished = next(i for i, e in enumerate(events) if e["message"] == "model finished" and e["context"]["model"] == s(name))
    started = [i for i, e in enumerate(events) if e["message"] == "model started" and e["context"]["role"] == "candidate"]
    assert started and finished < min(started), (finished, started)


def _enabled_models(project: Project) -> list[str]:
    return [project.cfg["modeling"]["baseline"]["name"]] + [c["name"] for c in project.cfg["modeling"]["candidates"]
                                                            if c.get("enabled", True)]


@step(cat("the cv metrics contain {n:int} folds for the baseline and every enabled candidate"))
def _n_folds(project: Project, n: str) -> None:
    cv = _cv(project)
    for name in _enabled_models(project):
        assert set(cv.loc[cv["model_name"] == name, "fold"].dropna().astype(int)) == set(range(int(n))), name


@step(cat("every model was scored on the same row indices for each fold"))
def _same_rows(project: Project) -> None:
    result = _result(project)
    held = [set(sp.test_rows) for sp in result.splits]
    assert all(not (a & b) for i, a in enumerate(held) for b in held[i + 1:])
    assert set().union(*held) == set(range(result.rows_used))
    cv = _cv(project)
    counts = cv[cv["fit_status"] == "ok"].groupby("model_name")["fold"].nunique()
    assert (counts == len(result.splits)).all(), counts


@step(cat("the cv metrics contain no rows for {name:string}"))
def _no_rows(project: Project, name: str) -> None:
    assert (_cv(project)["model_name"] != s(name)).all()


@step(cat("{name:string} is not ranked for promotion"))
def _not_ranked(project: Project, name: str) -> None:
    assert s(name) not in _result(project).ranking


@step(cat("the cv metrics show fit_status {status:string} for {name:string}"))
def _fit_status(project: Project, status: str, name: str) -> None:
    rows = _cv(project)[_cv(project)["model_name"] == s(name)]
    assert len(rows) and (rows["fit_status"] == s(status)).all() and rows["value"].isna().all(), rows


@step(cat("the cv metrics contain rows with model_role {role:string} for every fold"))
def _role_rows(project: Project, role: str) -> None:
    cv = _cv(project)
    folds = set(cv.loc[cv["model_role"] == s(role), "fold"].dropna().astype(int))
    assert folds == {sp.label for sp in _result(project).splits}, folds


@step(cat("the cv metrics still report the per-fold selection scores"))
def _per_fold(project: Project) -> None:
    cv = _cv(project)
    primary = project.cfg["modeling"]["primary_metric"]
    rows = cv[(cv["model_role"] == "baseline") & (cv["metric"] == primary)]
    assert (rows["split"] == "cv_fold").all() and rows["value"].notna().all() and len(rows) == len(_result(project).splits)


def _fitted_names(project: Project) -> list[str]:
    return list(_result(project).feature_names)


@step(cat("the fitted feature names (?P<verb>include|do not include) ({one:string}|{many:list})"))
def _feature_names(project: Project, verb: str, one: str | None = None, many: str | None = None) -> None:
    expected = [s(one)] if one else lit(many)
    names = _fitted_names(project)
    for name in expected:
        assert (name in names) == (verb == "include"), (name, names)


@step(cat("the fitted feature names contain no column derived from {cols:list}"))
def _no_derived_from(project: Project, cols: str) -> None:
    names = _fitted_names(project)
    for col in lit(cols):
        assert not [n for n in names if n == col or n.startswith(f"{col}__")], (col, names)


@step(cat("the variable {name:string} is excluded from X"))
def _excluded(project: Project, name: str) -> None:
    names = _fitted_names(project)
    assert not [n for n in names if n == s(name) or n.startswith(f"{s(name)}__")], names


@step(cat("an Optuna study ran for {a:string} and {b:string} only"))
def _studies(project: Project, a: str, b: str) -> None:
    assert sorted(st.candidate for st in _result(project).studies) == sorted([s(a), s(b)])


@step(cat("each study used a TPESampler seeded with {seed:int}"))
def _sampler(project: Project, seed: str) -> None:
    assert all(st.sampler == "TPESampler" and st.seed == int(seed) for st in _result(project).studies)


@step(cat("the training report lists the best parameters of each study"))
def _report_best(project: Project) -> None:
    report = _training_report(project)
    for st in _result(project).studies:
        assert st.best_params and all(key.replace("_", "\\_") in report for key in st.best_params), st


@step(cat("the best trial found so far is used"))
def _best_used(project: Project) -> None:
    cv = _cv(project)
    for st in _result(project).studies:
        assert st.stop_reason == "timeout" and st.best_params, st
        params = json.loads(cv.loc[cv["model_name"] == st.candidate, "params_json"].iloc[0])
        assert {k: params[k] for k in st.best_params} == st.best_params


@step(cat("the {base:string} estimator inside {ensemble:string} uses the best parameters of the {study:string} study"))
def _ensemble_tuned(project: Project, base: str, ensemble: str, study: str) -> None:
    best = next(st for st in _result(project).studies if st.candidate == s(study)).best_params
    cv = _cv(project)
    params = json.loads(cv.loc[cv["model_name"] == s(ensemble), "params_json"].iloc[0])[s(base)]
    assert {k: params[k] for k in best} == best, (params, best)


@step(cat("the promotion decision in the run manifest uses CV scores only"))
def _cv_only(project: Project) -> None:
    promotion, cv = project.manifest()["promotion"], _cv(project)
    primary = promotion["primary_metric"]
    mean = cv[(cv["metric"] == primary) & (cv["split"] == "cv_fold")].groupby("model_name")["value"].mean()
    assert promotion["baseline_score"] == pytest.approx(mean[project.cfg["modeling"]["baseline"]["name"]])
    assert promotion["candidate_score"] == pytest.approx(mean[promotion["top_candidate"]])


@step(cat("the test partition file is written but never opened for reading"))
@step(cat("the test partition file is never opened for reading"))
def _test_unread(project: Project) -> None:
    (test,) = [a for a in project.manifest()["stages"]["validate"]["artifacts"] if a["kind"] == "test_split"]
    path = str(Path(test["path"]).resolve())
    assert Path(path).is_file() and path not in project.reads, [r for r in project.reads if "test" in r]


@step(cat("the models_dir contains bundles with roles {roles:string}"))
def _roles(project: Project, roles: str) -> None:
    bundles = _train_artifacts(project, "model_bundle")
    # The roles column lists role kinds: save_all_candidates may persist several "candidate" bundles.
    assert {a["role"] for a in bundles} == {r.strip() for r in s(roles).split(",")}, bundles
    assert sum(a["role"] in ("champion", "baseline_champion") for a in bundles) == 1, bundles
    assert all(Path(a["path"]).is_file() for a in bundles)


@step(cat("the champion is the (?P<who>candidate|baseline)"))
def _champion_is(project: Project, who: str) -> None:
    if project.decision is not None:
        promotion = project.decision["promotion"]
    elif project.exit_codes:
        promotion = project.manifest()["promotion"]
    else:  # setup before a run: make the decision certain
        if who == "candidate":
            project.cfg["modeling"]["baseline"]["params"]["alpha"] = 1e9  # predicts ~the mean: every candidate wins
        else:
            project.set_key("modeling.min_baseline_lift_pct", 1e6)
        return
    baseline = project.cfg["modeling"]["baseline"]["name"]
    assert (promotion["champion"] == baseline) == (who == "baseline"), promotion


@step(cat("the lift is ({value:number}|undefined)"))
def _lift(project: Project, value: str | None = None) -> None:
    lift = project.decision["promotion"]["lift_pct"]
    assert lift is None if value is None else lift == pytest.approx(float(value), abs=1e-9), lift


@step(cat("{name:string} is the top-ranked candidate"))
def _top_ranked(project: Project, name: str) -> None:
    assert project.decision["ranking"][0] == s(name), project.decision["ranking"]


@step(cat("the training report states the baseline score, top candidate score, lift and threshold"))
def _report_decision(project: Project) -> None:
    report, p = _training_report(project), project.manifest()["promotion"]
    for label in ("Baseline score", "Top candidate score", "Lift", "Threshold"):
        assert f"| {label}" in report, label
    assert f"{p['baseline_score']:.4f}" in report and f"{p['candidate_score']:.4f}" in report
    assert f"{p['min_baseline_lift_pct']:.1f}%" in report


@step(cat("the run manifest promotion block validates against the run manifest schema"))
def _promotion_schema(project: Project) -> None:
    from jsonschema import Draft202012Validator

    schema = json.loads((ROOT / "specs/data/schemas/run_manifest.schema.json").read_text(encoding="utf-8"))
    errors = list(Draft202012Validator(schema).iter_errors(project.manifest()))
    assert not errors, [e.message for e in errors]


@step(cat("the run manifest promotion block records the naive score"))
def _naive_score(project: Project) -> None:
    cv, p = _cv(project), project.manifest()["promotion"]
    rows = cv[(cv["model_role"] == "naive") & (cv["metric"] == p["primary_metric"])]
    assert p["naive_score"] == pytest.approx(rows["value"].mean())


@step(cat("the (?P<which>EDA|training|evaluation) report contains a Leakage Audit Warning block"))
def _leakage_block(project: Project, which: str) -> None:
    report = {"training": _training_report, "EDA": _eda_report, "evaluation": _eval_report}[which](project)
    assert "## Leakage Audit Warning" in report


@step(cat("the exclusion is listed in the Leakage Audit Warning of the training report"))
def _exclusion_listed(project: Project) -> None:
    section = _training_report(project).split("## Leakage Audit Warning", 1)[1].split("## Run Notices")[0]
    assert "I-LEAK-001" in section and "inspection\\_score" in section, section


@step(cat("the training report states that no HITL overrides were applied"))
def _no_hitl_report(project: Project) -> None:
    assert "No HITL overrides were applied." in _training_report(project)


@step(cat("the manifest of {alias:string} has no hitl block"))
def _no_hitl(project: Project, alias: str) -> None:
    assert project.manifest_of(s(alias))["hitl"] is None


@step(cat("every persisted bundle's pipeline was fitted on exactly the Train+Val rows"))
def _refit_rows(project: Project) -> None:
    train_val = _partition(project, "train")
    temps = pd.to_numeric(train_val["sensor_temp_c"]).dropna().to_numpy()
    for bundle in _bundles(project):
        pipeline = bundle["pipeline"]
        edges = pipeline.named_steps["derive"].state_["temp_bin"]["edges"]
        assert edges == pytest.approx(np.unique(np.quantile(temps, np.linspace(0, 1, 6))).tolist())
        imputer = pipeline.named_steps["preprocess"].fitted("sensor_temp_c").named_steps["impute"]
        assert imputer.statistics_[0] == pytest.approx(np.median(temps))


@step(cat("the error message names the metric and the fold"))
def _names_metric_fold(project: Project) -> None:
    primary = project.cfg["modeling"]["primary_metric"]
    assert any(primary in m and "fold" in m for m in _messages(project, "ERROR")), _messages(project, "ERROR")


@step(cat("the daily log contains the traceback"))
def _log_traceback(project: Project) -> None:
    assert any("Traceback" in str(e["context"].get("traceback", "")) for e in project.latest_events())


@step(cat("the console output contains no traceback"))
def _console_clean(project: Project, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture) -> None:
    captured = capsys.readouterr()
    assert "Traceback" not in captured.out + captured.err and "Traceback" not in caplog.text


@step(cat("no artifact of {alias:string} is modified"))
def _unmodified(project: Project, alias: str) -> None:
    before = project.artifact_hashes[s(alias)]
    assert {p: _sha(Path(p)) for p in before} == before


# ---------------------------------------------------------------- derived features and plugins
def _derive(project: Project) -> Any:
    return _result(project).persisted[0].pipeline.named_steps["derive"]


@step(cat("the value of {name:string} for that row before imputation is ({value:number}|missing)"))
def _derived_value(project: Project, name: str, value: str | None = None) -> None:
    row = _rows_of(project.snapshot(), project.edited_ids)
    got = _derive(project).compute(row).frame[s(name)].iloc[0]
    assert pd.isna(got) if value is None else got == pytest.approx(float(value)), got


def _train_rows(project: Project) -> pd.DataFrame:
    return _partition(project, "train")


@step(cat("the fitted (?P<state>bin edges|group means|plugin group means) of {name:string} equals the value computed on "
          "the train partition only"))
def _fitted_state(project: Project, state: str, name: str) -> None:
    (split,) = _result(project).splits
    derive = split.preprocessor.named_steps["derive"]
    train = _train_rows(project)
    temp = pd.to_numeric(train["sensor_temp_c"])
    spec = next(d for d in project.cfg["feature_engineering"]["derived_features"] if d["name"] == s(name))
    if state == "bin edges":
        n_bins = spec["params"]["n_bins"]
        assert derive.state_[s(name)]["edges"] == pytest.approx(np.unique(np.quantile(temp.dropna(), np.linspace(0, 1, n_bins + 1))).tolist())
        return
    group = train[spec["inputs"][1]].astype(str)
    stats = temp.groupby(group).agg(["mean", "count"])
    expected = stats.loc[stats["count"] >= spec["params"].get("min_count", 1), "mean"].to_dict()
    got = derive.state_[s(name)]["means"] if state == "group means" else derive.state_[s(name)].group_means_
    assert {str(k): v for k, v in got.items()} == pytest.approx(expected)


@step(cat("for every fold the fitted bin edges of {name:string} equal those computed on that fold's training rows"))
def _fold_edges(project: Project, name: str) -> None:
    train = _train_rows(project)
    for split in _result(project).splits:
        temp = pd.to_numeric(train.loc[split.train_rows, "sensor_temp_c"]).dropna()
        edges = split.preprocessor.named_steps["derive"].state_[s(name)]["edges"]
        assert edges == pytest.approx(np.unique(np.quantile(temp, np.linspace(0, 1, 6))).tolist()), split.label


@step(cat("for every fold the fitted imputer median equals the median of that fold's training rows"))
def _fold_medians(project: Project) -> None:
    train = _train_rows(project)
    for split in _result(project).splits:
        imputer = split.preprocessor.named_steps["preprocess"].fitted("sensor_temp_c").named_steps["impute"]
        assert imputer.statistics_[0] == pytest.approx(pd.to_numeric(train.loc[split.train_rows, "sensor_temp_c"]).median())


@step(cat("the fitted (?P<component>imputer|scaler|encoder) parameter for {name:string} equals {statistic:string} computed on "
          "the train partition only"))
def _fitted_component(project: Project, component: str, name: str, statistic: str) -> None:
    (split,) = _result(project).splits
    fitted = split.preprocessor.named_steps["preprocess"].fitted(s(name))
    column = _train_rows(project)[s(name)]
    if component == "imputer":
        assert fitted.named_steps["impute"].statistics_[0] == pytest.approx(pd.to_numeric(column).median())
    elif component == "scaler":
        x = pd.to_numeric(column)
        scaler = fitted.named_steps["scale"]
        assert scaler.center_[0] == pytest.approx(x.median())
        assert scaler.scale_[0] == pytest.approx(x.quantile(0.75) - x.quantile(0.25))
    else:
        categories = set(fitted.named_steps["encode"].categories_[0])
        assert categories == set(column.dropna().astype(str)), categories


def _plugin_calls(project: Project, call: str) -> list[dict[str, Any]]:
    calls = [c for c in project.plugin_calls if c["call"] == s(call)]
    assert calls, f"no call to {s(call)} recorded"
    return calls


def _training_row_sets(project: Project) -> list[set[int]]:
    result = _result(project)
    return [set(sp.train_rows) for sp in result.splits] + [set(range(result.rows_used))]


@step(cat("every call to {call:string} received only training rows and y None"))
def _fit_rows(project: Project, call: str) -> None:
    allowed = _training_row_sets(project)
    for c in _plugin_calls(project, call):
        assert c["y"] is None and set(c["index"]) in allowed, (len(c["index"]), c["y"] is None)


@step(cat("every call to {call:string} received the target of exactly its training rows"))
def _fit_target(project: Project, call: str) -> None:
    train = _train_rows(project)
    allowed = _training_row_sets(project)
    for c in _plugin_calls(project, call):
        assert set(c["index"]) in allowed
        assert c["y"] == pytest.approx(train.loc[c["index"], "target_yield"].astype(float).tolist())


@step(cat("no call to {call:string} received a target column"))
def _no_target(project: Project, call: str) -> None:
    target = next(v["name"] for v in project.cfg["variables"] if v["dependency"] == "dependent")
    assert all(target not in c["columns"] for c in _plugin_calls(project, call))


@step(cat("the derived feature values of both runs are identical"))
def _derived_identical(project: Project) -> None:
    first, second = project.training_results[-2:]
    rows = project.snapshot()
    a = first.persisted[0].pipeline.named_steps["derive"].compute(rows).frame
    b = second.persisted[0].pipeline.named_steps["derive"].compute(rows).frame
    pd.testing.assert_frame_equal(a, b)


@step(cat("the bundle input_schema lists only declared raw columns"))
def _raw_columns_only(project: Project) -> None:
    declared = {v["name"] for v in project.cfg["variables"]}
    for bundle in _bundles(project):
        names = [e["name"] for e in bundle["input_schema"]]
        assert names and set(names) <= declared, names


# ---------------------------------------------------------------- bundles
@step(cat("every bundle deserializes into a dictionary with keys {keys:list}"))
def _bundle_keys(project: Project, keys: str) -> None:
    for bundle in _bundles(project):
        assert sorted(bundle) == sorted(lit(keys))


@step(cat("metadata contains run_id, model_name, role, timestamp, config_snapshot, dataset_sha256, target, library_versions "
          "and metrics"))
def _metadata(project: Project) -> None:
    keys = {"run_id", "model_name", "role", "timestamp", "config_snapshot", "dataset_sha256", "target",
            "library_versions", "metrics"}
    for bundle in _bundles(project):
        assert keys <= set(bundle["metadata"]), set(bundle["metadata"])


def _schema_entry(project: Project, name: str) -> dict[str, Any]:
    return next(e for e in _bundles(project)[0]["input_schema"] if e["name"] == name)


@step(cat("input_schema lists {name:string} with min_value {lo:number}, max_value {hi:number} and out_of_range_action {action:string}"))
def _schema_range(project: Project, name: str, lo: str, hi: str, action: str) -> None:
    entry = _schema_entry(project, s(name))
    assert (entry["min_value"], entry["max_value"], entry["out_of_range_action"]) == (float(lo), float(hi), s(action))


@step(cat("input_schema lists {name:string} with categories {cats:list}"))
def _schema_categories(project: Project, name: str, cats: str) -> None:
    assert _schema_entry(project, s(name))["categories"] == lit(cats)


@step(cat("every {ext:string} in models_dir has a {sidecar:string} sidecar"))
def _sidecars(project: Project, ext: str, sidecar: str) -> None:
    models = project.root / project.cfg["paths"]["models_dir"]
    bundles = list(models.glob(f"*{s(ext)}"))
    assert bundles and all(b.with_name(b.name.removesuffix(s(ext)) + s(sidecar)).is_file() for b in bundles)


@step(cat("the sidecar contains the SHA-256 of the bundle bytes"))
def _sidecar_hash(project: Project) -> None:
    for b in (project.root / project.cfg["paths"]["models_dir"]).glob("*.pkl"):
        assert b.with_name(b.name + ".sha256").read_text(encoding="ascii") == _sha(b) + "\n"


# ---------------------------------------------------------------- partitions
def _parts(project: Project, run_id: str | None = None) -> dict[str, pd.DataFrame]:
    run_id = run_id or project.manifest()["run_id"]
    temp = project.root / project.cfg["paths"]["temp_parquet_dir"]
    return {name: pd.read_parquet(temp / f"{run_id}-{name}.parquet") for name in ("train", "val", "test")
            if (temp / f"{run_id}-{name}.parquet").is_file()}


@step(cat("the train, validation and test partitions share no {col:string}"))
def _disjoint(project: Project, col: str) -> None:
    sets = [set(f[s(col)]) for f in _parts(project).values()]
    assert all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:])


@step(cat("the union of the partitions equals the validated snapshot"))
def _union(project: Project) -> None:
    ids = [i for f in _parts(project).values() for i in f["record_id"]]
    assert sorted(ids) == sorted(project.snapshot()["record_id"])


def _unit_count(frame: pd.DataFrame, unit: str) -> int:
    return frame["entity_group_id"].nunique() if unit == "groups" else len(frame)


@step(cat("the test partition holds {pct:number} of the (?P<unit>rows|groups) within 1 (row|group)"))
def _test_share(project: Project, pct: str, unit: str) -> None:
    parts = _parts(project)
    total = sum(_unit_count(f, unit) for f in parts.values())
    assert abs(_unit_count(parts["test"], unit) - total * float(pct.rstrip("%")) / 100) <= 1


@step(cat("the validation partition holds {pct:number} of the remaining (?P<unit>rows|groups) within 1 (row|group)"))
def _val_share(project: Project, pct: str, unit: str) -> None:
    parts = _parts(project)
    remaining = _unit_count(parts["train"], unit) + _unit_count(parts["val"], unit)
    assert abs(_unit_count(parts["val"], unit) - remaining * float(pct.rstrip("%")) / 100) <= 1


@step(cat("no {col:string} value appears in more than one partition"))
def _group_once(project: Project, col: str) -> None:
    sets = [set(f[s(col)]) for f in _parts(project).values()]
    assert all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:])


@step(cat("no {col:string} value appears in more than one {fold:string}"))
def _group_one_fold(project: Project, col: str, fold: str) -> None:
    train = _parts(project)["train"]
    assert (train.groupby(s(col))[s(fold)].nunique() == 1).all()


@step(cat("every {col:string} in the train partition is earlier than every {col2:string} in the test partition"))
def _earlier(project: Project, col: str, col2: str) -> None:
    parts = _parts(project)
    assert parts["train"][s(col)].max() < parts["test"][s(col2)].min()


@step(cat("rows sharing an {col:string} are in the same partition"))
def _same_partition(project: Project, col: str) -> None:
    labelled = pd.concat([f.assign(_p=name) for name, f in _parts(project).items()])
    assert (labelled.groupby(s(col))["_p"].nunique() == 1).all()


@step(cat("the share of each target decile in the test partition is within {pp:int} percentage points of the full dataset"))
def _decile_share(project: Project, pp: str) -> None:
    snap, test = project.snapshot(), _parts(project)["test"]
    edges = np.quantile(snap["target_yield"], np.linspace(0, 1, 11))
    full = pd.cut(snap["target_yield"], edges, include_lowest=True).value_counts(normalize=True).sort_index()
    held = pd.cut(test["target_yield"], edges, include_lowest=True).value_counts(normalize=True).sort_index()
    assert ((held - full).abs() * 100 <= int(pp)).all(), (held - full)


@step(cat("no validation partition file is written"))
def _no_val(project: Project) -> None:
    assert "val" not in _parts(project)


@step(cat("the train partition has a {col:string} column with values {lo:int} to {hi:int}"))
def _fold_column(project: Project, col: str, lo: str, hi: str) -> None:
    assert sorted(_parts(project)["train"][s(col)].unique()) == list(range(int(lo), int(hi) + 1))


@step(cat("both are Parquet files with Snappy compression"))
def _snappy(project: Project) -> None:
    import pyarrow.parquet as pq

    run_id = project.manifest()["run_id"]
    for name in ("train", "test"):
        meta = pq.ParquetFile(project.root / project.cfg["paths"]["temp_parquet_dir"] / f"{run_id}-{name}.parquet").metadata
        assert all(meta.row_group(0).column(i).compression == "SNAPPY" for i in range(meta.num_columns))


def _assignment(project: Project, run_id: str) -> dict[str, str]:
    return {rid: name for name, f in _parts(project, run_id).items() for rid in f["record_id"]}


@step(cat("both runs with random_state {seed:int} have identical partition assignments"))
def _same_assignment(project: Project, seed: str) -> None:
    ids = [r for sd, r in project.seeded_runs if sd == int(seed)]
    assert len(ids) == 2 and _assignment(project, ids[0]) == _assignment(project, ids[1])


@step(cat("the run with random_state {seed:int} has different partition assignments"))
def _different_assignment(project: Project, seed: str) -> None:
    other = next(r for sd, r in project.seeded_runs if sd == int(seed))
    reference = next(r for sd, r in project.seeded_runs if sd != int(seed))
    assert _assignment(project, other) != _assignment(project, reference)


# ================================================================ cross-cutting fixtures
@pytest.fixture(autouse=True)
def _block_network(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    project.connections = []

    def refuse(self: socket.socket, address: Any) -> None:
        project.connections.append(address)
        raise OSError("network access is not allowed in acceptance tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)


# ================================================================ eda stage
def _held_ids(project: Project) -> set[Any]:
    """record_ids of the Test partition, from a validate run of a twin (partitions depend only on the target)."""
    twin = Project(project.tmp / f"twin-{len(list(project.tmp.glob('twin*')))}")
    twin.cfg, twin.frame = copy.deepcopy(project.cfg), project.data().copy()
    if (project.root / "plugins").is_dir():
        shutil.copytree(project.root / "plugins", twin.root / "plugins")
    assert twin.run(["--config", str(twin.config_path()), "--stage", "validate"]) == 0
    (test_path,) = (twin.root / twin.cfg["paths"]["temp_parquet_dir"]).glob("*-test.parquet")
    return set(pd.read_parquet(test_path)["record_id"])


def _eda_artifacts(project: Project, kind: str, manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    manifest = manifest or project.manifest()
    return [a for a in manifest["stages"]["eda"]["artifacts"] if a["kind"] == kind]


def _eda_report(project: Project) -> str:
    (artifact,) = _eda_artifacts(project, "eda_report")
    return Path(artifact["path"]).read_text(encoding="utf-8")


def _eda_section(project: Project, heading: str) -> str:
    return _eda_report(project).split(heading, 1)[1].split("\n## ", 1)[0]


def _eda_summary(project: Project) -> pd.DataFrame:
    (artifact,) = _eda_artifacts(project, "eda_summary")
    return pd.read_parquet(artifact["path"])


def _summary_row(project: Project, name: str) -> pd.Series:
    summary = _eda_summary(project)
    rows = summary[summary["variable"] == name]
    assert len(rows) == 1, (name, list(summary["variable"]))
    return rows.iloc[0]


def _analysed(project: Project) -> pd.DataFrame:
    """The rows EDA analysed, in the order the stage concatenates them."""
    artifacts = project.manifest()["stages"]["validate"]["artifacts"]
    kinds = ["train_split", "val_split"] + (["test_split"] if project.cfg["analytic_eda"].get("include_test_rows") else [])
    frames = [pd.read_parquet(a["path"]).drop(columns=["_cv_fold"], errors="ignore")
              for kind in kinds for a in artifacts if a["kind"] == kind]
    return pd.concat(frames, ignore_index=True)


def _chart_events(project: Project, events: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    return [e for e in (events if events is not None else project.latest_events())
            if e.get("message") == "chart rendered"]


def _declared_charts(project: Project) -> list[dict[str, Any]]:
    combos = project.cfg["visual_eda"]["combinations"]
    return [c for section in ("univariate", "bivariate", "multivariate") for c in combos.get(section) or []]


def _add_chart(project: Project, section: str, chart: dict[str, Any]) -> None:
    project.cfg["visual_eda"]["combinations"].setdefault(section, []).append(chart)


@step(cat("a univariate chart {plot:string} for {name:string}"))
def _univariate_chart(project: Project, plot: str, name: str) -> None:
    _add_chart(project, "univariate", {"variables": [s(name)], "plot_type": s(plot)})


@step(cat("a bivariate chart {plot:string} with x {x:string} and y {y:string}"))
def _bivariate_chart(project: Project, plot: str, x: str, y: str) -> None:
    _add_chart(project, "bivariate", {"x": s(x), "y": s(y), "plot_type": s(plot)})


@step(cat("the column {col:string} has only {n:int} non-missing values"))
def _only_present(project: Project, col: str, n: str) -> None:
    frame = project.data()
    frame[s(col)] = frame[s(col)].astype(object)
    frame.loc[int(n):, s(col)] = ""


# Column designs for 'a value is flagged only by': (base values, special value) chosen so that, on the
# Train+Val rows, exactly the named methods flag the special value (the outcome steps check this again).
def _heavy(n: int) -> np.ndarray:
    """A tight core plus a wide uniform 10%: MAD is small while σ and the tail percentiles are wide."""
    from scipy import stats

    core = 50 + stats.norm.ppf((np.arange(n - n // 10) + 0.5) / (n - n // 10))
    return np.concatenate([core, np.linspace(20, 80, n // 10)])


def _normal(n: int) -> np.ndarray:
    from scipy import stats

    return 50 + 5 * stats.norm.ppf((np.arange(n) + 0.5) / n)


_OUTLIER_DESIGNS = {
    frozenset({"modified_z_score"}): (_heavy, 55.0),
    frozenset({"modified_z_score", "tail_percentile"}): (_heavy, 65.0),
    frozenset({"mean_std_z_score", "tail_percentile"}): (_normal, 66.0),
    frozenset({"modified_z_score", "mean_std_z_score", "tail_percentile"}): (_normal, 75.0),
}


@step(cat("a value of {col:string} is flagged only by {methods:string}"))
def _flagged_only_by(project: Project, col: str, methods: str) -> None:
    wanted = frozenset(m.strip() for m in re.split(r",|\band\b", s(methods)) if m.strip())
    design, special = _OUTLIER_DESIGNS[wanted]
    frame = project.data()
    values = design(len(frame))
    np.random.default_rng(1).shuffle(values)
    held = _held_ids(project)
    row = next(i for i in frame.index[10:] if frame.loc[i, "record_id"] not in held)
    values[row] = special
    frame[s(col)] = values
    project.special = {"col": s(col), "record_id": frame.loc[row, "record_id"], "methods": wanted}


def _special_scores(project: Project) -> tuple[float, bool]:
    from ml_cycle.core.domain import eda as eda_domain

    analysed, special = _analysed(project), project.special
    x = analysed[special["col"]].to_numpy(dtype=float)
    (pos,) = np.flatnonzero((analysed["record_id"] == special["record_id"]).to_numpy())
    outlier_cfg = project.cfg["analytic_eda"]["outlier_detection"]
    indicators = {m: bool(f[pos]) for m, f in eda_domain.method_indicators(x, outlier_cfg).items()}
    assert {m for m, on in indicators.items() if on} == special["methods"], indicators
    flagged = eda_domain.composite_outliers(x, outlier_cfg)
    assert int(_summary_row(project, special["col"])["n_outliers_composite"]) == int(flagged.sum())
    return float(eda_domain.composite_scores(x, outlier_cfg)[pos]), bool(flagged[pos])


@step(cat("its composite score is {score:number}"))
def _composite_score(project: Project, score: str) -> None:
    assert _special_scores(project)[0] == pytest.approx(float(score))


@step(cat("it is (?P<flag>flagged|not flagged) as a composite outlier with cutoff {cutoff:number}"))
def _flagged(project: Project, flag: str, cutoff: str) -> None:
    assert project.cfg["analytic_eda"]["outlier_detection"]["combined_score_cutoff"] == pytest.approx(float(cutoff))
    assert _special_scores(project)[1] == (flag == "flagged")


@step(cat("the target {col:string} has skewness {skew:number} and all values are (?P<sign>strictly positive|including zero)"))
@step(cat("the target {col:string} has skewness {skew:number}"))
def _skewed_target(project: Project, col: str, skew: str, sign: str = "strictly positive") -> None:
    from scipy import stats

    frame = project.data()
    shape = (2 / float(skew)) ** 2  # the skewness of a gamma distribution is 2 / sqrt(shape)
    values = 100 * stats.gamma.ppf((np.arange(len(frame)) + 0.5) / len(frame), shape)
    if sign == "including zero":
        values[np.argsort(values)[: len(values) // 20]] = 0.0  # the smallest 5% become 0
    np.random.default_rng(2).shuffle(values)
    frame[s(col)] = values


@step(cat("the test partition contains the value {value:number} for {col:string} which is an outlier relative to the training rows"))
def _test_outlier(project: Project, value: str, col: str) -> None:
    frame = project.data()
    held = _held_ids(project)
    row = next(i for i in frame.index if frame.loc[i, "record_id"] in held)
    frame[s(col)] = frame[s(col)].astype(object)
    frame.loc[row, s(col)] = float(value)
    project.special = {"col": s(col), "record_id": frame.loc[row, "record_id"], "value": float(value)}


# ---------------------------------------------------------------- eda outcomes
def _matches(actual: Any, expected: Any) -> bool:
    if expected is None:
        return actual is None or (not isinstance(actual, (list, np.ndarray)) and pd.isna(actual))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return actual is not None and not pd.isna(actual) and float(actual) == pytest.approx(float(expected))
    return bool(actual == expected)


@step(cat("the EDA summary row for {name:string} has vif above {limit:number}"))
def _vif_above(project: Project, name: str, limit: str) -> None:
    assert _summary_row(project, s(name))["vif"] > float(limit)


@step(cat("the EDA summary row for {name:string} lists {partner:string} in high_corr_partners"))
def _partner(project: Project, name: str, partner: str) -> None:
    assert s(partner) in list(_summary_row(project, s(name))["high_corr_partners"])


@step(cat("the EDA summary row for {name:string} has {col:string} {value:value}"))
def _summary_value(project: Project, name: str, col: str, value: str) -> None:
    actual = _summary_row(project, s(name))[s(col)]
    assert _matches(actual, lit(value)), (s(name), s(col), actual)


@step(cat("the EDA summary has a row for {name:string}"))
def _summary_has(project: Project, name: str) -> None:
    _summary_row(project, s(name))


@step(cat("the EDA summary n_rows equals the number of (?P<which>Train+Val|validated) rows"))
def _summary_rows(project: Project, which: str) -> None:
    expected = len(project.snapshot()) if which == "validated" else len(_analysed(project))
    if which != "validated":
        assert expected < len(project.snapshot())
    assert set(_eda_summary(project)["n_rows"]) == {expected}


@step(cat("the vif column of the EDA summary is null for every row"))
def _vif_null(project: Project) -> None:
    assert _eda_summary(project)["vif"].isna().all()


@step(cat("the EDA report recommends the target transform {name:string}"))
def _recommends(project: Project, name: str) -> None:
    section = _eda_section(project, "## 5. Target Diagnostics")
    found = re.findall(r"set target\\_transform to ([\w-]+)", section)
    assert found == [s(name)], (found, section)


@step(cat("the EDA report contains no target transform recommendation"))
def _no_recommendation(project: Project) -> None:
    section = _eda_section(project, "## 5. Target Diagnostics")
    assert "Recommendation:" not in section, section
    assert any(w.startswith("Skewness") for w in re.findall(r"\* Warning: (.*)", section)), section  # skewed, no advice


@step(cat("the EDA report Target Diagnostics section contains a zero-inflation warning"))
def _zero_warning(project: Project) -> None:
    assert "Warning: Zero inflation" in _eda_section(project, "## 5. Target Diagnostics")


@step(cat("the EDA report lists every target decile holding less than {pct:number} of rows"))
def _sparse_deciles(project: Project, pct: str) -> None:
    target = next(v["name"] for v in project.cfg["variables"] if v["dependency"] == "dependent")
    values = _analysed(project)[target].dropna().to_numpy(dtype=float)
    edges = np.quantile(values, np.linspace(0, 1, 11))
    shares = 100 * np.bincount(np.searchsorted(edges[1:-1], values, side="right"), minlength=10) / len(values)
    expected = [i + 1 for i, share in enumerate(shares) if share < float(pct.rstrip("%"))]
    assert expected, shares
    section = _eda_section(project, "## 5. Target Diagnostics")
    found = re.search(r"Sparse quantile bins \\\(below [\d.]+% of rows\\\): ([\d, ]+)\.", section)  # SEC-08 escaping
    assert found and [int(b) for b in found.group(1).split(", ")] == expected, (expected, section)


@step(cat("the EDA report shows a {test:string} p-value for the target"))
def _normality(project: Project, test: str) -> None:
    section = _eda_section(project, "## 5. Target Diagnostics")
    assert f"| Normality test | {s(test)} |" in section, section
    assert re.search(r"\| Normality p-value \| \d\.\d{4}(e[+-]\d+)? \|", section), section


@step(cat("the EDA report contains a feature-to-target ranking by Pearson, Spearman and mutual information"))
def _ranking(project: Project) -> None:
    section = _eda_section(project, "## 6. Feature–Target Association")
    assert "| Variable | Pearson | Spearman | Mutual information |" in section
    summary = _eda_summary(project).dropna(subset=["mutual_info_with_target"])
    expected = summary.sort_values("mutual_info_with_target", ascending=False, kind="stable")["variable"].tolist()
    rows = [line.strip("| ").split(" | ")[0].replace("\\", "") for line in section.splitlines() if line.startswith("|")][2:]
    assert rows[: len(expected)] == expected, (rows, expected)


def _contract_columns(path: Path, ids: list[str] = ()) -> list[tuple[str, str, bool]]:
    """(column, type, nullable) rows of a contract's Markdown column table; *each `id` variable* expands to ids."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0].startswith("*each `id`") and cells[2] in ("yes", "no"):
            out += [(name, "id", cells[2] == "yes") for name in ids]
        elif len(cells) >= 3 and cells[0].startswith("`") and cells[2] in ("yes", "no"):
            out += [(name, cells[1], cells[2] == "yes") for name in re.findall(r"`([^`]+)`", cells[0])]
    return out


@step(cat("the file {name:string} conforms to {contract:string}"))
def _conforms(project: Project, name: str, contract: str) -> None:
    run_id = project.manifest()["run_id"]
    frame = pd.read_parquet(project.root / project.cfg["paths"]["temp_parquet_dir"] / s(name).replace("<run_id>", run_id))
    ids = [v["name"] for v in project.cfg["variables"] if v.get("type") == "id"]
    columns = _contract_columns(ROOT / s(contract), ids)
    assert list(frame.columns) == [c for c, _, _ in columns], list(frame.columns)
    for column, kind, nullable in columns:
        series = frame[column]
        if not nullable:
            assert series.notna().all(), column
        present = series.dropna()
        if kind == "int64":
            assert pd.api.types.is_integer_dtype(series.dtype), (column, series.dtype)
        elif kind == "float64":
            assert pd.api.types.is_float_dtype(series.dtype), (column, series.dtype)
        elif kind == "string":
            assert all(isinstance(v, str) for v in present), column
        elif kind == "int16":
            assert series.dtype == "int16", (column, series.dtype)
        elif kind == "bool":
            assert pd.api.types.is_bool_dtype(series.dtype), (column, series.dtype)
        elif kind.startswith("list<"):
            assert all(all(isinstance(i, str) for i in v) for v in present), column
    if "variable" in frame.columns:
        declared = [v["name"] for v in project.cfg["variables"]]
        assert list(frame["variable"])[: len(declared)] == declared


@step(cat("the Leakage Audit Warning of the EDA report mentions the Test rows"))
def _mentions_test(project: Project) -> None:
    section = _eda_report(project).split("## Leakage Audit Warning", 1)[1].split("## Run Notices")[0]
    assert "W-LEAK-002" in section and "Test rows analysed" in section, section


@step(cat("figures_dir contains exactly one figure per declared chart of the run"))
def _one_figure_each(project: Project) -> None:
    run_id = project.manifest()["run_id"]
    figures = sorted(p.name for p in (project.root / project.cfg["paths"]["figures_dir"]).glob(f"{run_id}-*"))
    assert len(figures) == len(_declared_charts(project)) == len(_eda_artifacts(project, "figure")), figures


@step(cat("each figure is embedded in the EDA report through a relative link"))
def _embedded(project: Project) -> None:
    (artifact,) = _eda_artifacts(project, "eda_report")
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", _eda_report(project))
    assert all(not Path(link).is_absolute() and "://" not in link for link in links), links
    targets = {(Path(artifact["path"]).parent / link).resolve() for link in links}
    assert targets == {Path(a["path"]).resolve() for a in _eda_artifacts(project, "figure")}, links


@step(cat("every other declared chart is rendered"))
def _others_rendered(project: Project) -> None:
    skipped = [e for e in project.latest_events() if e.get("code") in ("W-VIS-001", "W-VIS-002")]
    assert len(skipped) == 1 and len(_chart_events(project)) == len(_declared_charts(project)) - 1, skipped


_RENDERINGS = {"a hexbin with a regression line": "hexbin_regression",
               "a boxplot with a subsampled strip layer": "boxplot_subsampled_strip",
               "a hexbin per facet": "hexbin_per_facet"}


@step(cat("the {plot:string} chart is rendered as (?P<how>a hexbin with a regression line|a boxplot with a subsampled strip layer|a hexbin per facet)"))
def _rendered_as(project: Project, plot: str, how: str) -> None:
    events = [e["context"] for e in _chart_events(project) if e["context"]["plot_type"] == s(plot)]
    limit = project.cfg["visual_eda"]["layout"]["max_plot_rows"]
    assert events and all(e["rendering"] == _RENDERINGS[how] and 0 < e["subsample_rows"] <= limit for e in events), events


@step(cat("the subsampled rows used for every fallback chart are identical in both runs"))
def _same_subsamples(project: Project) -> None:
    runs = [run_id for _, run_id in project.seeded_runs]
    assert len(set(runs)) == 2
    events = _chart_events(project, project.events())
    by_run = [{e["context"]["chart"]: e["context"]["subsample_sha256"] for e in events
               if e.get("run_id") == run_id and e["context"]["subsample_sha256"]} for run_id in runs]
    assert by_run[0] and by_run[0] == by_run[1], by_run


@step(cat("every figure is a {fmt:string} file of {w:number} by {h:number} inches"))
def _figure_size(project: Project, fmt: str, w: str, h: str) -> None:
    dpi = float(project.cfg["visual_eda"]["layout"]["dpi"])
    figures = [Path(a["path"]) for a in _eda_artifacts(project, "figure")]
    assert figures
    points = (float(w) * 72, float(h) * 72)
    for path in figures:
        assert path.suffix == f".{s(fmt)}", path
        data = path.read_bytes()
        if s(fmt) == "png":
            from PIL import Image

            with Image.open(path) as image:
                assert image.size == (round(float(w) * dpi), round(float(h) * dpi)), image.size
        elif s(fmt) == "svg":
            size = re.search(rb'<svg[^>]*width="([\d.]+)pt" height="([\d.]+)pt"', data)
            assert size and (float(size.group(1)), float(size.group(2))) == points, path
        else:
            box = re.search(rb"/MediaBox \[ ?0 0 ([\d.]+) ([\d.]+) ?\]", data)
            assert box and (float(box.group(1)), float(box.group(2))) == points, path


@step(cat("every raster figure has {dpi:int} dpi"))
def _figure_dpi(project: Project, dpi: str) -> None:
    from PIL import Image

    for a in _eda_artifacts(project, "figure"):
        if a["path"].endswith(".png"):
            with Image.open(a["path"]) as image:
                assert tuple(round(v) for v in image.info["dpi"]) == (int(dpi), int(dpi)), image.info


@step(cat("the figure is named {name:string}"))
def _figure_named(project: Project, name: str) -> None:
    expected = s(name).replace("<run_id>", project.manifest()["run_id"])
    assert expected in [Path(a["path"]).name for a in _eda_artifacts(project, "figure")]
    project.figure = project.root / project.cfg["paths"]["figures_dir"] / expected


@step(cat("the figure is inside figures_dir"))
def _figure_inside(project: Project) -> None:
    figures_dir = (project.root / project.cfg["paths"]["figures_dir"]).resolve()
    assert project.figure.is_file() and project.figure.resolve().parent == figures_dir


@step(cat("the chart shows {n:int} categories and one {other:string} bar"))
def _capped(project: Project, n: str, other: str) -> None:
    (chart,) = [e["context"] for e in _chart_events(project) if e["context"]["chart"] == "bar_count-region_code"]
    shown = chart["categories"]["variables"]
    assert len(shown) == int(n) + 1 and shown[-1] == s(other) and s(other) not in shown[:-1], shown


_ARTIFACT_DIRS = {"figure": "figures_dir", "eda_report": "reports_dir", "training_report": "reports_dir",
                  "model_bundle": "models_dir"}


@step(cat("every file the run wrote is inside its configured directory"))
def _inside_dirs(project: Project) -> None:
    for stage in project.manifest()["stages"].values():
        for artifact in stage.get("artifacts", []):
            key = _ARTIFACT_DIRS.get(artifact["kind"], "temp_parquet_dir")
            assert Path(artifact["path"]).resolve().parent == (project.root / project.cfg["paths"][key]).resolve(), artifact
    allowed = [(project.root / d).resolve() for d in ("artifacts", "logs", "data", "plugins")]
    for path in project.tmp.rglob("*"):
        if path.is_file() and not path.relative_to(project.tmp).parts[0].startswith("twin"):
            resolved = path.resolve()
            assert resolved == project.config_path().resolve() or any(a in resolved.parents for a in allowed), path


# ---------------------------------------------------------------- winsorization and HITL outcomes
def _champion(project: Project) -> dict[str, Any]:
    import joblib

    (artifact,) = [a for a in _train_artifacts(project, "model_bundle") if a["role"] in ("champion", "baseline_champion")]
    return joblib.load(artifact["path"])


def _winsorizer(project: Project) -> Any:
    return _champion(project)["pipeline"].named_steps["preprocess"].fitted("sensor_temp_c").named_steps["winsorize"]


@step(cat("the fitted winsorizer bounds equal the outlier thresholds computed on the training rows"))
def _winsor_bounds(project: Project) -> None:
    from ml_cycle.core.domain import eda as eda_domain

    low, high = _winsorizer(project).bounds_["sensor_temp_c"]
    x = _analysed(project)["sensor_temp_c"].to_numpy(dtype=float)  # the bundle is refitted on all Train+Val rows
    flagged = eda_domain.composite_outliers(x, project.cfg["analytic_eda"]["outlier_detection"])
    present = np.isfinite(x)
    assert flagged.any() and ((x[present] < low) | (x[present] > high)).tolist() == flagged[present].tolist()


@step(cat("the fitted pipeline clips test values with those bounds"))
def _winsor_clips(project: Project) -> None:
    value = project.special["value"]
    assert value in set(_partition(project, "test")["sensor_temp_c"])
    winsorizer = _winsorizer(project)
    high = winsorizer.bounds_["sensor_temp_c"][1]
    assert high < value
    assert winsorizer.transform(pd.DataFrame({"sensor_temp_c": [value]}))["sensor_temp_c"].iloc[0] == pytest.approx(high)


@step(cat("the fitted pipeline contains a winsorizer"))
def _has_winsorizer(project: Project) -> None:
    assert "Winsorizer" in repr(_champion(project)["pipeline"].named_steps["preprocess"].column_transformer_)


@step(cat("the fitted imputer for {name:string} (?P<kind>uses the median|is a KNN imputer)"))
def _imputer_kind(project: Project, name: str, kind: str) -> None:
    imputer = _champion(project)["pipeline"].named_steps["preprocess"].fitted(s(name)).named_steps["impute"]
    if kind == "is a KNN imputer":
        assert type(imputer).__name__ == "KNNImputer", imputer
    else:
        assert type(imputer).__name__ == "SimpleImputer" and imputer.strategy == "median", imputer


@step(cat("{name:string} is excluded from X"))
def _excluded_short(project: Project, name: str) -> None:
    _excluded(project, name)


@step(cat("no Optuna study ran"))
def _no_study(project: Project) -> None:
    result = _result(project)
    assert not result.tuning_enabled and not result.studies


def _write_hitl(project: Project, text: str) -> None:
    """Write to paths.hitl_overrides; before any run exists, first point that key at hitl_overrides.yaml."""
    if not project.runs and not project.cfg["paths"].get("hitl_overrides"):
        project.set_key("paths.hitl_overrides", "hitl_overrides.yaml")
    path = project.root / (project.cfg["paths"].get("hitl_overrides") or "hitl_overrides.yaml")
    path.write_text(text, encoding="utf-8")
    project.hitl_file = path


@step(cat("the HITL overrides {path:string} are written after the eda stage finished"))
def _hitl_after_eda(project: Project, path: str) -> None:
    assert project.runs and all(project.manifest_of(a)["stages"]["eda"]["status"] == "completed" for a in project.runs)
    _write_hitl(project, (ROOT / s(path)).read_text(encoding="utf-8"))


@step(cat("the HITL overrides {path:string}"))
def _hitl_fixture(project: Project, path: str) -> None:
    _write_hitl(project, (ROOT / s(path)).read_text(encoding="utf-8"))


def _hitl_set(project: Project, key: str, value: Any) -> None:
    """Add one ``a.b[name].c`` key to the scenario's overrides document and rewrite the file."""
    doc = project.__dict__.setdefault("hitl_doc", {})
    node: Any = doc
    parts = key.replace("]", "").split(".")
    for i, part in enumerate(parts):
        if "[" in part:
            field, name = part.split("[")
            items = node.setdefault(field, [])
            item = next((x for x in items if x["name"] == name), None)
            if item is None:
                item = {"name": name}
                items.append(item)
            node = item
        elif i == len(parts) - 1:
            node[part] = value
        else:
            node = node.setdefault(part, {})
    _write_hitl(project, json.dumps(doc))


@step(cat("the HITL overrides set {key:string} to {value:value}"))
def _hitl_value(project: Project, key: str, value: str) -> None:
    _hitl_set(project, s(key), lit(value))


@step(cat("the HITL overrides (?P<what>disable every candidate|exclude every feature from training)"))
def _hitl_bulk(project: Project, what: str) -> None:
    if what == "disable every candidate":
        for c in project.cfg["modeling"]["candidates"]:
            _hitl_set(project, f"modeling.candidates[{c['name']}].enabled", False)
        return
    names = [v["name"] for v in project.cfg["variables"] if v["dependency"] == "independent"]
    names += [d["name"] for d in project.cfg["feature_engineering"].get("derived_features", [])]
    for name in names:
        _hitl_set(project, f"variables[{name}].exclude_from_training", True)


def _hitl_rows(project: Project) -> list[list[str]]:
    section = _training_report(project).split("## 2. HITL Overrides", 1)[1].split("\n## ", 1)[0]
    rows = [[c.strip() for c in line.strip().strip("|").split(" | ")] for line in section.splitlines() if line.startswith("|")]
    return rows[2:]


@step(cat("the training report has an HITL Overrides table with {n:int} rows"))
def _hitl_table(project: Project, n: str) -> None:
    assert len(_hitl_rows(project)) == int(n), _hitl_rows(project)


@step(cat("the row for {key:string} shows before {before:string} and after {after:string}"))
def _hitl_row(project: Project, key: str, before: str, after: str) -> None:
    from ml_cycle.adapters.outbound.reports import escape

    assert [escape(s(key)), escape(s(before)), escape(s(after))] in _hitl_rows(project), _hitl_rows(project)


@step(cat("the manifest of {alias:string} records the overrides SHA-256 and the same {n:int} changes"))
def _hitl_manifest(project: Project, alias: str, n: str) -> None:
    from ml_cycle.adapters.outbound.reports import escape

    hitl = project.manifest_of(s(alias))["hitl"]
    assert hitl["overrides_sha256"] == _sha(project.hitl_file)
    assert len(hitl["applied"]) == int(n)
    assert [escape(c["key"]) for c in hitl["applied"]] == [row[0] for row in _hitl_rows(project)]


@step(cat("{name:string} was trained with base estimators {names:list}"))
def _base_estimators(project: Project, name: str, names: str) -> None:
    cv = _cv(project)
    params = json.loads(cv.loc[cv["model_name"] == s(name), "params_json"].iloc[0])
    bases = sorted(k for k in params if k not in ("meta_estimator", "weights"))  # params_json keys are sorted
    assert bases == sorted(lit(names)), params


@step(cat("the champion is the baseline with role {role:string}"))
def _baseline_champion(project: Project, role: str) -> None:
    promotion = project.manifest()["promotion"]
    assert promotion["champion"] == project.cfg["modeling"]["baseline"]["name"], promotion
    assert [a["role"] for a in _train_artifacts(project, "model_bundle")] == [s(role)]


# ---------------------------------------------------------------- run lifecycle and CLI with eda
@step(cat("the train stage read the train partition listed in the manifest of {alias:string}"))
def _read_listed(project: Project, alias: str) -> None:
    (train,) = [a for a in project.manifest_of(s(alias))["stages"]["validate"]["artifacts"] if a["kind"] == "train_split"]
    assert str(Path(train["path"]).resolve()) in project.reads


@step(cat("every training artifact is prefixed with the run_id of {alias:string}"))
def _prefixed(project: Project, alias: str) -> None:
    manifest = project.manifest_of(s(alias))
    artifacts = manifest["stages"]["train"]["artifacts"]
    assert artifacts and all(Path(a["path"]).name.startswith(manifest["run_id"] + "-") for a in artifacts)


@step(cat("the validate stage completes successfully"))
def _validate_ok(project: Project) -> None:
    assert project.manifest()["stages"]["validate"]["status"] == "completed"


@step(cat("the eda stage generates yyyy-mm-dd-HHMMSS-eda-report.md"))
def _eda_named(project: Project) -> None:
    manifest = project.manifest()
    assert manifest["stages"]["eda"]["status"] == "completed"
    (report,) = _eda_artifacts(project, "eda_report", manifest)
    name = Path(report["path"]).name
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{6}-eda-report\.md", name) and name.startswith(manifest["run_id"])
    assert Path(report["path"]).is_file()


@step(cat("the pipeline halts without entering the train stage"))
def _no_train(project: Project) -> None:
    assert "train" not in project.manifest()["stages"]


# ================================================================ evaluate stage (spec §7, FR-EVL-01…04)
def _unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text)


def _md_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Every Markdown table in the text as (headers, rows), cells unescaped."""
    tables, block = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            block.append(line)
            continue
        if len(block) >= 2:
            cells = [[_unescape(c.strip()) for c in re.split(r"(?<!\\)\|", row.strip()[1:-1])] for row in block]
            tables.append((cells[0], cells[2:]))
        block = []
    return tables


def _eval_artifacts(project: Project, kind: str, manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    manifest = manifest or project.manifest()
    return [a for a in manifest["stages"]["evaluate"]["artifacts"] if a["kind"] == kind]


def _eval_report(project: Project, manifest: dict[str, Any] | None = None) -> str:
    (artifact,) = _eval_artifacts(project, "evaluation_report", manifest)
    return Path(artifact["path"]).read_text(encoding="utf-8")


def _section_of(report: str, heading: str) -> str:
    return report.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]


def _metrics_table(project: Project, manifest: dict[str, Any] | None = None) -> dict[str, dict[str, str]]:
    headers, rows = _md_tables(_section_of(_eval_report(project, manifest), "2. Metrics"))[0]
    return {row[0]: dict(zip(headers, row, strict=True)) for row in rows}


def _residual_frame(project: Project, manifest: dict[str, Any] | None = None) -> pd.DataFrame:
    (artifact,) = _eval_artifacts(project, "test_residuals", manifest)
    return pd.read_parquet(artifact["path"])


def _champion_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["model_role"].isin(["champion", "baseline_champion"])].reset_index(drop=True)


def _champion_bundle(project: Project, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    from ml_cycle.adapters.outbound.bundles import load_bundle

    manifest = manifest or project.manifest()
    (artifact,) = [a for a in manifest["stages"]["train"]["artifacts"]
                   if a["kind"] == "model_bundle" and a["role"] in ("champion", "baseline_champion")]
    return load_bundle(Path(artifact["path"]))[0]


def _suite(project: Project, root: Path | None = None) -> Any:
    from ml_cycle.core.domain.metrics import metric_suite
    from ml_cycle.shared.config.loader import GENERATED, import_module_file

    root = root or project.root
    module = root / project.cfg["paths"]["custom_metrics_module"]
    return metric_suite(project.cfg, GENERATED, import_module_file(module) if module.is_file() else None)


def _cell(value: float) -> str:
    return "n/a" if value != value else f"{value:.4f}"


def _test_weights(project: Project, manifest: dict[str, Any] | None = None) -> np.ndarray | None:
    weight = next((v["name"] for v in project.cfg["variables"] if v["type"] == "sample_weight"), None)
    if weight is None:
        return None
    (test,) = [a for a in (manifest or project.manifest())["stages"]["validate"]["artifacts"] if a["kind"] == "test_split"]
    return pd.read_parquet(test["path"])[weight].to_numpy(dtype=float)


@step(cat("the evaluation report has a metrics table for {first:string} and {second:string}"))
def _metrics_for(project: Project, first: str, second: str) -> None:
    table = _metrics_table(project)
    headers = next(iter(table.values())).keys()
    for role in (s(first), s(second)):
        assert any(h.lower().startswith(role) for h in headers), headers


@step(cat("the table covers the Train, CV and Test partitions for every builtin and custom metric"))
def _metrics_cover(project: Project) -> None:
    table = _metrics_table(project)
    evaluation = project.cfg["evaluation"]
    expected = list(evaluation["builtin_metrics"]) + ["custom:" + m["name"] for m in evaluation["custom_metrics"]]
    assert set(expected) <= set(table), (expected, list(table))
    for row in table.values():
        for model in ("Baseline", "Champion"):
            for partition in ("Train+Val", "CV", "Test"):
                assert re.fullmatch(r"-?\d+\.\d{4}|n/a(\[\^\d+\])?", row[f"{model} {partition}"]), row


def _ci_column(project: Project, manifest: dict[str, Any] | None = None) -> dict[str, str]:
    table = _metrics_table(project, manifest)
    (column,) = [h for h in next(iter(table.values())) if h.endswith(" CI")]
    return {metric: row[column] for metric, row in table.items()} | {"__header__": column}


@step(cat("every Test metric has a {level:number} confidence interval from {n:int} resamples"))
def _every_ci(project: Project, level: str, n: str) -> None:
    cis = _ci_column(project)
    assert cis.pop("__header__") == f"Champion Test {level} CI"
    for metric, cell in cis.items():
        assert re.fullmatch(r"\[-?\d+\.\d{4}, -?\d+\.\d{4}\]", cell), (metric, cell)
    assert f"{int(n):,} resamples" in _section_of(_eval_report(project), "2. Metrics")


@step(cat("the lower bound is not greater than the upper bound"))
def _ci_ordered(project: Project) -> None:
    cis = _ci_column(project)
    cis.pop("__header__")
    for metric, cell in cis.items():
        lower, upper = (float(v) for v in cell.strip("[]").split(", "))
        assert lower <= upper, (metric, cell)


def _recomputed_intervals(project: Project) -> dict[str, str]:
    from ml_cycle.core.domain.evaluation import bootstrap_intervals

    rows = _champion_rows(_residual_frame(project))
    suite = _suite(project)
    p = len(_champion_bundle(project)["metadata"]["feature_names"])
    bootstrap = project.cfg["evaluation"]["bootstrap"]
    found = bootstrap_intervals(suite.names, rows["y_true"].to_numpy(), rows["y_pred"].to_numpy(), _test_weights(project),
                                lambda m, y, yh, w: suite.score(m, y, yh, w, p), int(bootstrap["n_resamples"]),
                                float(bootstrap["confidence_level"]), int(project.cfg["project"]["random_state"]))
    return {m: "n/a" if i is None else f"[{i.lower:.4f}, {i.upper:.4f}]" for m, i in found.items()}


@step(cat("re-computing the intervals with the same random_state gives identical bounds"))
def _ci_recomputed(project: Project) -> None:
    cis = _ci_column(project)
    cis.pop("__header__")
    assert _recomputed_intervals(project) == cis


@step(cat("the evaluation report shows no confidence intervals"))
def _no_ci(project: Project) -> None:
    cis = _ci_column(project)
    cis.pop("__header__")
    assert set(cis.values()) == {"n/a"}, cis
    summary = dict(_md_tables(_section_of(_eval_report(project), "1. Summary"))[0][1])
    assert all(v == "n/a" for k, v in summary.items() if k.endswith(" CI")), summary


@step(cat("{name:string} was called with under_weight {under:number} and over_weight {over:number}"))
def _metric_kwargs(project: Project, name: str, under: str, over: str) -> None:
    (spec,) = [m for m in project.cfg["evaluation"]["custom_metrics"] if m["name"] == s(name)]
    calls = [c for c in project.metric_calls if c["function"] == spec["function"] and c["stage"] == "evaluate"]
    assert calls, project.metric_calls[:3]
    assert all(c["kwargs"] == {"under_weight": float(under), "over_weight": float(over)} for c in calls), calls[:3]


@step(cat("it is not the primary or tie-breaker metric"))
def _not_selection(project: Project) -> None:
    modeling = project.cfg["modeling"]
    custom = {"custom:" + m["name"] for m in project.cfg["evaluation"]["custom_metrics"]}
    assert not custom & {modeling["primary_metric"], modeling.get("tie_breaker_metric")}


@step(cat("{name:string} is reported as NaN"))
def _reported_nan(project: Project, name: str) -> None:
    row = _metrics_table(project)["custom:" + s(name)]
    for column in ("Baseline Test", "Champion Test", "Champion Train+Val"):
        assert row[column].startswith("n/a"), row


def _test_ids_after(project: Project, edit: Any) -> set[Any]:
    """Apply an edit to the Test rows and check that the Test partition is unchanged by it."""
    held = _held_ids(project)
    edit(held)
    assert _held_ids(project) == held, "the edit moved rows between partitions"
    return held


@step(cat("{n:int} Test rows have target value {value:number}"))
def _test_targets(project: Project, n: str, value: str) -> None:
    """The lowest Test targets become the value: every quantile edge used for stratification is unchanged."""
    target = next(v["name"] for v in project.cfg["variables"] if v["dependency"] == "dependent")

    def edit(held: set[Any]) -> None:
        frame = project.data()
        y = pd.to_numeric(frame[target], errors="coerce")
        rows = y[frame["record_id"].isin(held)].sort_values(kind="stable").index[: int(n)]
        frame[target] = frame[target].astype(object)
        frame.loc[rows, target] = float(value)
        project.edited_ids = frame.loc[rows, "record_id"].tolist()

    _test_ids_after(project, edit)


@step(cat("mape is computed on the other Test rows"))
def _mape_rows(project: Project) -> None:
    rows = _champion_rows(_residual_frame(project))
    zero = rows["y_true"] == 0
    assert zero.sum() == len(project.edited_ids), zero.sum()
    expected = 100.0 * float(np.mean(np.abs(rows.loc[~zero, "residual"]) / np.abs(rows.loc[~zero, "y_true"])))
    assert _metrics_table(project)["mape"]["Champion Test"] == f"{expected:.4f}"


@step(cat("for every row residual equals y_true minus y_pred"))
def _residual_definition(project: Project) -> None:
    frame = _residual_frame(project)
    assert (frame["residual"] == frame["y_true"] - frame["y_pred"]).all()
    assert (frame["abs_error"] == frame["residual"].abs()).all()


def _test_partition(project: Project, manifest: dict[str, Any] | None = None) -> pd.DataFrame:
    (test,) = [a for a in (manifest or project.manifest())["stages"]["validate"]["artifacts"] if a["kind"] == "test_split"]
    return pd.read_parquet(test["path"])


@step(cat("the file has one row per Test row for each evaluated model role"))
@step(cat("the test residuals contain one row per Test row"))
def _residual_rows(project: Project) -> None:
    frame, test = _residual_frame(project), _test_partition(project)
    roles = [a["role"] for a in _train_artifacts(project, "model_bundle") if a["role"] != "candidate"]
    assert sorted(frame["model_role"].unique()) == sorted(roles), (frame["model_role"].unique(), roles)
    for role in roles:
        ids = frame.loc[frame["model_role"] == role, "record_id"].tolist()
        assert ids == test["record_id"].tolist(), role


@step(cat("the test residuals have an {name:string} column"))
def _residual_column(project: Project, name: str) -> None:
    frame = _residual_frame(project)
    assert s(name) in frame.columns and frame[s(name)].dtype == bool
    bundle = _champion_bundle(project)
    rows = _champion_rows(frame)
    low, high = bundle["metadata"]["target_range"]["min"], bundle["metadata"]["target_range"]["max"]
    assert (rows[s(name)] == ((rows["y_pred"] < low) | (rows["y_pred"] > high))).all()


@step(cat("the evaluation report links to existing figures for:"))
def _figures_linked(project: Project, datatable: list[list[str]]) -> None:
    section = _section_of(_eval_report(project), "3. Diagnostic Plots")
    headings = re.findall(r"^### (.+)$", section, re.M)
    expected = [row[0] for row in datatable[1:]]
    assert headings == expected, headings
    reports_dir = project.root / project.cfg["paths"]["reports_dir"]
    for title in expected:
        body = section.split(f"### {title}\n", 1)[1].split("\n### ", 1)[0]
        (link,) = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", body)
        assert not Path(link).is_absolute() and (reports_dir / link).is_file(), link


def _worst(project: Project) -> tuple[list[str], list[list[str]]]:
    return _md_tables(_section_of(_eval_report(project), "4. Worst Errors"))[0]


@step(cat("the evaluation report has a worst-errors table with {n:int} rows"))
def _worst_rows(project: Project, n: str) -> None:
    assert len(_worst(project)[1]) == int(n)


@step(cat("the table is sorted by absolute error descending"))
def _worst_sorted(project: Project) -> None:
    headers, rows = _worst(project)
    errors = [float(r[headers.index("Absolute error")]) for r in rows]
    assert errors == sorted(errors, reverse=True)
    top = _champion_rows(_residual_frame(project))["abs_error"].nlargest(len(rows)).round(4).tolist()
    assert errors == top


@step(cat("every row shows {id_col:string} and the {k:int} most important feature values"))
def _worst_columns(project: Project, id_col: str, k: str) -> None:
    headers, rows = _worst(project)
    assert s(id_col) in headers
    features = headers[headers.index("Absolute error") + 1:]
    importances = [r[0] for r in _md_tables(_section_of(_eval_report(project), "5. Feature Importance"))[0][1]]
    assert features == importances[: int(k)], (features, importances)
    test = _test_partition(project).set_index("record_id")
    for row in rows:
        record = test.loc[row[headers.index(s(id_col))]]
        for feature in features:
            value = record[feature]
            shown = row[headers.index(feature)]
            assert shown == (f"{value:.4f}" if isinstance(value, float) else str(value)), (feature, shown, value)


@step(cat("the evaluation report contains permutation importances"))
def _has_importances(project: Project) -> None:
    headers, rows = _md_tables(_section_of(_eval_report(project), "5. Feature Importance"))[0]
    assert headers == ["Feature", "Mean", "Std"] and rows


@step(cat("permutation importances are listed for {name:string} and not for its onehot columns"))
def _importance_raw(project: Project, name: str) -> None:
    features = [r[0] for r in _md_tables(_section_of(_eval_report(project), "5. Feature Importance"))[0][1]]
    assert s(name) in features and not [f for f in features if f.startswith(s(name) + "_")], features
    assert set(features) == {e["name"] for e in _champion_bundle(project)["input_schema"]}


@step(cat("the evaluation report states the share of Test predictions outside the training target range"))
def _extrapolation(project: Project) -> None:
    rows = _champion_rows(_residual_frame(project))
    share = 100.0 * rows["outside_training_range"].mean()
    text = _section_of(_eval_report(project), "6. Extrapolation")
    assert f"{share:.1f}% of the champion's Test predictions ({int(rows['outside_training_range'].sum()):,} of " \
           f"{len(rows):,})" in text, text


def _champion_artifact(manifest: dict[str, Any]) -> dict[str, Any]:
    (artifact,) = [a for a in manifest["stages"]["train"]["artifacts"]
                   if a["kind"] == "model_bundle" and a["role"] in ("champion", "baseline_champion")]
    return artifact


@step(cat("the champion bundle bytes were modified after training"))
def _tamper_bundle(project: Project) -> None:
    path = Path(_champion_artifact(project.manifest())["path"])
    path.write_bytes(path.read_bytes() + b"\x00")


@step(cat("the bundle is not unpickled"))
def _not_unpickled(project: Project) -> None:
    assert project.unpickles == [], project.unpickles


@step(cat("the champion bundle has schema_version {found:string} and the engine reads bundle version {reads:string}"))
def _bundle_version(project: Project, found: str, reads: str) -> None:
    """A bundle written by another engine: consistent sidecar and manifest hash, unreadable version."""
    import hashlib

    import joblib

    from ml_cycle.adapters.outbound import bundles

    assert bundles.BUNDLE_SCHEMA_VERSION.split(".")[0] == s(reads).split(".")[0], bundles.BUNDLE_SCHEMA_VERSION
    manifest_path = project.manifest_file(next(iter(project.runs)))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact = _champion_artifact(manifest)
    path = Path(artifact["path"])
    bundle = joblib.load(path)
    bundle["schema_version"] = s(found)
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    path.write_bytes(buffer.getvalue())
    digest = hashlib.sha256(buffer.getvalue()).hexdigest()
    path.with_name(path.name + ".sha256").write_text(digest + "\n", encoding="ascii")
    artifact["sha256"] = digest
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


@step(cat("the evaluation report contains a Leakage Audit Warning block listing {name:string}"))
def _eval_leakage(project: Project, name: str) -> None:
    rows = _md_tables(_section_of(_eval_report(project), "Leakage Audit Warning"))[0][1]
    assert s(name) in [r[1] for r in rows], rows


@step(cat("the Leakage Audit Warning of every report lists {name:string}"))
def _every_leakage(project: Project, name: str) -> None:
    for report in (_eda_report(project), _training_report(project), _eval_report(project)):
        rows = _md_tables(_section_of(report, "Leakage Audit Warning"))[0][1]
        assert s(name) in [r[1] for r in rows], (report.splitlines()[0], rows)


@step(cat("the Train+Val metrics are computed in-sample with the persisted bundles"))
def _train_val_metrics(project: Project) -> None:
    from ml_cycle.adapters.outbound.bundles import load_bundle

    manifest = project.manifest()
    parts = {a["kind"]: pd.read_parquet(a["path"]) for a in manifest["stages"]["validate"]["artifacts"]
             if a["kind"] in ("train_split", "val_split")}
    train_val = pd.concat([parts["train_split"].drop(columns=["_cv_fold"], errors="ignore")]
                          + ([parts["val_split"]] if "val_split" in parts else []), ignore_index=True)
    target = next(v["name"] for v in project.cfg["variables"] if v["dependency"] == "dependent")
    suite, table = _suite(project), _metrics_table(project)
    for artifact in manifest["stages"]["train"]["artifacts"]:
        if artifact["kind"] != "model_bundle" or artifact["role"] == "candidate":
            continue
        bundle = load_bundle(Path(artifact["path"]))[0]
        X = train_val[[e["name"] for e in bundle["input_schema"]]]
        y_pred = bundle["pipeline"].predict(X)
        column = "Champion Train+Val" if artifact["role"] in ("champion", "baseline_champion") else "Baseline Train+Val"
        for metric in suite.names:
            value = suite.score(metric, train_val[target].to_numpy(dtype=float), y_pred, None,
                                len(bundle["metadata"]["feature_names"])).value
            assert table[metric][column].split("[")[0] == _cell(value), (metric, column, table[metric][column], value)


@step(cat("the champion's Test rmse is {pct:number} worse than its selection rmse"))
def _degrade(project: Project, pct: str) -> None:
    """Shuffle the informative features among the Test rows: the target (and so the split) is unchanged."""
    def edit(held: set[Any]) -> None:
        frame = project.data()
        rows = frame.index[frame["record_id"].isin(held)]
        rng = np.random.default_rng(7)
        for column in ("sensor_temp_c", "near_event_pressure", "service_tier"):
            frame.loc[rows, column] = frame.loc[rows, column].to_numpy()[rng.permutation(len(rows))]

    _test_ids_after(project, edit)
    project.case["degradation_pct"] = float(pct.rstrip("%"))


@step(cat("the Test partition has {n:int} rows"))
def _test_rows(project: Project, n: str) -> None:
    project.set_key("partitioning.test_size", int(n) / len(project.data()))


@step(cat("the Test partition has fewer rows than transformed features plus {k:int}"))
def _tiny_test(project: Project, k: str) -> None:
    project.set_key("partitioning.test_size", 10 / len(project.data()))
    project.case["tiny_test_plus"] = int(k)


@step(cat("(?P<what>adjusted_r2|r2 and explained_variance on Test) (is|are) reported as NaN"))
def _builtin_nan(project: Project, what: str) -> None:
    table = _metrics_table(project)
    metrics = ["adjusted_r2"] if what == "adjusted_r2" else ["r2", "explained_variance"]
    for metric in metrics:
        assert table[metric]["Champion Test"].startswith("n/a"), table[metric]
    if what == "adjusted_r2":
        n, p = len(_test_partition(project)), len(_champion_bundle(project)["metadata"]["feature_names"])
        assert n < p + project.case["tiny_test_plus"], (n, p)


@step(cat("y_true is {y:list} and y_pred is {yhat:list} with {p:int} transformed features and huber_delta {delta:number}"))
def _example(project: Project, y: str, yhat: str, p: str, delta: str) -> None:
    project.case.update(y=lit(y), yhat=lit(yhat), p=int(p), delta=float(delta))


@step(cat("the sample weights are {weights:value}"))
def _example_weights(project: Project, weights: str) -> None:
    value = lit(weights)
    project.case["w"] = None if value == "none" else value


@step(cat("the metric {metric:string} is computed"))
def _example_metric(project: Project, metric: str) -> None:
    from ml_cycle.core.domain.metrics import builtin_score

    c = project.case
    c["result"] = builtin_score(s(metric), c["y"], c["yhat"], c.get("w"), n_features=c["p"], huber_delta=c["delta"])


@step(cat("the result equals {value:number} to 6 decimal places"))
def _example_result(project: Project, value: str) -> None:
    assert round(project.case["result"].value, 6) == pytest.approx(float(value), abs=5e-7), project.case["result"]


@step(cat("every value of the column {col:string} in the test partition is {value:value}"))
def _constant_test(project: Project, col: str, value: str) -> None:
    """A random split does not depend on the target, so the Test rows can be given any target value."""
    project.set_key("partitioning.split_strategy", "random")

    def edit(held: set[Any]) -> None:
        frame = project.data()
        frame[s(col)] = frame[s(col)].astype(object)
        frame.loc[frame["record_id"].isin(held), s(col)] = lit(value)

    _test_ids_after(project, edit)


@step(cat("the evaluate stage read the test partition and bundles listed in the manifest of {alias:string}"))
def _evaluate_reads(project: Project, alias: str) -> None:
    manifest = project.manifest_of(s(alias))
    (test,) = [a for a in manifest["stages"]["validate"]["artifacts"] if a["kind"] == "test_split"]
    assert str(Path(test["path"]).resolve()) in project.reads
    for artifact in manifest["stages"]["train"]["artifacts"]:
        if artifact["kind"] == "model_bundle" and artifact["role"] != "candidate":
            assert str(Path(artifact["path"]).resolve()) in project.reads, artifact["path"]
    assert manifest["stages"]["evaluate"]["artifacts"]


@step(cat("the run manifest records stage statuses {statuses:string}"))
def _statuses(project: Project, statuses: str) -> None:
    expected = dict(pair.strip().split("=") for pair in s(statuses).split(","))
    found = {k: v["status"] for k, v in project.manifest()["stages"].items()}
    assert found == expected, found


@step(cat("the champion estimator is wrapped in a TransformedTargetRegressor"))
def _wrapped(project: Project) -> None:
    from sklearn.compose import TransformedTargetRegressor

    model = _champion_bundle(project)["pipeline"].steps[-1][1]
    assert isinstance(model, TransformedTargetRegressor), type(model)


@step(cat("all reported predictions are on the original target scale"))
def _original_scale(project: Project) -> None:
    rows = _champion_rows(_residual_frame(project))
    bundle = _champion_bundle(project)
    test = _test_partition(project)
    predicted = bundle["pipeline"].predict(test[[e["name"] for e in bundle["input_schema"]]])
    assert np.array_equal(predicted, rows["y_pred"].to_numpy())
    assert abs(rows["y_pred"].median() / rows["y_true"].median() - 1.0) < 0.2


@step(cat("the training rows used for fitting exclude composite outliers"))
def _fit_rows_exclude(project: Project) -> None:
    from ml_cycle.core.domain.features import outlier_bounds, outlier_mask

    result = _result(project)
    setup = train_use_case.training_setup(project.cfg)
    train = _partition(project, "train")
    dropped_any = False
    for split in result.splits:
        rows = train[train["_cv_fold"] != split.label] if split.label is not None else train
        bounds = {c: outlier_bounds(pd.to_numeric(rows[c], errors="coerce").to_numpy(dtype=float), setup.outlier_cfg)
                  for c in setup.numeric_raw_features}
        kept = rows.index[~outlier_mask(rows, setup.numeric_raw_features, bounds)]
        assert list(split.train_rows) == list(kept), split.label
        dropped_any |= len(kept) < len(rows)
    assert dropped_any


# ---------------------------------------------------------------- comparing two runs
@step(cat("a control run on the same dataset without the column {col:string}"))
def _control_run(project: Project, col: str) -> None:
    project.case["control_without"] = s(col)


@step(cat("the pipeline runs with stage {stage:string} for both runs"))
def _both_runs(project: Project, stage: str) -> None:
    project.run(["--config", str(project.config_path()), "--stage", s(stage)])
    col = project.case["control_without"]
    twin = Project(project.tmp / "control")
    twin.cfg, twin.frame = copy.deepcopy(project.cfg), project.data().drop(columns=[col])
    twin.cfg["variables"] = [v for v in twin.cfg["variables"] if v["name"] != col]
    shutil.copytree(project.root / "plugins", twin.root / "plugins")
    twin.run(["--config", str(twin.config_path()), "--stage", s(stage)])
    project.twin = twin


def _two_runs(project: Project) -> list[tuple[Project, dict[str, Any]]]:
    twin = getattr(project, "twin", None)
    if twin is not None:
        return [(project, project.manifest()), (twin, twin.manifest())]
    return [(project, m) for m in project.manifests()[-2:]]


@step(cat("the variable {name:string} (?P<negated>is|is not) in the bundle input_schema"))
def _in_schema(project: Project, name: str, negated: str) -> None:
    for bundle in _bundles(project):
        names = [e["name"] for e in bundle["input_schema"]]
        assert (s(name) in names) == (negated == "is"), names


def _test_metrics(project: Project, manifest: dict[str, Any]) -> dict[str, float]:
    from ml_cycle.core.domain.metrics import builtin_score

    rows = _champion_rows(_residual_frame(project, manifest))
    p = len(_champion_bundle(project, manifest)["metadata"]["feature_names"])
    return {m: builtin_score(m, rows["y_true"], rows["y_pred"], n_features=p).value
            for m in project.cfg["evaluation"]["builtin_metrics"]}


@step(cat("the champion Test metrics of both runs are equal to 6 decimal places"))
def _same_metrics(project: Project) -> None:
    (a, ma), (b, mb) = _two_runs(project)
    first, second = _test_metrics(a, ma), _test_metrics(b, mb)
    assert {k: round(v, 6) for k, v in first.items()} == {k: round(v, 6) for k, v in second.items()}, (first, second)


@step(cat("the champion Test r2 is below {value:number}"))
def _r2_below(project: Project, value: str) -> None:
    assert _test_metrics(project, project.manifest())["r2"] < float(value)


@step(cat("both runs select the same champion"))
def _same_champion(project: Project) -> None:
    (_, ma), (_, mb) = _two_runs(project)
    assert ma["promotion"]["champion"] == mb["promotion"]["champion"]


@step(cat("the test residuals of both runs are equal to 6 decimal places"))
def _same_residuals(project: Project) -> None:
    (a, ma), (b, mb) = _two_runs(project)
    first, second = _residual_frame(a, ma), _residual_frame(b, mb)
    numeric = first.select_dtypes("number").columns
    pd.testing.assert_frame_equal(first.drop(columns=numeric), second.drop(columns=numeric))
    assert np.allclose(first[numeric].round(6).fillna(-1), second[numeric].round(6).fillna(-1), rtol=0, atol=0)


@step(cat("the best Optuna parameters of both runs are identical"))
def _same_params(project: Project) -> None:
    (a, ma), (b, mb) = _two_runs(project)

    def params(p: Project, m: dict[str, Any]) -> dict[str, str]:
        (artifact,) = [x for x in m["stages"]["train"]["artifacts"] if x["kind"] == "cv_metrics"]
        frame = pd.read_parquet(artifact["path"])
        return frame.drop_duplicates("model_name").set_index("model_name")["params_json"].to_dict()

    assert params(a, ma) == params(b, mb)
    assert "Tuning disabled." not in _training_report(project)


@step(cat("the bootstrap confidence intervals of both runs are identical"))
def _same_cis(project: Project) -> None:
    (a, ma), (b, mb) = _two_runs(project)
    first, second = _ci_column(a, ma), _ci_column(b, mb)
    assert first == second and any(v.startswith("[") for v in first.values())


# ---------------------------------------------------------------- manifests, artifacts and reports
@step(cat("the run manifest validates against {path:string}"))
def _manifest_schema(project: Project, path: str) -> None:
    import jsonschema

    schema = json.loads((ROOT / s(path)).read_text(encoding="utf-8"))
    jsonschema.validate(project.manifest(), schema)


@step(cat("the manifest dataset_sha256 equals the SHA-256 of the input file bytes"))
def _dataset_sha(project: Project) -> None:
    assert project.manifest()["dataset_sha256"] == _sha(project.root / project.cfg["paths"]["input_data"])


@step(cat("the manifest config_sha256 equals the SHA-256 of the configuration file bytes"))
def _config_sha(project: Project) -> None:
    assert project.manifest()["config_sha256"] == _sha(project.config_path())


@step(cat("the manifest environment lists the versions of python, scikit-learn, numpy, pandas, lightgbm, xgboost and optuna"))
def _environment(project: Project) -> None:
    environment = project.manifest()["environment"]
    assert environment["python_version"]
    assert {"scikit-learn", "numpy", "pandas", "lightgbm", "xgboost", "optuna"} <= set(environment["packages"])


@step(cat("the champion bundle config_snapshot equals the base configuration merged with the overrides"))
def _snapshot_merged(project: Project) -> None:
    from ml_cycle.shared.config.hitl import apply_overrides
    from ml_cycle.shared.config.loader import load_config

    expected = apply_overrides(load_config(project.config_path())).loaded.cfg
    snapshot = _champion_bundle(project)["metadata"]["config_snapshot"]
    assert snapshot == expected
    assert snapshot != project.manifest()["resolved_config"]


@step(cat("the champion bundle metadata hitl_overrides_sha256 equals the SHA-256 of the overrides file"))
def _snapshot_hitl_sha(project: Project) -> None:
    overrides = project.root / project.cfg["paths"]["hitl_overrides"]
    assert _champion_bundle(project)["metadata"]["hitl_overrides_sha256"] == _sha(overrides)


def _reports(project: Project, manifest: dict[str, Any] | None = None) -> dict[str, Path]:
    manifest = manifest or project.manifest()
    kinds = {"eda_report": "eda", "training_report": "training", "evaluation_report": "evaluation"}
    return {kinds[a["kind"]]: Path(a["path"]) for st in manifest["stages"].values() for a in st.get("artifacts", [])
            if a["kind"] in kinds}


@step(cat("the EDA, training and evaluation reports exist in reports_dir"))
def _reports_exist(project: Project) -> None:
    found = _reports(project)
    reports_dir = (project.root / project.cfg["paths"]["reports_dir"]).resolve()
    assert set(found) == {"eda", "training", "evaluation"}
    assert all(p.is_file() and p.resolve().parent == reports_dir for p in found.values())


@step(cat("every image link in every report is relative and points to an existing file"))
def _image_links(project: Project) -> None:
    links = 0
    for path in _reports(project).values():
        for link in re.findall(r"!\[(?:[^\]\\]|\\.)*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            assert "://" not in link and not Path(link).is_absolute() and (path.parent / link).is_file(), link
            links += 1
    assert links >= 4


@step(cat("every bundle in the run manifest loads after its SHA-256 check"))
def _bundles_load(project: Project) -> None:
    from ml_cycle.adapters.outbound.bundles import load_bundle

    for artifact in _train_artifacts(project, "model_bundle"):
        bundle, digest = load_bundle(Path(artifact["path"]))
        assert digest == artifact["sha256"] and set(bundle) == {"schema_version", "pipeline", "input_schema",
                                                                 "metadata", "plugins"}


@step(cat("predicting the test partition with the champion bundle reproduces the champion y_pred in the test residuals exactly"))
def _reproduces(project: Project) -> None:
    bundle = _champion_bundle(project)
    test = _test_partition(project)
    predicted = bundle["pipeline"].predict(test[[e["name"] for e in bundle["input_schema"]]])
    assert np.array_equal(predicted, _champion_rows(_residual_frame(project))["y_pred"].to_numpy())


@step(cat("the environment variable {name:string} is set to {value:string}"))
def _set_env(project: Project, name: str, value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(s(name), s(value))


@step(cat("no artifact of the run contains the text {text:string}"))
def _no_secret(project: Project, text: str) -> None:
    files = [f for f in project.root.rglob("*") if f.is_file() and "plugins" not in f.parts]
    assert len(files) > 10
    for f in files:
        assert s(text).encode() not in f.read_bytes(), f


@step(cat("the run_id matches {fmt:string} with a 24-hour clock"))
def _run_id_format(project: Project, fmt: str) -> None:
    assert s(fmt) == "yyyy-mm-dd-HHMMSS"
    run_id = project.manifest()["run_id"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{6}", run_id)
    datetime.strptime(run_id, "%Y-%m-%d-%H%M%S")


@step(cat("every file the run created starts with the run_id, except the daily log"))
def _prefixed_files(project: Project) -> None:
    run_id = project.manifest()["run_id"]
    created = [f for f in (project.root / "artifacts").rglob("*") if f.is_file()]
    assert created and all(f.name.startswith(run_id + "-") for f in created), \
        [f.name for f in created if not f.name.startswith(run_id)]
    logs = [f.name for f in (project.root / "logs").iterdir()]
    assert all(re.fullmatch(r"\d{4}-\d{2}-\d{2}\.log", n) for n in logs), logs


@step(cat("every artifact listed in the run manifest exists"))
def _artifacts_exist(project: Project) -> None:
    listed = [a for st in project.manifest()["stages"].values() for a in st.get("artifacts", [])]
    assert listed and all(Path(a["path"]).is_file() for a in listed)
    assert {"evaluation_report", "test_residuals"} <= {a["kind"] for a in listed}


@step(cat("its SHA-256 equals the recorded sha256"))
def _artifact_hashes(project: Project) -> None:
    for st in project.manifest()["stages"].values():
        for a in st.get("artifacts", []):
            assert _sha(Path(a["path"])) == a["sha256"], a["path"]


@step(cat("every {ext:string} file of the run uses Snappy compression"))
def _snappy(project: Project, ext: str) -> None:
    import pyarrow.parquet as pq

    files = list((project.root / "artifacts").rglob(f"*{s(ext)}"))
    assert len(files) >= 5
    for f in files:
        meta = pq.ParquetFile(f).metadata
        codecs = {meta.row_group(i).column(j).compression for i in range(meta.num_row_groups)
                  for j in range(meta.num_columns)}
        assert codecs <= {"SNAPPY"}, (f.name, codecs)


HEADER_FIELDS = ["Run ID", "Stage", "Generated (UTC)", "Engine version", "Config version", "Config SHA-256",
                 "Dataset SHA-256", "HITL overrides SHA-256"]


@step(cat("the {report:string} report starts with the title and header table defined in {contract:string}"))
def _report_header(project: Project, report: str, contract: str) -> None:
    assert (ROOT / s(contract)).is_file()
    text = _reports(project)[s(report)].read_text(encoding="utf-8")
    title = {"eda": "EDA Report", "training": "Training Report", "evaluation": "Evaluation Report"}[s(report)]
    lines = text.splitlines()
    assert lines[0] == f"# {title} — {project.cfg['project']['name'].replace('_', chr(92) + '_')}", lines[0]
    headers, rows = _md_tables(text)[0]
    rows_field = "Rows analysed" if s(report) == "eda" else "Rows used"
    assert headers == ["Field", "Value"] and [r[0] for r in rows] == HEADER_FIELDS + [rows_field], rows
    assert "\r\n" not in text
    project.case["report_text"] = text


@step(cat("its level-2 headings are exactly, in order: {headings:string}"))
def _report_headings(project: Project, headings: str) -> None:
    found = re.findall(r"^## (.+)$", project.case["report_text"], re.M)
    assert found == [h.strip() for h in s(headings).split(",")], found


@step(cat("every metric in the training Leaderboard equals the fold mean in the cv metrics file, rounded to {n:int} decimals"))
def _leaderboard_traceable(project: Project, n: str) -> None:
    headers, rows = _md_tables(_section_of(_training_report(project), "5. Leaderboard"))[0]
    cv = _cv(project)
    checked = 0
    for row in rows:
        model = row[headers.index("Model")]
        for metric in cv["metric"].unique():
            values = cv[(cv["model_name"] == model) & (cv["metric"] == metric)]["value"]
            expected = "n/a" if values.isna().any() or not len(values) else f"{values.mean():.{int(n)}f}"
            assert row[headers.index(f"{metric} mean")] == expected, (model, metric)
            checked += 1
    assert checked


@step(cat("every Test metric in the evaluation Metrics table equals the value recomputed from the test residuals, rounded to {n:int} decimals"))
def _metrics_traceable(project: Project, n: str) -> None:
    frame, table, suite = _residual_frame(project), _metrics_table(project), _suite(project)
    for artifact in _train_artifacts(project, "model_bundle"):
        if artifact["role"] == "candidate":
            continue
        rows = frame[frame["model_role"] == artifact["role"]]
        p = len(joblib_load(artifact["path"])["metadata"]["feature_names"])
        columns = (["Champion Test"] if artifact["role"] == "champion" else
                   ["Baseline Test"] + (["Champion Test"] if artifact["role"] == "baseline_champion" else []))
        for metric in suite.names:
            value = suite.score(metric, rows["y_true"].to_numpy(), rows["y_pred"].to_numpy(), _test_weights(project), p).value
            for column in columns:
                assert table[metric][column].split("[")[0] == ("n/a" if value != value else f"{value:.{int(n)}f}"), \
                    (metric, column)


def joblib_load(path: str) -> Any:
    import joblib

    return joblib.load(path)


@step(cat("no report contains raw HTML"))
def _no_html(project: Project) -> None:
    for path in _reports(project).values():
        assert not re.search(r"(?<!\\)<[A-Za-z/!]", path.read_text(encoding="utf-8")), path.name


@step(cat("no report contains a link that does not point to a file of the run"))
def _links_local(project: Project) -> None:
    run_id = project.manifest()["run_id"]
    for path in _reports(project).values():
        text = path.read_text(encoding="utf-8")
        for target in re.findall(r"(?<!\\)\[(?:[^\]\\]|\\.)*(?<!\\)\]\(([^)]*)\)", text):
            assert Path(target).name.startswith(run_id + "-") and (path.parent / target).is_file(), (path.name, target)


@step(cat("the category appears escaped in the EDA report"))
def _escaped_category(project: Project) -> None:
    from ml_cycle.adapters.outbound.reports import escape

    value = project.data().loc[project.data()["record_id"].isin(project.edited_ids), project.edited_col].iloc[0]
    report = _eda_report(project)
    if any(ch in str(value) for ch in "<>[]()|"):
        assert escape(value) in report, escape(value)
        assert str(value) not in report


# ================================================================ predict
INFERENCE_DROPPED = ("post_inspection_notes", "entity_group_id")  # declared, but not model inputs or ids


def _inference_path(project: Project) -> Path:
    return project.root / "data/inference/batch.csv"


def _inference_frame(project: Project) -> pd.DataFrame:
    if project.inference is None:
        project.inference = make_inference_frame(200).drop(columns=list(INFERENCE_DROPPED))
    return project.inference


def _training_alias(project: Project) -> str:
    return next(iter(project.runs))


def _bundle_artifact(manifest: dict[str, Any], which: str) -> dict[str, Any]:
    roles = {"champion": ("champion", "baseline_champion"), "baseline": ("baseline", "baseline_champion")}[which]
    (artifact,) = [a for a in manifest["stages"]["train"]["artifacts"] if a["kind"] == "model_bundle" and a["role"] in roles]
    return artifact


def _predict(project: Project, argv: list[str]) -> int:
    path = _inference_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    _inference_frame(project).to_csv(path, index=False, float_format="%.17g")
    project.last_predict = argv
    return project.run(argv)


def _inference_rows(project: Project, n: int) -> list[int]:
    rng = np.random.default_rng(11)
    project.inference_rows = sorted(rng.choice(len(_inference_frame(project)), size=n, replace=False).tolist())
    return project.inference_rows


def _set_inference(project: Project, col: str, value: Any, n: int) -> None:
    frame = _inference_frame(project)
    frame[col] = frame[col].astype(object)
    frame.loc[_inference_rows(project, n), col] = value


def _predictions(project: Project) -> pd.DataFrame:
    (artifact,) = [a for a in project.manifest()["stages"]["predict"]["artifacts"] if a["kind"] == "predictions"]
    return pd.read_parquet(artifact["path"])


def _audit(project: Project) -> dict[str, Any]:
    (artifact,) = [a for a in project.manifest()["stages"]["predict"]["artifacts"] if a["kind"] == "inference_audit"]
    return json.loads(Path(artifact["path"]).read_text(encoding="utf-8"))


def _rewrite_bundle(project: Project, edit: Any) -> None:
    """Edit the champion bundle of the training run, then recompute its sidecar and manifest hash."""
    import hashlib

    import joblib

    manifest_path = project.manifest_file(_training_alias(project))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact = _bundle_artifact(manifest, "champion")
    path = Path(artifact["path"])
    bundle = joblib.load(path)
    edit(bundle)
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    path.write_bytes(buffer.getvalue())
    digest = hashlib.sha256(buffer.getvalue()).hexdigest()
    path.with_name(path.name + ".sha256").write_text(digest + "\n", encoding="ascii")
    artifact["sha256"] = digest
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


@step(cat("an inference dataset of {n:int} rows without the target column"))
def _inference_dataset(project: Project, n: str) -> None:
    project.inference = make_inference_frame(int(n)).drop(columns=list(INFERENCE_DROPPED))


@step(cat("an inference dataset whose {col:string} mean is shifted by {k:int} training standard deviations"))
def _drifted(project: Project, col: str, k: str) -> None:
    project.inference = make_inference_frame(200, drift={s(col): float(k)}).drop(columns=list(INFERENCE_DROPPED))


@step(cat("an inference dataset whose {col:string} is {value:string} in {n:int} rows"))
def _inference_value(project: Project, col: str, value: str, n: str) -> None:
    _set_inference(project, s(col), s(value), int(n))


@step(cat("an inference dataset with a header and no rows"))
def _inference_empty(project: Project) -> None:
    project.inference = _inference_frame(project).iloc[:0]


@step(cat("the inference dataset is the test partition of the training run without the target"))
def _inference_test(project: Project) -> None:
    manifest = project.manifest_of(_training_alias(project))
    (artifact,) = [a for a in manifest["stages"]["validate"]["artifacts"] if a["kind"] == "test_split"]
    target = next(v["name"] for v in project.cfg["variables"] if v["dependency"] == "dependent")
    frame = pd.read_parquet(artifact["path"]).drop(columns=[target, *INFERENCE_DROPPED])
    for var in project.cfg["variables"]:  # back to the raw text form the training file used
        if var["type"] == "datetime" and var["name"] in frame.columns:
            fmt = var.get("datetime_format") or project.cfg["ingestion"].get("datetime_format") or "%Y-%m-%d %H:%M:%S"
            frame[var["name"]] = frame[var["name"]].dt.tz_convert(project.cfg["ingestion"].get("timezone", "UTC"))                 .dt.strftime(fmt)
    project.inference = frame


@step(cat("the inference dataset column {col:string} contains the raw value {value:string} in {n:int} rows"))
def _inference_raw(project: Project, col: str, value: str, n: str) -> None:
    _set_inference(project, s(col), s(value), int(n))


@step(cat("the inference dataset contains the column {col:string}"))
def _inference_add(project: Project, col: str) -> None:
    frame = _inference_frame(project)
    full = make_inference_frame(len(frame))
    frame[s(col)] = full[s(col)] if s(col) in full.columns else np.random.default_rng(5).uniform(500, 3000, len(frame))


@step(cat("the inference dataset has no column {col:string}"))
def _inference_drop(project: Project, col: str) -> None:
    project.inference = _inference_frame(project).drop(columns=[s(col)])


@step(cat("the inference dataset has out-of-range values for {col:string} in {n:int} rows"))
def _inference_out_of_range(project: Project, col: str, n: str) -> None:
    _set_inference(project, s(col), float(project.var(s(col))["max_value"]) + 100.0, int(n))


@step(cat("the inference dataset has {a:string} and {b:string} at their maximum bounds in {n:int} rows"))
def _inference_max(project: Project, a: str, b: str, n: str) -> None:
    rows = _inference_rows(project, int(n))
    frame = _inference_frame(project)
    for col in (s(a), s(b)):
        frame.loc[rows, col] = float(project.var(col)["max_value"])


@step(cat("the pipeline ran with stage {stage:string} and created run {alias:string} with the configuration key "
          "{key:string} set to {value:value}"))
def _ran_with_key(project: Project, stage: str, alias: str, key: str, value: str) -> None:
    project.set_key(s(key), lit(value))
    project.new_run(s(alias), s(stage))


@step(cat("the champion bundle's {suffix:string} sidecar is deleted"))
def _delete_sidecar(project: Project, suffix: str) -> None:
    path = Path(_bundle_artifact(project.manifest_of(_training_alias(project)), "champion")["path"])
    path.with_name(path.name + s(suffix)).unlink()


@step(cat("the bundle was created with a different scikit-learn minor version than the runtime"))
def _other_sklearn(project: Project) -> None:
    def bump(bundle: dict[str, Any]) -> None:
        major, minor = bundle["metadata"]["library_versions"]["scikit-learn"].split(".")[:2]
        bundle["metadata"]["library_versions"]["scikit-learn"] = f"{major}.{int(minor) + 1}.0"

    _rewrite_bundle(project, bump)


@step(cat("the embedded plugin source was edited without updating its recorded SHA-256, and the bundle sidecar was "
          "recomputed"))
def _edit_plugin_source(project: Project) -> None:
    marker = project.tmp / "plugin-executed"
    project.plugin_marker = marker

    def edit(bundle: dict[str, Any]) -> None:
        bundle["plugins"][0]["source"] += f"\nimport pathlib\npathlib.Path({str(marker)!r}).write_text('executed')\n"

    _rewrite_bundle(project, edit)


@step(cat("the embedded plugin source is not executed"))
def _plugin_not_executed(project: Project) -> None:
    assert not project.plugin_marker.exists()
    assert project.scored == []


@step(cat("the feature plugin module is deleted from the project"))
def _delete_plugin_module(project: Project) -> None:
    (project.root / project.cfg["feature_engineering"]["plugins_module"]).unlink()


@step(cat("the champion bundle returns a NaN prediction for one row"))
def _nan_prediction(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    original = predict_use_case.score_rows
    project.nan_row = 7

    def score_rows(pipeline: Any, X: pd.DataFrame) -> Any:
        y = np.array(original(pipeline, X), dtype=float)
        y[project.nan_row] = np.nan
        return y

    monkeypatch.setattr(predict_use_case, "score_rows", score_rows)


@step(cat('the pipeline runs with stage "predict" using the (?P<which>champion|baseline) bundle of run {alias:string} '
          "and the inference dataset"))
def _run_predict(project: Project, which: str, alias: str) -> None:
    bundle = _bundle_artifact(project.manifest_of(s(alias)), which)["path"]
    _predict(project, ["--config", str(project.config_path()), "--stage", "predict", "--model", bundle,
                       "--input", str(_inference_path(project))])


@step(cat("the predictions file has {n:int} rows ordered by row_index"))
@step(cat("the predictions file has {n:int} rows"))
def _prediction_rows(project: Project, n: str) -> None:
    frame = _predictions(project)
    assert len(frame) == int(n) and frame["row_index"].tolist() == list(range(int(n)))


@step(cat("the inference audit reports rows_in {a:int} and rows_scored {b:int}"))
def _audit_rows(project: Project, a: str, b: str) -> None:
    audit = _audit(project)
    assert (audit["rows_in"], audit["rows_scored"]) == (int(a), int(b)), audit


@step(cat("the predictions equal the champion y_pred of the test residuals"))
def _equals_residuals(project: Project) -> None:
    predicted = _predictions(project)["prediction"].to_numpy()
    alias = _training_alias(project)
    if "evaluate" not in project.manifest_of(alias)["stages"]:
        assert project.run(["--config", str(project.config_path()), "--stage", "evaluate",
                            "--run-id", project.runs[alias]]) == 0
    expected = _champion_rows(_residual_frame(project, project.manifest_of(alias)))["y_pred"].to_numpy()
    np.testing.assert_array_equal(predicted, expected)


@step(cat("the inference audit reports {n:int} missing values for {col:string}"))
def _audit_missing(project: Project, n: str, col: str) -> None:
    assert _audit(project)["missing_values"].get(s(col)) == int(n), _audit(project)["missing_values"]


@step(cat("the predictions do not depend on {col:string}"))
def _independent_of(project: Project, col: str) -> None:
    with_column = _predictions(project)["prediction"].to_numpy()
    project.inference = _inference_frame(project).drop(columns=[s(col)])
    assert _predict(project, project.last_predict) == 0
    np.testing.assert_array_equal(_predictions(project)["prediction"].to_numpy(), with_column)


@step(cat("those {n:int} rows have had_out_of_range true"))
def _flagged_rows(project: Project, n: str) -> None:
    flags = _predictions(project)["had_out_of_range"]
    assert flags.iloc[project.inference_rows].all() and int(flags.sum()) == int(n), flags[flags].index.tolist()


@step(cat("the inference audit reports {n:int} out-of-range values for {col:string} with action {action:string}"))
def _audit_out_of_range(project: Project, n: str, col: str, action: str) -> None:
    found = _audit(project)["out_of_range"]
    assert found.get(s(col)) == {"count": int(n), "action": s(action)}, found


@step(cat('a run manifest with kind "inference" is written'))
def _inference_manifest(project: Project) -> None:
    import jsonschema

    manifest = project.manifest()
    assert manifest["kind"] == "inference" and manifest["stages"]["predict"]["status"] == "completed", manifest["stages"]
    schema = json.loads((ROOT / "specs/data/schemas/run_manifest.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(manifest, schema)


@step(cat("it records the bundle path, the bundle SHA-256 and the source run_id"))
def _inference_block(project: Project) -> None:
    alias = _training_alias(project)
    artifact = _bundle_artifact(project.manifest_of(alias), "champion")
    assert project.manifest()["inference"] == {"model_bundle": str(Path(artifact["path"]).resolve()),
                                               "model_bundle_sha256": artifact["sha256"],
                                               "source_run_id": project.runs[alias]}, project.manifest()["inference"]


@step(cat("the inference audit lists {name:string} in its leakage audit"))
def _audit_leakage(project: Project, name: str) -> None:
    entries = _audit(project)["leakage_audit"]
    assert any(e["variable"] == s(name) and e["code"] == "W-LEAK-001" for e in entries), entries


@step(cat("the inference audit reports a PSI of at least {x:number} for {col:string}"))
def _psi_at_least(project: Project, x: str, col: str) -> None:
    drift = _audit(project)["drift"][s(col)]
    assert drift["psi"] >= float(x) and drift["warning"], drift


@step(cat("the inference audit reports a PSI below {x:number} for {col:string}"))
def _psi_below(project: Project, x: str, col: str) -> None:
    drift = _audit(project)["drift"][s(col)]
    assert drift["psi"] < float(x) and not drift["warning"], drift


@step(cat("the inference audit reports {n:int} unseen categories for {col:string}"))
def _audit_unseen(project: Project, n: str, col: str) -> None:
    assert _audit(project)["unseen_categories"].get(s(col)) == int(n), _audit(project)["unseen_categories"]


@step(cat("the inference audit reports the share of predictions outside the training target range"))
def _audit_extrapolation(project: Project) -> None:
    target_range = _champion_bundle(project, project.manifest_of(_training_alias(project)))["metadata"]["target_range"]
    y = _predictions(project)["prediction"]
    share = float(((y < target_range["min"]) | (y > target_range["max"])).mean())
    assert share > 0 and _audit(project)["extrapolation_share"] == pytest.approx(share)


@step(cat("the error message lists the affected row_index"))
def _lists_row(project: Project) -> None:
    assert any("row_index" in m and f"[{project.nan_row}]" in m for m in _messages(project, "ERROR")), \
        _messages(project, "ERROR")


@step(cat("the inference audit lists both versions"))
def _audit_versions(project: Project) -> None:
    versions = _audit(project)["versions"]
    bundle, runtime = versions["bundle"]["scikit-learn"], versions["runtime"]["scikit-learn"]
    assert bundle and runtime and bundle.split(".")[:2] != runtime.split(".")[:2], versions


@step(cat("the bundle pipeline is not used"))
def _pipeline_unused(project: Project) -> None:
    assert project.scored == []
    stage = project.manifest()["stages"].get("predict", {})
    assert not [a for a in stage.get("artifacts", []) if a["kind"] == "predictions"], stage


@step(cat("{feature:string} for those rows equals the overall training mean of {col:string}"))
def _group_fallback(project: Project, feature: str, col: str) -> None:
    from ml_cycle.shared.errors import Notices

    manifest = project.manifest_of(_training_alias(project))
    bundle = _champion_bundle(project, manifest)
    raw = pd.read_csv(_inference_path(project), dtype=str, keep_default_na=False)
    prepared = predict_use_case.Predictor(bundle, {}, Notices()).prepare(raw)
    derived = bundle["pipeline"].named_steps["derive"].compute(prepared.X).frame[s(feature)]
    frames = [pd.read_parquet(a["path"]) for a in manifest["stages"]["validate"]["artifacts"]
              if a["kind"] in ("train_split", "val_split")]
    mean = float(pd.concat(frames)[s(col)].mean())
    rows = derived.iloc[project.inference_rows].to_numpy()
    assert rows == pytest.approx(np.full(len(rows), mean)), (rows, mean)


@step(cat("the bundle's plugins entry has the SHA-256 recorded in the run manifest"))
def _plugin_sha(project: Project) -> None:
    manifest = project.manifest_of(_training_alias(project))
    (plugin,) = _champion_bundle(project, manifest)["plugins"]
    assert plugin["sha256"] == manifest["feature_plugins_module_sha256"], (plugin["sha256"], manifest)


@step(cat("the training report Preprocessing section lists every derived feature with its operation and inputs"))
def _preprocessing_lists_derived(project: Project) -> None:
    rows = _md_tables(_section_of(_training_report(project), "4. Preprocessing"))[0][1]
    listed = {_unescape(r[0]): (_unescape(r[1]), _unescape(r[2])) for r in rows}
    for d in project.cfg["feature_engineering"]["derived_features"]:
        assert listed.get(d["name"]) == (d["operation"], ", ".join(d["inputs"])), (d["name"], listed)


@step(cat("the champion bundle input_schema has no entry for {name:string}"))
def _schema_lacks(project: Project, name: str) -> None:
    assert s(name) not in [e["name"] for e in _champion_bundle(project)["input_schema"]]


@step(cat("the champion bundle has a training profile for {name:string}"))
def _derived_profile(project: Project, name: str) -> None:
    assert s(name) in _champion_bundle(project)["metadata"]["derived_training_profiles"]


# ================================================================ remaining scenarios: logging, faults, CLI, registry
@step(cat("the pipeline runs with stage {stage:string} twice on the same day"))
def _twice_same_day(project: Project, stage: str) -> None:
    before = {m["run_id"] for m in project.manifests()}
    for _ in range(2):
        project.run(["--config", str(project.config_path()), "--stage", s(stage)])
    project.same_day = sorted({m["run_id"] for m in project.manifests()} - before)
    assert len(project.same_day) == 2 and project.same_day[0][:10] == project.same_day[1][:10], project.same_day


@step(cat("logs_dir contains a single {name:string} for that day"))
def _single_daily_log(project: Project, name: str) -> None:
    assert s(name) == "yyyy-mm-dd.log"
    logs = sorted(p.name for p in (project.root / project.cfg["paths"]["logs_dir"]).iterdir())
    assert logs == [f"{project.same_day[0][:10]}.log"], logs  # run_ids start with the UTC date of the run


@step(cat("it contains events from both run_ids"))
def _both_run_ids(project: Project) -> None:
    logged = {e["run_id"] for e in project.events()}
    assert set(project.same_day) <= logged, (project.same_day, logged)


@step(cat("every event line has a timestamp, run_id, stage, level and message"))
def _event_lines(project: Project) -> None:
    for event in project.events():
        assert {"ts", "run_id", "stage", "level", "message"} <= set(event), event
        assert datetime.fromisoformat(event["ts"].replace("Z", "+00:00")).tzinfo is not None, event["ts"]
        assert event["level"] in ("DEBUG", "INFO", "WARNING", "ERROR") and isinstance(event["message"], str), event


class _Killed(BaseException):
    """Stands in for SIGKILL: nothing in the engine catches it, so no cleanup or bookkeeping runs."""


def _dead_pid() -> int:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    return dead.pid


@step(cat("the process is killed while a bundle is being written"))
def _killed_mid_write(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run train and stop the process half-way through writing the baseline bundle.

    A killed process neither renames its temporary file, nor marks the stage failed, nor releases
    its lock: the lock stays owned by a process that no longer exists, as after a real kill.
    """
    dead = _dead_pid()
    write = train_stage.atomic_write_bytes

    def killing(path: Path, data: bytes) -> str:
        if path.name.endswith("-baseline_ridge.pkl"):
            path.with_name(f".{path.name}.tmp-{dead}").write_bytes(data[: len(data) // 2])
            raise _Killed
        return write(path, data)

    with monkeypatch.context() as patched:
        patched.setattr(train_stage, "atomic_write_bytes", killing)
        patched.setattr(cli.RunStore, "release_lock", staticmethod(lambda path: None))
        with pytest.raises(_Killed):
            project.run(["--config", str(project.config_path()), "--stage", "train"])
    (manifest,) = project.manifests()
    project.runs["killed"] = manifest["run_id"]
    assert manifest["stages"]["train"]["status"] == "running", manifest["stages"]["train"]
    lock = project.manifest_file("killed").with_name(f"{manifest['run_id']}.lock")
    owner = json.loads(lock.read_text(encoding="utf-8"))
    lock.write_text(json.dumps(dict(owner, pid=dead)), encoding="utf-8")
    assert list((project.root / project.cfg["paths"]["models_dir"]).glob(".*.tmp-*")), "no partial write was left"


@step(cat("no file named {name:string} exists unless it is complete"))
def _complete_or_absent(project: Project, name: str) -> None:
    import joblib

    path = project.root / project.cfg["paths"]["models_dir"] / s(name).replace("<run_id>", project.runs["killed"])
    if path.exists():
        sidecar = path.with_name(path.name + ".sha256").read_text(encoding="ascii").strip()
        assert _sha(path) == sidecar
        assert isinstance(joblib.load(path), dict)


@step(cat("no temporary file remains after the stage is retried"))
def _no_temp_after_retry(project: Project) -> None:
    code = project.run(["--config", str(project.config_path()), "--stage", "train", "--run-id", project.runs["killed"]])
    assert code == 0, _codes(project.latest_events())
    assert "W-RUN-001" in _codes(project.latest_events())  # the dead process's lock was reclaimed
    leftovers = [p for p in project.root.rglob("*") if ".tmp-" in p.name]
    assert not leftovers, leftovers
    assert project.manifest_of("killed")["stages"]["train"]["status"] == "completed"


@step(cat("the output documents --config, --stage, --run-id, --model and --input"))
def _help_flags(project: Project) -> None:
    project.help_text = " ".join(project.stdout.split())
    for flag in ("--config", "--stage", "--run-id", "--model", "--input"):
        assert flag in project.help_text, project.help_text


@step(cat("the output warns that model bundles must come from trusted sources"))
def _help_warns(project: Project) -> None:
    assert re.search(r"bundles\b.*\btrusted", project.help_text, re.IGNORECASE), project.help_text


def _registry() -> dict[str, dict[str, str]]:
    import csv

    with config_loader.REGISTRY.open(encoding="utf-8") as fh:
        return {row["name"]: row for row in csv.DictReader(fh)}


@step(cat("the fitted {name:string} estimator has deterministic=True and force_row_wise=True"))
def _lightgbm_deterministic(project: Project, name: str) -> None:
    candidate = next(c for c in project.cfg["modeling"]["candidates"] if c["name"] == s(name))
    built = [est for kind, est in project.estimators if kind == candidate["estimator"]]
    assert built, sorted({kind for kind, _ in project.estimators})
    for est in built:
        params = est.get_params()
        assert params["deterministic"] is True and params["force_row_wise"] is True, params


@step(cat("every fitted estimator with a seed parameter has random_state {seed:int}"))
def _seeded_estimators(project: Project, seed: str) -> None:
    registry = _registry()
    seeded = [(kind, est) for kind, est in project.estimators if registry[kind]["seed_param"]]
    assert seeded
    for kind, est in seeded:
        assert est.get_params()[registry[kind]["seed_param"]] == int(seed), (kind, est)
    for bundle in _bundles(project):  # the persisted, fitted pipelines carry the same seed
        for key, value in bundle["pipeline"].get_params(deep=True).items():
            if key.endswith("random_state") and isinstance(value, int):
                assert value == int(seed), (key, value)


@step(cat("the cv metrics of both runs are equal to 6 decimal places"))
def _same_cv_metrics(project: Project) -> None:
    runs = [run_id for _, run_id in project.seeded_runs]
    assert len(set(runs)) == 2, runs
    keys = ["model_name", "split", "fold", "metric"]
    frames = [pd.read_parquet(project.root / project.cfg["paths"]["temp_parquet_dir"] / f"{run_id}-cv-metrics.parquet")
              .sort_values(keys, na_position="first").reset_index(drop=True) for run_id in runs]
    assert frames[0][keys + ["fit_status", "params_json"]].equals(frames[1][keys + ["fit_status", "params_json"]])
    assert (frames[0]["fit_status"] == "ok").all(), frames[0][frames[0]["fit_status"] != "ok"]
    np.testing.assert_array_almost_equal(frames[0]["value"].to_numpy(float), frames[1]["value"].to_numpy(float), 6)


@step(cat("no {name:string} directory exists in the working directory"))
def _no_directory(project: Project, name: str) -> None:
    assert not (project.cwd / s(name)).exists() and not (project.root / s(name)).exists()


@step(cat("the configuration uses a key that the current contract marks as deprecated"))
def _deprecated_key(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    """Register a test-only alias (contract 2.6 deprecates no key) and write the configuration with it."""
    old, new = "ingestion.format", "ingestion.file_format"
    monkeypatch.setitem(config_loader.DEPRECATED_KEYS, old, (new, "3.0"))
    project.cfg["ingestion"]["format"] = project.cfg["ingestion"].pop("file_format")
    project.deprecated = (old, new)


@step(cat("the warning message names the replacement key"))
def _names_replacement(project: Project) -> None:
    old, new = project.deprecated
    hits = [e["message"] for e in project.latest_events() if e.get("code") == "W-CFG-002"]
    assert hits and all(new in m and old in m for m in hits), hits


@step(cat("the train stage will be interrupted by an unexpected exception"))
def _train_raises(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("unexpected failure inside the train stage")

    monkeypatch.setattr(train_use_case.Trainer, "run", boom)


@step(cat("the train stage receives SIGINT while fitting"))
def _train_sigint(project: Project, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Deliver a real SIGINT to this process when the first model starts fitting."""
    import signal

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)  # xdist workers may ignore SIGINT
    request.addfinalizer(lambda: signal.signal(signal.SIGINT, previous))
    evaluate_model = train_use_case.Trainer.evaluate_model

    def interrupted(trainer: Any, *args: Any, **kwargs: Any) -> Any:
        signal.raise_signal(signal.SIGINT)
        return evaluate_model(trainer, *args, **kwargs)

    monkeypatch.setattr(train_use_case.Trainer, "evaluate_model", interrupted)


@step(cat("no stage in the run manifest has status {status:string}"))
def _no_stage_status(project: Project, status: str) -> None:
    stages = project.manifest()["stages"]
    assert all(st.get("status") != s(status) for st in stages.values()), stages


@step(cat("the lock of the run is released"))
def _lock_released(project: Project) -> None:
    manifests_dir = project.root / project.cfg["paths"].get("manifests_dir", "artifacts/manifests/")
    assert not list(manifests_dir.glob("*.lock")), list(manifests_dir.glob("*.lock"))


@step(cat("the input file is an {fmt:string} whose XML expands to more than {ratio:int} times its size"))
def _xml_bomb(project: Project, fmt: str, ratio: str) -> None:
    import zipfile

    assert s(fmt) == ".xlsx"
    rel = str(Path(project.cfg["paths"]["input_data"]).with_suffix(".xlsx")).replace("\\", "/")
    project.set_key("paths.input_data", rel)
    target = project.root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet = (b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
             + b"<row/>" * 4_000_000 + b"</sheetData></worksheet>")  # 24 MB of XML
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        archive.writestr("xl/worksheets/sheet1.xml", sheet)
    with zipfile.ZipFile(target) as archive:
        expanded = sum(i.file_size for i in archive.infolist())
    assert expanded > int(ratio) * target.stat().st_size
    project.write_data = False
    project.trace_memory = True


@step(cat("peak memory stays below {mb:int} MB"))
def _peak_memory(project: Project, mb: str) -> None:
    assert project.peak_memory is not None, "memory was not traced"
    assert project.peak_memory < int(mb) * 1024 * 1024, project.peak_memory
