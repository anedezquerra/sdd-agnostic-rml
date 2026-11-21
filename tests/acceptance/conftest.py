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
import sys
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
from synthetic import make_synthetic_regression, write_dataset  # noqa: E402

from ml_cycle.adapters.inbound import cli  # noqa: E402
from ml_cycle.adapters.outbound import run_store  # noqa: E402
from ml_cycle.shared.config.loader import parse_yaml  # noqa: E402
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
        rng = np.random.default_rng(abs(hash(col)) % (2**32))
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
        try:
            code = cli.main(argv)
        finally:
            os.chdir(previous)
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


@step(cat("the column {col:string} is missing in {n:int} (row|rows)"))
def _missing_rows(project: Project, col: str, n: str) -> None:
    rows = project.pick_rows(s(col), int(n))
    project.data()[s(col)] = project.data()[s(col)].astype(object)
    project.data().loc[rows, s(col)] = ""


@step(cat("the column {col:string} is missing in {pct:number} of rows"))
def _missing_pct(project: Project, col: str, pct: str) -> None:
    _missing_rows(project, col, str(int(round(len(project.data()) * float(pct.rstrip("%")) / 100))))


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
    assert hits, f"{s(code)} not recorded; logged {_codes(project.latest_events())}"
    if project.manifests():
        stage = project.manifest()["stages"].get("validate", {})
        assert s(code) in stage.get("warnings", []) + stage.get("errors", []), stage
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
@step(cat("the run manifest records stage {stage:string} as {status:string} with error {code:string}"))
@step(cat("the run manifest records stage {stage:string} as {status:string}"))
def _stage_status(project: Project, stage: str, status: str, code: str | None = None) -> None:
    entry = project.manifest()["stages"][s(stage)]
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


# ================================================================ cross-cutting fixtures
@pytest.fixture(autouse=True)
def _block_network(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    project.connections = []

    def refuse(self: socket.socket, address: Any) -> None:
        project.connections.append(address)
        raise OSError("network access is not allowed in acceptance tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
