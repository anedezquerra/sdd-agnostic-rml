"""Harness for the acceptance scenarios: catalogue-syntax parsers, the per-scenario `Project`,
spies, fixtures and helpers shared by the step modules (steps_*.py).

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
from pytest_bdd import parsers
from ruamel.yaml import YAML
from synthetic import make_inference_frame, make_synthetic_regression, write_dataset

from ml_cycle.adapters.inbound import cli, evaluate_stage, train_stage
from ml_cycle.adapters.outbound import bundles as bundle_loader
from ml_cycle.core.use_cases import predict as predict_use_case
from ml_cycle.core.use_cases import train as train_use_case
from ml_cycle.shared.config import loader as config_loader
from ml_cycle.shared.config.loader import parse_yaml

ROOT = Path(__file__).resolve().parents[2]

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


def _marker_module(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("from pathlib import Path\nPath(__file__).with_name('imported.marker').write_text('x')\n"
                    "def asymmetric_underprediction_penalty(y_true, y_pred, **kw):\n    return 0.0\n", encoding="utf-8")


# ================================================================ outcomes: status and codes
def _codes(events: list[dict[str, Any]]) -> list[str]:
    return [e["code"] for e in events if e.get("code")]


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


# ================================================================ outcomes: data and partitions
def _rows_of(frame: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    return frame[frame["record_id"].astype(str).isin(ids)]


def _summary(project: Project) -> dict[str, Any]:
    return next(e["context"] for e in reversed(project.latest_events()) if e["message"] == "ingestion summary")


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


# ================================================================ train stage: actions
def _seeded_run(project: Project, stage: str, seed: int | None) -> None:
    if seed is not None:
        project.set_key("project.random_state", seed)
    project.run(["--config", str(project.config_path()), "--stage", s(stage)])
    project.__dict__.setdefault("seeded_runs", []).append((int(project.cfg["project"]["random_state"]),
                                                           project.manifest()["run_id"]))


def _enabled_models(project: Project) -> list[str]:
    return [project.cfg["modeling"]["baseline"]["name"]] + [c["name"] for c in project.cfg["modeling"]["candidates"]
                                                            if c.get("enabled", True)]


def _fitted_names(project: Project) -> list[str]:
    return list(_result(project).feature_names)


# ---------------------------------------------------------------- derived features and plugins
def _derive(project: Project) -> Any:
    return _result(project).persisted[0].pipeline.named_steps["derive"]


def _train_rows(project: Project) -> pd.DataFrame:
    return _partition(project, "train")


def _plugin_calls(project: Project, call: str) -> list[dict[str, Any]]:
    calls = [c for c in project.plugin_calls if c["call"] == s(call)]
    assert calls, f"no call to {s(call)} recorded"
    return calls


def _training_row_sets(project: Project) -> list[set[int]]:
    result = _result(project)
    return [set(sp.train_rows) for sp in result.splits] + [set(range(result.rows_used))]


def _schema_entry(project: Project, name: str) -> dict[str, Any]:
    return next(e for e in _bundles(project)[0]["input_schema"] if e["name"] == name)


# ---------------------------------------------------------------- partitions
def _parts(project: Project, run_id: str | None = None) -> dict[str, pd.DataFrame]:
    run_id = run_id or project.manifest()["run_id"]
    temp = project.root / project.cfg["paths"]["temp_parquet_dir"]
    return {name: pd.read_parquet(temp / f"{run_id}-{name}.parquet") for name in ("train", "val", "test")
            if (temp / f"{run_id}-{name}.parquet").is_file()}


def _unit_count(frame: pd.DataFrame, unit: str) -> int:
    return frame["entity_group_id"].nunique() if unit == "groups" else len(frame)


def _assignment(project: Project, run_id: str) -> dict[str, str]:
    return {rid: name for name, f in _parts(project, run_id).items() for rid in f["record_id"]}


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


# ---------------------------------------------------------------- eda outcomes
def _matches(actual: Any, expected: Any) -> bool:
    if expected is None:
        return actual is None or (not isinstance(actual, (list, np.ndarray)) and pd.isna(actual))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return actual is not None and not pd.isna(actual) and float(actual) == pytest.approx(float(expected))
    return bool(actual == expected)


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


_RENDERINGS = {"a hexbin with a regression line": "hexbin_regression",
               "a boxplot with a subsampled strip layer": "boxplot_subsampled_strip",
               "a hexbin per facet": "hexbin_per_facet"}


_ARTIFACT_DIRS = {"figure": "figures_dir", "eda_report": "reports_dir", "training_report": "reports_dir",
                  "model_bundle": "models_dir"}


# ---------------------------------------------------------------- winsorization and HITL outcomes
def _champion(project: Project) -> dict[str, Any]:
    import joblib

    (artifact,) = [a for a in _train_artifacts(project, "model_bundle") if a["role"] in ("champion", "baseline_champion")]
    return joblib.load(artifact["path"])


def _winsorizer(project: Project) -> Any:
    return _champion(project)["pipeline"].named_steps["preprocess"].fitted("sensor_temp_c").named_steps["winsorize"]


def _write_hitl(project: Project, text: str) -> None:
    """Write to paths.hitl_overrides; before any run exists, first point that key at hitl_overrides.yaml."""
    if not project.runs and not project.cfg["paths"].get("hitl_overrides"):
        project.set_key("paths.hitl_overrides", "hitl_overrides.yaml")
    path = project.root / (project.cfg["paths"].get("hitl_overrides") or "hitl_overrides.yaml")
    path.write_text(text, encoding="utf-8")
    project.hitl_file = path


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


def _hitl_rows(project: Project) -> list[list[str]]:
    section = _training_report(project).split("## 2. HITL Overrides", 1)[1].split("\n## ", 1)[0]
    rows = [[c.strip() for c in line.strip().strip("|").split(" | ")] for line in section.splitlines() if line.startswith("|")]
    return rows[2:]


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


def _ci_column(project: Project, manifest: dict[str, Any] | None = None) -> dict[str, str]:
    table = _metrics_table(project, manifest)
    (column,) = [h for h in next(iter(table.values())) if h.endswith(" CI")]
    return {metric: row[column] for metric, row in table.items()} | {"__header__": column}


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


def _test_ids_after(project: Project, edit: Any) -> set[Any]:
    """Apply an edit to the Test rows and check that the Test partition is unchanged by it."""
    held = _held_ids(project)
    edit(held)
    assert _held_ids(project) == held, "the edit moved rows between partitions"
    return held


def _test_partition(project: Project, manifest: dict[str, Any] | None = None) -> pd.DataFrame:
    (test,) = [a for a in (manifest or project.manifest())["stages"]["validate"]["artifacts"] if a["kind"] == "test_split"]
    return pd.read_parquet(test["path"])


def _worst(project: Project) -> tuple[list[str], list[list[str]]]:
    return _md_tables(_section_of(_eval_report(project), "4. Worst Errors"))[0]


def _champion_artifact(manifest: dict[str, Any]) -> dict[str, Any]:
    (artifact,) = [a for a in manifest["stages"]["train"]["artifacts"]
                   if a["kind"] == "model_bundle" and a["role"] in ("champion", "baseline_champion")]
    return artifact


def _two_runs(project: Project) -> list[tuple[Project, dict[str, Any]]]:
    twin = getattr(project, "twin", None)
    if twin is not None:
        return [(project, project.manifest()), (twin, twin.manifest())]
    return [(project, m) for m in project.manifests()[-2:]]


def _test_metrics(project: Project, manifest: dict[str, Any]) -> dict[str, float]:
    from ml_cycle.core.domain.metrics import builtin_score

    rows = _champion_rows(_residual_frame(project, manifest))
    p = len(_champion_bundle(project, manifest)["metadata"]["feature_names"])
    return {m: builtin_score(m, rows["y_true"], rows["y_pred"], n_features=p).value
            for m in project.cfg["evaluation"]["builtin_metrics"]}


def _reports(project: Project, manifest: dict[str, Any] | None = None) -> dict[str, Path]:
    manifest = manifest or project.manifest()
    kinds = {"eda_report": "eda", "training_report": "training", "evaluation_report": "evaluation"}
    return {kinds[a["kind"]]: Path(a["path"]) for st in manifest["stages"].values() for a in st.get("artifacts", [])
            if a["kind"] in kinds}


HEADER_FIELDS = ["Run ID", "Stage", "Generated (UTC)", "Engine version", "Config version", "Config SHA-256",
                 "Dataset SHA-256", "HITL overrides SHA-256"]


def joblib_load(path: str) -> Any:
    import joblib

    return joblib.load(path)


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


class _Killed(BaseException):
    """Stands in for SIGKILL: nothing in the engine catches it, so no cleanup or bookkeeping runs."""


def _dead_pid() -> int:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    return dead.pid


def _registry() -> dict[str, dict[str, str]]:
    import csv

    with config_loader.REGISTRY.open(encoding="utf-8") as fh:
        return {row["name"]: row for row in csv.DictReader(fh)}
