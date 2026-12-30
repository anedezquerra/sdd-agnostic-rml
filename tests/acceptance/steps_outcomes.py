"""Actions and shared outcome steps: status, codes, runs, manifests, files and partitions."""

from __future__ import annotations

import copy
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from harness import (
    Project,
    _codes,
    _index_form,
    _messages,
    _rows_of,
    _summary,
    cat,
    lit,
    s,
)
from pytest_bdd import step
from sklearn.model_selection import train_test_split

from ml_cycle.adapters.outbound import run_store
from ml_cycle.shared.config.loader import parse_yaml
from ml_cycle.shared.errors import exit_code_for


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


@step(cat("the (error|warning) message names {first:string} and {second:string}"))
@step(cat("the (error|warning) message names {first:string}"))
def _message_names(project: Project, first: str, second: str | None = None) -> None:
    messages = [e["message"] for e in project.latest_events() if e["level"] in ("ERROR", "WARNING")]
    for expected in [s(first)] + ([s(second)] if second else []):
        forms = {expected, _index_form(project, expected)}
        assert any(f in m for m in messages for f in forms), f"{forms} not named in {messages}"


@step(cat("the share of {label:string} rows in the test partition and in every CV fold is within {points:int} "
          "percentage points of the full dataset"))
def _class_shares(project: Project, label: str, points: str) -> None:
    target = next(v["name"] for v in project.cfg["variables"] if v["dependency"] == "dependent")
    train, test = project.artifact("train"), project.artifact("test")
    share = (project.snapshot()[target] == s(label)).mean()
    parts = [test, *(rows for _, rows in train.groupby("_cv_fold"))]
    assert len(parts) == 1 + project.cfg["partitioning"]["cv_strategy"]["n_splits"]
    shares = [(rows[target] == s(label)).mean() for rows in parts]
    assert all(abs(found - share) <= int(points) / 100 for found in shares), (share, shares)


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
