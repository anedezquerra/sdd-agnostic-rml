"""Setup steps for datasets and earlier runs."""

from __future__ import annotations

import copy
import json
import os
import shutil
import socket
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from harness import (
    Project,
    _held_ids,
    cat,
    lit,
    s,
)
from pytest_bdd import step
from synthetic import make_synthetic_classification, make_synthetic_regression

from ml_cycle.adapters.outbound import run_store


# ================================================================ setup: data
@step(cat("the synthetic regression dataset with {n:int} rows and {g:int} groups in {col:string}"))
@step(cat("the synthetic regression dataset with {n:int} rows"))
@step(cat("the synthetic regression dataset"))
def _dataset(project: Project, n: str = "1000", g: str = "50", col: str = '"entity_group_id"') -> None:
    project.frame = make_synthetic_regression(int(n), int(g))


@step(cat("the synthetic binary dataset"))
def _binary_dataset(project: Project) -> None:
    project.frame = make_synthetic_classification().drop(columns=["quality_grade"])


@step(cat("only {n:int} row has the {col:string} label {label:string}"))
def _rare_label(project: Project, n: str, col: str, label: str) -> None:
    frame = project.data()
    other = next(x for x in sorted(frame[s(col)].unique()) if x != s(label))
    frame[s(col)] = other
    frame.loc[project.pick_rows(s(col), int(n)), s(col)] = s(label)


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
