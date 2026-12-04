"""Operations steps: logging, faults, CLI and the estimator registry."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from harness import (
    Project,
    _bundles,
    _codes,
    _dead_pid,
    _Killed,
    _registry,
    _sha,
    cat,
    s,
)
from pytest_bdd import step

from ml_cycle.adapters.inbound import cli, train_stage
from ml_cycle.core.use_cases import train as train_use_case
from ml_cycle.shared.config import loader as config_loader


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


@step(cat("the process is killed while a bundle is being written"))
def _killed_mid_write(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run train and stop the process half-way through writing the baseline bundle.

    A killed process neither renames its temporary file, nor marks the stage failed, nor releases
    its lock: the lock stays owned by a process that no longer exists, as after a real kill.
    """
    dead = _dead_pid()
    write = train_stage.atomic_write_bytes

    def killing(path: Path, data: bytes, *, directory: Path) -> str:
        if path.name.endswith("-baseline_ridge.pkl"):
            path.with_name(f".{path.name}.tmp-{dead}").write_bytes(data[: len(data) // 2])
            raise _Killed
        return write(path, data, directory=directory)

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
