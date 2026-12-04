"""Command-line adapter: argument handling, run lifecycle and exit codes (spec §2.1–2.5).

This engine version implements every stage: validate, eda, train and evaluate in training runs, with run
continuation (``--run-id``, FR-RUN-03), and predict in separate inference runs (``kind: inference``, §8.3).
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ml_cycle.adapters.inbound.eda_stage import run_eda_stage
from ml_cycle.adapters.inbound.evaluate_stage import run_evaluate_stage
from ml_cycle.adapters.inbound.predict_stage import run_predict_stage
from ml_cycle.adapters.inbound.train_stage import run_train_stage
from ml_cycle.adapters.outbound.files import (
    atomic_write_bytes,
    atomic_write_parquet,
    read_dataset,
    sha256_file,
)
from ml_cycle.adapters.outbound.run_store import (
    RunStore,
    check_manifest_version,
    new_manifest,
    verified_artifacts,
)
from ml_cycle.core.use_cases.validate import run_validate
from ml_cycle.shared.config.loader import LoadedConfig, load_config
from ml_cycle.shared.errors import EXIT_OK, Finding, Notices, PipelineError, exit_code_for
from ml_cycle.shared.telemetry import DailyLog, console

STAGES = ("validate", "eda", "train", "evaluate", "predict", "all")
STAGE_SEQUENCE = {"validate": ["validate"], "eda": ["validate", "eda"], "train": ["validate", "train"],
                  "all": ["validate", "eda", "train", "evaluate"], "predict": ["predict"]}
PREREQUISITE = {"eda": "validate", "train": "validate", "evaluate": "train"}  # stages a --run-id may continue
CLI_NOTICES = ("W-CLI-001",)  # notices of the invocation itself, as opposed to configuration validation
TRUSTED_BUNDLES = "Model bundles are executable code: only load bundles from trusted storage."


class UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise UsageError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="python -m ml_cycle.cli", description="Spec-driven regression pipeline.", epilog=TRUSTED_BUNDLES)
    parser.add_argument("--config", type=Path, help="path to pipeline_config.yaml")
    parser.add_argument("--stage", choices=STAGES, help="overrides project.execution_mode")
    parser.add_argument("--run-id", help="continue an existing run")
    parser.add_argument("--model", type=Path, help="model bundle for the predict stage")
    parser.add_argument("--input", type=Path, help="inference dataset for the predict stage")
    return parser


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _flag_problem(mode: str, run_id: str | None) -> str | None:
    if run_id and mode in ("validate", "all", "predict"):
        return f"--run-id cannot be combined with mode {mode}"
    if mode == "evaluate" and not run_id:
        return "mode evaluate needs --run-id of a trained run"
    return None


def _predict_problem(cfg: dict[str, Any], model: Path | None, input_data: Path | None) -> str | None:
    prediction = cfg.get("prediction") or {}
    missing = [flag for flag, given, key in (("--model", model, "model_bundle"), ("--input", input_data, "input_data"))
               if given is None and not prediction.get(key)]
    return f"mode predict needs {' and '.join(missing)} (or prediction.model_bundle / prediction.input_data)" \
        if missing else None


class _Writer:
    """ArtifactWriter that stores Parquet files atomically and records them in the stage entry."""

    def __init__(self, directory: Path, run_id: str, stage_entry: dict[str, Any]) -> None:
        self.directory, self.run_id, self.entry = directory, run_id, stage_entry

    def write_frame(self, kind: str, name: str, frame: pd.DataFrame, metadata: dict[str, Any] | None = None) -> None:
        path = self.directory / f"{self.run_id}-{name}.parquet"
        digest = atomic_write_parquet(path, frame, metadata, directory=self.directory)
        self.entry.setdefault("artifacts", []).append({"kind": kind, "path": str(path), "sha256": digest})

    def write_text(self, kind: str, path: Path, text: str, *, directory: Path) -> None:
        digest = atomic_write_bytes(path, text.encode("utf-8"), directory=directory)
        self.entry.setdefault("artifacts", []).append({"kind": kind, "path": str(path), "sha256": digest})


def _usage_failure(log: DailyLog, message: str) -> int:
    log.finding(Finding("E-CLI-001", message))
    return exit_code_for("E-CLI-001")


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the process exit code (FR-CLI-03)."""
    if not logging.getLogger().handlers and not console.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        console.addHandler(handler)
        console.setLevel(logging.INFO)
    parser = build_parser()
    fallback_log = DailyLog(Path.cwd() / "logs")
    try:
        args = parser.parse_args(argv)
    except UsageError as exc:
        return _usage_failure(fallback_log, f"{exc}\n{parser.format_usage()}")
    except SystemExit as exc:  # --help printed the module contract; main returns exit codes, it never exits
        return int(exc.code or 0)
    if args.config is None:
        return _usage_failure(fallback_log, "--config is required")
    config_log = DailyLog(args.config.resolve().parent / "logs")
    if args.stage and (problem := _flag_problem(args.stage, args.run_id)):
        return _usage_failure(config_log, problem)
    try:
        loaded = load_config(args.config, inference=args.stage == "predict")
    except PipelineError as exc:
        for finding in exc.findings:
            config_log.finding(finding, stage="validate")
        return exit_code_for(exc.code)
    log = DailyLog(loaded.paths["logs_dir"])
    mode = args.stage or loaded.cfg["project"]["execution_mode"]
    if problem := _flag_problem(mode, args.run_id):
        return _usage_failure(log, problem)
    if mode == "predict" and (problem := _predict_problem(loaded.cfg, args.model, args.input)):
        return _usage_failure(log, problem)
    if args.stage and args.stage != loaded.cfg["project"]["execution_mode"]:
        loaded.notices.add("W-CLI-001", f"--stage {args.stage} overrides execution_mode {loaded.cfg['project']['execution_mode']}",
                           stage=args.stage, execution_mode=loaded.cfg["project"]["execution_mode"])
    with _sigterm_as_interrupt():
        if args.run_id:
            return _run_continue(loaded, mode, args.run_id, log)
        return _run_new(loaded, mode, log, {"model": args.model, "input_data": args.input})


def _interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


@contextmanager
def _sigterm_as_interrupt() -> Iterator[None]:
    """Treat SIGTERM like SIGINT while stages run: the stage fails with E-RUN-005, exit 130 (NFR-OPS-03)."""
    try:
        previous = signal.signal(signal.SIGTERM, _interrupt)
    except ValueError:  # signal handlers can only be installed from the main thread
        previous = None
    try:
        yield
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def _run_new(loaded: LoadedConfig, mode: str, log: DailyLog, invocation: dict[str, Any]) -> int:
    """Create a run and execute the mode's stages. A predict run is an inference run (kind ``inference``):
    configuration notices concern training, so only the invocation's own notices are carried into it."""
    cfg = loaded.cfg
    store = RunStore(loaded.paths["manifests_dir"])
    notices = loaded.notices
    if mode == "predict":
        notices = Notices()
        notices.items += [f for f in loaded.notices.items if f.code in CLI_NOTICES]
    try:
        manifest = new_manifest(
            project_name=cfg["project"]["name"], config_sha256=loaded.sha256, resolved_config=cfg,
            custom_metrics_sha256=loaded.module_hashes.get("custom_metrics_module"),
            feature_plugins_sha256=loaded.module_hashes.get("plugins_module"))
        if mode == "predict":
            manifest["kind"] = "inference"
        run_id = store.create_run(manifest)
        manifest = store.load(run_id)
        lock = store.acquire_lock(run_id, notices)
    except PipelineError as exc:
        for finding in exc.findings:
            log.finding(finding)
        return exit_code_for(exc.code)
    return _execute(loaded, store, manifest, STAGE_SEQUENCE[mode], notices, log, lock, invocation)


def _run_continue(loaded: LoadedConfig, stage: str, run_id: str, log: DailyLog) -> int:
    """Resolve an existing run and execute one more stage in it (FR-RUN-03, FR-RUN-04, FR-VER-03).

    Resolution failures write nothing to the run: its manifest and artifacts stay as they were.
    Configuration notices were recorded by the run's validate stage, so only the invocation's own
    notices (W-CLI-001, W-RUN-001) are carried into the continued stage.
    """
    store = RunStore(loaded.paths["manifests_dir"])
    notices = Notices()
    notices.items += [f for f in loaded.notices.items if f.code in CLI_NOTICES]
    lock = None
    try:
        check_manifest_version(store.load(run_id))
        lock = store.acquire_lock(run_id, notices)
        manifest = store.load(run_id)  # re-read under the lock: another invocation may have just finished
        check_manifest_version(manifest)
        _check_continuation(manifest, stage, loaded.sha256)
    except PipelineError as exc:
        RunStore.release_lock(lock)
        known = run_id if lock is not None else None
        for finding in notices.items + exc.findings:
            log.finding(finding, run_id=known, stage=stage)
        return exit_code_for(exc.code)
    return _execute(loaded, store, manifest, [stage], notices, log, lock)


def _check_continuation(manifest: dict[str, Any], stage: str, config_sha256: str) -> None:
    """Guards of RESOLVE_RUN for a continued run (specs/behavior/state-machines/pipeline-lifecycle.md)."""
    run_id, stages = manifest["run_id"], manifest.get("stages", {})
    if manifest.get("kind") != "training":
        raise PipelineError.of("E-RUN-002", f"run {run_id} is an {manifest.get('kind')} run and cannot be continued")
    if manifest.get("config_sha256") != config_sha256:
        raise PipelineError.of(
            "E-RUN-003", f"the configuration differs from the one run {run_id} was created with; "
            "start a new run, or express training-time changes as HITL overrides",
            expected_sha256=manifest.get("config_sha256"), actual_sha256=config_sha256)
    status = stages.get(stage, {}).get("status")
    if status in ("completed", "skipped"):
        raise PipelineError.of("E-RUN-001", f"stage {stage} of run {run_id} is already {status}; "
                               "completed stages are immutable, start a new run instead", status=status)
    prerequisite = PREREQUISITE[stage]
    if (found := stages.get(prerequisite, {}).get("status")) != "completed":
        raise PipelineError.of("E-RUN-002", f"stage {stage} needs stage {prerequisite} of run {run_id} completed "
                               f"(it is {found or 'not started'})", prerequisite=prerequisite, status=found)


@dataclass
class _StageContext:
    stage: str
    loaded: LoadedConfig
    manifest: dict[str, Any]
    entry: dict[str, Any]
    notices: Notices
    log: DailyLog
    invocation: dict[str, Any]

    @property
    def run_id(self) -> str:
        return str(self.manifest["run_id"])


def _execute(loaded: LoadedConfig, store: RunStore, manifest: dict[str, Any], stages: list[str],
             first_notices: Notices, log: DailyLog, lock: Path, invocation: dict[str, Any] | None = None) -> int:
    """Run stages in order, keeping the manifest current; always leaves no stage running and the lock released."""
    stage, notices = stages[0], first_notices
    try:
        for index, stage in enumerate(stages):
            notices = first_notices if index == 0 else Notices()
            if stage == "train" and "eda" not in manifest["stages"]:
                manifest["stages"]["eda"] = {"status": "skipped"}
            # A retried failed stage starts from a fresh entry; its files are rewritten under the same names.
            entry: dict[str, Any] = {"status": "running", "started_at": _now(), "artifacts": [], "errors": [],
                                     "warnings": []}
            manifest["stages"][stage] = entry
            store.save(manifest)
            STAGE_RUNNERS[stage](_StageContext(stage, loaded, manifest, entry, notices, log, invocation or {}))
            entry.update(status="completed", finished_at=_now(), warnings=notices.codes())
            for finding in notices.items:
                log.finding(finding, run_id=manifest["run_id"], stage=stage)
            store.save(manifest)
            log.event("INFO", f"stage {stage} completed", run_id=manifest["run_id"], stage=stage)
        return EXIT_OK
    except PipelineError as exc:
        return _fail(store, manifest, stage, notices, exc.findings, log)
    except KeyboardInterrupt:
        return _fail(store, manifest, stage, notices, [Finding("E-RUN-005", f"interrupted during stage {stage}")], log)
    except Exception as exc:  # anything else is an internal error (FR-RUN-05)
        finding = Finding("E-INT-001", f"{exc.__class__.__name__}: {exc}", {"traceback": traceback.format_exc()})
        return _fail(store, manifest, stage, notices, [finding], log)
    finally:
        RunStore.release_lock(lock)


def _stage_validate(ctx: _StageContext) -> None:
    input_path = ctx.loaded.paths["input_data"]
    if input_path.is_file():
        ctx.manifest["dataset_sha256"] = sha256_file(input_path)
    raw = read_dataset(input_path, ctx.loaded.cfg["ingestion"])
    summary = run_validate(raw, ctx.loaded.cfg, ctx.notices,
                           _Writer(ctx.loaded.paths["temp_parquet_dir"], ctx.run_id, ctx.entry))
    ctx.log.event("INFO", "ingestion summary", run_id=ctx.run_id, stage="validate",
                  context={"rows_in": summary.rows_in, "rows_out": summary.rows_out,
                           "missing": summary.missing, "out_of_range": summary.out_of_range})


def stage_inputs(stage: str, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Verify and return the upstream artifacts a stage reads on entry (state machine, FR-RUN-02).

    The Test partition is read only by evaluate, or by eda when ``analytic_eda.include_test_rows`` is set.
    Model bundles are not hash-checked here: evaluate loads them through the SEC-01 sidecar check first
    (E-SEC-002) and compares them with the manifest afterwards.
    """
    if stage in ("eda", "train"):
        include_test = stage == "eda" and manifest["resolved_config"].get("analytic_eda", {}).get("include_test_rows")
        return verified_artifacts(manifest, "validate", ["train_split"] + (["test_split"] if include_test else []),
                                  optional=["val_split"])
    if stage == "evaluate":
        bundles = [a for a in manifest["stages"].get("train", {}).get("artifacts", []) if a["kind"] == "model_bundle"]
        return (verified_artifacts(manifest, "validate", ["test_split", "train_split"], optional=["val_split"])
                + verified_artifacts(manifest, "train", ["cv_metrics"]) + bundles)
    return []


def _stage_eda(ctx: _StageContext) -> None:
    inputs = stage_inputs("eda", ctx.manifest)
    run_eda_stage(ctx.loaded, ctx.manifest, ctx.entry, ctx.notices, ctx.log, inputs,
                  _Writer(ctx.loaded.paths["temp_parquet_dir"], ctx.run_id, ctx.entry))


def _stage_train(ctx: _StageContext) -> None:
    inputs = stage_inputs("train", ctx.manifest)
    run_train_stage(ctx.loaded, ctx.manifest, ctx.entry, ctx.notices, ctx.log, inputs,
                    _Writer(ctx.loaded.paths["temp_parquet_dir"], ctx.run_id, ctx.entry))


def _stage_evaluate(ctx: _StageContext) -> None:
    inputs = stage_inputs("evaluate", ctx.manifest)
    run_evaluate_stage(ctx.loaded, ctx.manifest, ctx.entry, ctx.notices, ctx.log, inputs,
                       _Writer(ctx.loaded.paths["temp_parquet_dir"], ctx.run_id, ctx.entry))


def _stage_predict(ctx: _StageContext) -> None:
    run_predict_stage(ctx.loaded, ctx.manifest, ctx.entry, ctx.notices, ctx.log,
                      _Writer(ctx.loaded.paths["temp_parquet_dir"], ctx.run_id, ctx.entry),
                      ctx.invocation.get("model"), ctx.invocation.get("input_data"))


STAGE_RUNNERS: dict[str, Callable[[_StageContext], None]] = {
    "validate": _stage_validate, "eda": _stage_eda, "train": _stage_train,
    "evaluate": _stage_evaluate, "predict": _stage_predict,
}


def _fail(store: RunStore, manifest: dict[str, Any], stage: str, notices: Notices, findings: list[Finding],
          log: DailyLog) -> int:
    run_id = manifest["run_id"]
    for finding in notices.items:
        log.finding(finding, run_id=run_id, stage=stage)
    for finding in findings:
        log.finding(finding, run_id=run_id, stage=stage)
    if stage in manifest["stages"]:
        manifest["stages"][stage].update(status="failed", finished_at=_now(), warnings=notices.codes(),
                                         errors=list(dict.fromkeys(f.code for f in findings)))
    store.save(manifest)
    return exit_code_for(findings[0].code)


if __name__ == "__main__":
    raise SystemExit(main())
