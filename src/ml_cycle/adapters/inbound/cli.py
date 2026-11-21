"""Command-line adapter: argument handling, run lifecycle and exit codes (spec §2.1–2.5).

This engine version implements the validate stage. Modes that need later stages run validate
first and then stop with E-INT-001 naming the stage that is not implemented yet.
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ml_cycle.adapters.outbound.files import atomic_write_parquet, read_dataset, sha256_file
from ml_cycle.adapters.outbound.run_store import RunStore, new_manifest
from ml_cycle.core.use_cases.validate import run_validate
from ml_cycle.shared.config.loader import LoadedConfig, load_config
from ml_cycle.shared.errors import EXIT_OK, Finding, Notices, PipelineError, exit_code_for
from ml_cycle.shared.telemetry import DailyLog, console

STAGES = ("validate", "eda", "train", "evaluate", "predict", "all")
STAGE_SEQUENCE = {"validate": ["validate"], "eda": ["validate", "eda"], "train": ["validate", "train"],
                  "all": ["validate", "eda", "train", "evaluate"], "predict": ["predict"]}
IMPLEMENTED = {"validate"}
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


class _Writer:
    """ArtifactWriter that stores Parquet files atomically and records them in the stage entry."""

    def __init__(self, directory: Path, run_id: str, stage_entry: dict[str, Any]) -> None:
        self.directory, self.run_id, self.entry = directory, run_id, stage_entry

    def write_frame(self, kind: str, name: str, frame: pd.DataFrame) -> None:
        path = self.directory / f"{self.run_id}-{name}.parquet"
        atomic_write_parquet(path, frame)
        self.entry.setdefault("artifacts", []).append({"kind": kind, "path": str(path), "sha256": sha256_file(path)})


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
    if args.config is None:
        return _usage_failure(fallback_log, "--config is required")
    config_log = DailyLog(args.config.resolve().parent / "logs")
    if args.stage and (problem := _flag_problem(args.stage, args.run_id)):
        return _usage_failure(config_log, problem)
    try:
        loaded = load_config(args.config)
    except PipelineError as exc:
        for finding in exc.findings:
            config_log.finding(finding, stage="validate")
        return exit_code_for(exc.code)
    log = DailyLog(loaded.paths["logs_dir"])
    mode = args.stage or loaded.cfg["project"]["execution_mode"]
    if problem := _flag_problem(mode, args.run_id):
        return _usage_failure(log, problem)
    if args.stage and args.stage != loaded.cfg["project"]["execution_mode"]:
        loaded.notices.add("W-CLI-001", f"--stage {args.stage} overrides execution_mode {loaded.cfg['project']['execution_mode']}",
                           stage=args.stage, execution_mode=loaded.cfg["project"]["execution_mode"])
    if args.run_id:
        log.finding(Finding("E-INT-001", f"continuing runs (mode {mode}) is not implemented in this engine version"))
        return exit_code_for("E-INT-001")
    return _run_new(loaded, mode, log)


def _run_new(loaded: LoadedConfig, mode: str, log: DailyLog) -> int:
    cfg, paths = loaded.cfg, loaded.paths
    store = RunStore(paths["manifests_dir"])
    try:
        run_id = store.create_run(new_manifest(
            project_name=cfg["project"]["name"], config_sha256=loaded.sha256, resolved_config=cfg,
            custom_metrics_sha256=loaded.module_hashes.get("custom_metrics_module"),
            feature_plugins_sha256=loaded.module_hashes.get("plugins_module")))
    except PipelineError as exc:
        for finding in exc.findings:
            log.finding(finding)
        return exit_code_for(exc.code)
    manifest = store.load(run_id)
    lock = None
    stage = "validate"
    entry: dict[str, Any] = {}
    try:
        lock = store.acquire_lock(run_id, loaded.notices)
        for stage in STAGE_SEQUENCE[mode]:
            if stage == "train" and mode == "train":
                manifest["stages"]["eda"] = {"status": "skipped"}
            if stage not in IMPLEMENTED:
                raise NotImplementedError(f"stage {stage} is not implemented in this engine version")
            entry = {"status": "running", "started_at": _now(), "artifacts": [], "errors": [], "warnings": []}
            manifest["stages"][stage] = entry
            store.save(manifest)
            notices = loaded.notices if stage == "validate" else Notices()
            _run_validate_stage(loaded, run_id, manifest, entry, notices, log)
            entry.update(status="completed", finished_at=_now(), warnings=notices.codes())
            for finding in notices.items:
                log.finding(finding, run_id=run_id, stage=stage)
            store.save(manifest)
            log.event("INFO", f"stage {stage} completed", run_id=run_id, stage=stage)
        return EXIT_OK
    except PipelineError as exc:
        return _fail(store, manifest, stage, entry, loaded.notices, exc.findings, log)
    except KeyboardInterrupt:
        return _fail(store, manifest, stage, entry, loaded.notices,
                     [Finding("E-RUN-005", f"interrupted during stage {stage}")], log)
    except Exception as exc:  # noqa: BLE001 - anything else is an internal error (FR-RUN-05)
        finding = Finding("E-INT-001", f"{exc.__class__.__name__}: {exc}", {"traceback": traceback.format_exc()})
        return _fail(store, manifest, stage, entry, loaded.notices, [finding], log)
    finally:
        RunStore.release_lock(lock)


def _run_validate_stage(loaded: LoadedConfig, run_id: str, manifest: dict[str, Any], entry: dict[str, Any],
                        notices: Notices, log: DailyLog) -> None:
    input_path = loaded.paths["input_data"]
    if input_path.is_file():
        manifest["dataset_sha256"] = sha256_file(input_path)
    raw = read_dataset(input_path, loaded.cfg["ingestion"])
    summary = run_validate(raw, loaded.cfg, notices, _Writer(loaded.paths["temp_parquet_dir"], run_id, entry))
    log.event("INFO", "ingestion summary", run_id=run_id, stage="validate",
              context={"rows_in": summary.rows_in, "rows_out": summary.rows_out,
                       "missing": summary.missing, "out_of_range": summary.out_of_range})


def _fail(store: RunStore, manifest: dict[str, Any], stage: str, entry: dict[str, Any], notices: Notices,
          findings: list[Finding], log: DailyLog) -> int:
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
