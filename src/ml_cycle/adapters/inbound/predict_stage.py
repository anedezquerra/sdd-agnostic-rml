"""Glue for the predict stage: verify and load the bundle, read the inference data, score, write.

Artifacts (spec §8.1, FR-PRD-05): ``<run_id>-predictions.parquet`` in ``temp_parquet_dir`` and
``<run_id>-inference-audit.json`` in ``logs_dir`` (predictions-schema.md). The run is an inference run:
its manifest has ``kind: inference`` and an ``inference`` block naming the bundle and its source run.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from ml_cycle.adapters.outbound.bundles import load_bundle
from ml_cycle.adapters.outbound.files import atomic_write_bytes, read_dataset, sha256_file
from ml_cycle.core.domain.estimators import load_registry, registry_libraries
from ml_cycle.core.use_cases.predict import InferenceResult, Predictor
from ml_cycle.shared.config.loader import GENERATED, LoadedConfig
from ml_cycle.shared.errors import Notices, PipelineError
from ml_cycle.shared.telemetry import DailyLog

FORMATS = {".csv": "csv", ".parquet": "parquet", ".xlsx": "xlsx"}
COMPARED_LIBRARIES = registry_libraries(load_registry(GENERATED))  # estimator libraries (W-PRD-006)


def runtime_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for lib in COMPARED_LIBRARIES:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def resolve_paths(loaded: LoadedConfig, model: Path | None, input_data: Path | None) -> tuple[Path, Path]:
    """--model / --input (relative to the working directory) win over prediction.* (relative to the config)."""
    prediction = loaded.cfg.get("prediction") or {}
    bundle = model.resolve() if model else loaded.base / prediction["model_bundle"]
    data = input_data.resolve() if input_data else loaded.base / prediction["input_data"]
    return bundle, data


def _read(path: Path, ingestion: dict[str, Any]) -> Any:
    """Read with the training-time reader options; the file format follows the file's suffix when known."""
    options = {**ingestion, "file_format": FORMATS.get(path.suffix.lower(), ingestion["file_format"])}
    try:
        return read_dataset(path, options)
    except PipelineError as exc:
        if exc.code == "E-ING-007":
            raise PipelineError.of("E-PRD-005", f"the inference data {path.name} has no rows") from None
        raise


def run_predict_stage(loaded: LoadedConfig, manifest: dict[str, Any], entry: dict[str, Any], notices: Notices,
                      log: DailyLog, writer: Any, model: Path | None, input_data: Path | None) -> InferenceResult:
    run_id = manifest["run_id"]
    bundle_path, data_path = resolve_paths(loaded, model, input_data)
    bundle, bundle_sha256 = load_bundle(bundle_path)
    source_run_id = str(bundle["metadata"]["run_id"])
    manifest["inference"] = {"model_bundle": str(bundle_path), "model_bundle_sha256": bundle_sha256,
                             "source_run_id": source_run_id}
    raw = _read(data_path, bundle["metadata"]["config_snapshot"]["ingestion"])
    input_sha256 = sha256_file(data_path)
    manifest["dataset_sha256"] = input_sha256

    result = Predictor(bundle, loaded.cfg.get("prediction") or {}, notices).run(raw, runtime_versions())
    writer.write_frame("predictions", "predictions", result.predictions)
    codes = notices.codes()
    audit = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_bundle": str(bundle_path), "model_bundle_sha256": bundle_sha256, "source_run_id": source_run_id,
        "input_data": str(data_path), "input_sha256": input_sha256,
        **{key: result.audit[key] for key in ("rows_in", "rows_scored", "ignored_columns", "missing_values",
                                              "out_of_range", "leakage_audit", "unseen_categories", "drift",
                                              "extrapolation_share", "versions")},
        "warnings": [c for c in codes if c.startswith("W-")],
        "notices": [c for c in codes if c.startswith("I-")],
    }
    path = loaded.paths["logs_dir"] / f"{run_id}-inference-audit.json"
    digest = atomic_write_bytes(path, (json.dumps(audit, indent=2) + "\n").encode("utf-8"),
                                directory=loaded.paths["logs_dir"])
    entry["artifacts"].append({"kind": "inference_audit", "path": str(path), "sha256": digest})
    log.event("INFO", "rows scored", run_id=run_id, stage="predict",
              context={"rows_in": audit["rows_in"], "rows_scored": audit["rows_scored"],
                       "model_bundle": str(bundle_path), "source_run_id": source_run_id})
    return result
