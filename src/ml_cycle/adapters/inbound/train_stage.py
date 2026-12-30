"""Glue for the train stage: load inputs through the manifest, run the Trainer, write its artifacts.

Artifacts (spec §8.1): ``<run_id>-cv-metrics.parquet``, ``<run_id>-<model>.pkl`` + ``.sha256`` sidecar per
persisted model, ``<run_id>-training-report.md``; the manifest gets the ``promotion`` block.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ml_cycle import __version__
from ml_cycle.adapters.outbound import reports
from ml_cycle.adapters.outbound.bundles import BUNDLE_SCHEMA_VERSION
from ml_cycle.adapters.outbound.files import atomic_write_bytes
from ml_cycle.adapters.outbound.plugins import register_file
from ml_cycle.core.domain.estimators import ModelFactory, load_registry
from ml_cycle.core.domain.metrics import metric_suite
from ml_cycle.core.domain.profiles import training_profile
from ml_cycle.core.domain.task import task_for
from ml_cycle.core.use_cases.train import Persisted, Trainer, TrainingResult
from ml_cycle.shared.config.hitl import apply_overrides
from ml_cycle.shared.config.loader import GENERATED, LoadedConfig, import_module_file
from ml_cycle.shared.errors import Finding, Notices
from ml_cycle.shared.telemetry import DailyLog

LIBRARIES = ("scikit-learn", "numpy", "pandas", "joblib")


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def run_train_stage(loaded: LoadedConfig, manifest: dict[str, Any], entry: dict[str, Any], notices: Notices,
                    log: DailyLog, inputs: list[dict[str, Any]], writer: Any) -> TrainingResult:
    """Train, then persist cv metrics, bundles and the training report; record the promotion decision."""
    run_id = manifest["run_id"]
    if loaded.cfg["paths"].get("hitl_overrides"):  # read now, not earlier (FR-HITL-01)
        applied = apply_overrides(loaded)
        loaded = applied.loaded
        manifest["hitl"] = applied.manifest_block()
        for finding in applied.notices:
            notices.add(finding.code, finding.message, **finding.context)
    cfg = loaded.cfg
    frames = {a["kind"]: pd.read_parquet(a["path"]) for a in inputs}
    plugin_entries: list[dict[str, Any]] = []
    plugin_module = None
    plugins_rel = (cfg.get("feature_engineering") or {}).get("plugins_module")
    if plugins_rel and any(d["operation"] == "plugin" for d in cfg["feature_engineering"].get("derived_features", [])):
        plugin_module, plugin_entry = register_file(loaded.base / plugins_rel)
        plugin_entries.append(plugin_entry)
    metrics_rel = cfg["paths"].get("custom_metrics_module")
    custom = import_module_file(loaded.base / metrics_rel) if metrics_rel and cfg["evaluation"].get("custom_metrics") else None

    def progress(message: str, context: dict[str, Any]) -> None:
        log.event("INFO", message, run_id=run_id, stage="train", context=context)

    factory = ModelFactory(cfg, load_registry(GENERATED), int(cfg["project"]["random_state"]))
    trainer = Trainer(cfg, factory, metric_suite(cfg, GENERATED, custom), notices, plugin_module, progress)
    result = trainer.run(frames["train_split"], frames.get("val_split"))

    cv = result.cv_metrics.copy()
    cv.insert(0, "run_id", run_id)
    writer.write_frame("cv_metrics", "cv-metrics", cv)
    train_val = pd.concat([frames["train_split"].drop(columns=["_cv_fold"], errors="ignore")]
                          + ([frames["val_split"]] if "val_split" in frames else []))
    files = []
    for model in result.persisted:
        bundle = _bundle(loaded, manifest, trainer, result, model, train_val, plugin_entries)
        path = loaded.paths["models_dir"] / f"{run_id}-{model.name}.pkl"
        sha256 = _write_bundle(path, bundle, loaded.paths["models_dir"])
        entry["artifacts"].append({"kind": "model_bundle", "path": str(path), "sha256": sha256, "role": model.role})
        link = Path(os.path.relpath(path, loaded.paths["reports_dir"])).as_posix()
        files.append((path.name, link, model.role, sha256))
    manifest["promotion"] = result.promotion
    report = training_report(loaded, manifest, result, notices, files)
    writer.write_text("training_report", loaded.paths["reports_dir"] / f"{run_id}-training-report.md", report,
                      directory=loaded.paths["reports_dir"])
    return result


def _write_bundle(path: Path, bundle: dict[str, Any], directory: Path) -> str:
    """Write the joblib bundle atomically, then its ``.sha256`` sidecar (SEC-01)."""
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    data = buffer.getvalue()
    sha256 = hashlib.sha256(data).hexdigest()
    atomic_write_bytes(path, data, directory=directory)
    atomic_write_bytes(path.with_name(path.name + ".sha256"), (sha256 + "\n").encode("ascii"), directory=directory)
    return sha256


def _bundle(loaded: LoadedConfig, manifest: dict[str, Any], trainer: Trainer, result: TrainingResult,
            model: Persisted, train_val: pd.DataFrame, plugins: list[dict[str, Any]]) -> dict[str, Any]:
    cfg = loaded.cfg
    variables = {v["name"]: v for v in cfg["variables"]}
    setup = trainer.setup
    input_schema = []
    for name in setup.raw_inputs:
        var, series = variables[name], train_val[name]
        categories = var.get("categories")
        if var["type"] == "categorical":
            categories = sorted(series.dropna().astype(str).unique().tolist())
        input_schema.append({
            "name": name, "declared_type": var["type"], "dtype": str(series.dtype),
            "min_value": var.get("min_value"), "max_value": var.get("max_value"),
            "out_of_range_action": var.get("out_of_range_action"), "categories": categories,
            "acquisition_time": var["acquisition_time"],
            "training_profile": training_profile(series, "numerical" if var["type"] == "numerical" else var["type"]),
        })
    derived = model.pipeline.named_steps["derive"].compute(train_val[setup.raw_inputs]).frame
    derived_profiles = {column: training_profile(derived[column], "numerical" if kind in ("numerical", "ordinal")
                                                 else "categorical")
                        for spec in setup.derived_specs for column, kind in _outputs(spec)}
    scores = model.scores
    cv = result.split_kind == "cv_fold"
    selection = {m: {"mean": scores.mean(m), "std": scores.std(m)} for m in trainer.suite.names}
    library_versions = {"python": platform.python_version(), **{p: _version(p) for p in LIBRARIES}}
    library_versions.update({lib: _version(lib) for lib in model.libraries if lib != "scikit-learn"})
    return {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "pipeline": model.pipeline,
        "input_schema": input_schema,
        "metadata": {
            "run_id": manifest["run_id"], "model_name": model.name, "role": model.role,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "config_snapshot": cfg, "hitl_overrides_sha256": (manifest.get("hitl") or {}).get("overrides_sha256"),
            "dataset_sha256": manifest.get("dataset_sha256"), "target": setup.target,
            **result.target_metadata, "engine_version": __version__,
            "library_versions": library_versions,
            "metrics": {"cv": selection if cv else None,
                        "validation": None if cv else {m: v["mean"] for m, v in selection.items()}},
            "derived_training_profiles": derived_profiles,
            "feature_names": result.feature_names,
        },
        "plugins": plugins,
    }


def _shown(value: Any) -> str:
    """A configuration value as YAML would show it."""
    return "null" if value is None else str(value).lower() if isinstance(value, bool) else str(value)


def _outputs(spec: dict[str, Any]) -> list[tuple[str, str]]:
    from ml_cycle.core.domain.features import output_columns

    return output_columns(spec)


# ---------------------------------------------------------------------- report (report-structure.md)
def training_report(loaded: LoadedConfig, manifest: dict[str, Any], result: TrainingResult, notices: Notices,
                    files: list[tuple[str, str, str, str]]) -> str:
    cfg, esc, fmt = loaded.cfg, reports.escape, reports.metric
    p = result.promotion
    sections = [reports.header("Training Report", cfg["project"]["name"], [
        ("Run ID", manifest["run_id"]), ("Stage", "train"),
        ("Generated (UTC)", datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")),
        ("Engine version", __version__), ("Config version", str(cfg["project"]["config_version"])),
        ("Config SHA-256", manifest["config_sha256"]), ("Dataset SHA-256", manifest.get("dataset_sha256") or "n/a"),
        ("HITL overrides SHA-256", (manifest.get("hitl") or {}).get("overrides_sha256") or "none"), ("Rows used", reports.count(result.rows_used)),
    ])]
    champion_role = "baseline" if p["champion"] == cfg["modeling"]["baseline"]["name"] else "candidate"
    if p["top_candidate"] is None:
        sentence = "No candidate fitted successfully; the baseline is the champion."
    elif champion_role == "candidate":
        sentence = (f"{esc(p['top_candidate'])} is promoted: its lift over the baseline "
                    f"({reports.pct(p['lift_pct']) if p['lift_pct'] is not None else 'undefined'}) meets the threshold "
                    f"of {p['min_baseline_lift_pct']:.1f}%.")
    else:
        sentence = (f"The baseline is retained: the lift of {esc(p['top_candidate'])} "
                    f"({reports.pct(p['lift_pct']) if p['lift_pct'] is not None else 'undefined'}) is below the "
                    f"threshold of {p['min_baseline_lift_pct']:.1f}%.")
    sections.append("## 1. Decision\n\n" + reports.table(["Field", "Value"], [
        ["Champion", f"{esc(p['champion'])} ({champion_role})"], ["Primary metric", esc(p["primary_metric"])],
        ["Baseline score", fmt(p["baseline_score"])], ["Top candidate", esc(p["top_candidate"] or "none")],
        ["Top candidate score", fmt(p["candidate_score"])],
        ["Lift", "undefined" if p["lift_pct"] is None else reports.pct(p["lift_pct"])],
        [r"Threshold (min\_baseline\_lift\_pct)", reports.pct(p["min_baseline_lift_pct"])],
        ["Naive reference score", fmt(p["naive_score"])],
    ]) + "\n\n" + sentence)
    applied = (manifest.get("hitl") or {}).get("applied")
    sections.append("## 2. HITL Overrides\n\n" + (reports.table(["Key", "Before", "After"], [
        [esc(c["key"]), esc(_shown(c["before"])), esc(_shown(c["after"]))] for c in applied])
        if applied else "No HITL overrides were applied."))
    part = cfg["partitioning"]
    cv = part.get("cv_strategy", {})
    split_rows = [[("validation" if s.label is None else f"fold {s.label}"), reports.count(len(s.train_rows)),
                   reports.count(len(s.test_rows))] for s in result.splits]
    task_rows, task_sentence = task_for(cfg).report_rows(result.target_metadata, cfg["modeling"].get("class_weight", "none"))
    sections.append("## 3. Partitioning\n\n" + reports.table(["Field", "Value"], [
        ["Split strategy", esc(part["split_strategy"])],
        ["CV method", esc(cv.get("method")) if cv.get("enabled") else "disabled (validation set)"],
        *[[f"Rows in {k}", reports.count(v)] for k, v in result.partition_rows.items()],
        *[[esc(field), esc(value)] for field, value in task_rows],
    ]) + (f"\n\n{task_sentence}" if task_sentence else "") + "\n\n" + reports.table(["Split", "Training rows", "Held-out rows"], split_rows))
    derived = reports.table(["Derived feature", "Operation", "Inputs", "Acquisition time", "Invalid values"],
                            [[esc(d["name"]), esc(d["operation"]), esc(", ".join(d["inputs"])),
                              esc(d["acquisition_time"]), reports.count(d["invalid"])]
                             for d in result.derived_summary]) if result.derived_summary else "No derived features."
    per_feature = reports.table(["Feature", "Type", "Source", "Preprocessing"],
                                [[esc(f["name"]), esc(f["kind"]), "derived" if f["derived"] else "declared",
                                  esc(f["options"])] for f in result.feature_summary])
    dropped = ", ".join(esc(n) for n in result.dropped_constant) or "none"
    sections.append("## 4. Preprocessing\n\n" + derived + "\n\n" + per_feature + "\n\n"
                    + f"Generated features: {reports.count(len(result.feature_names))}. "
                    + f"Dropped constant features: {dropped}.")
    metrics = list(dict.fromkeys(result.cv_metrics["metric"]))
    greater = result.cv_metrics.drop_duplicates("metric").set_index("metric")["greater_is_better"].to_dict()
    order = sorted(result.models, key=lambda m: (m.status != "ok", _sort_key(m.mean(p["primary_metric"]),
                                                                              greater[p["primary_metric"]])))
    headers = ["Rank", "Model", "Role"] + [h for m in metrics for h in (f"{esc(m)} mean", f"{esc(m)} std")] + ["Fit status"]
    rows = [[str(i + 1), esc(m.name), m.role] + [v for metric in metrics for v in (fmt(m.mean(metric)), fmt(m.std(metric)))]
            + [m.status] for i, m in enumerate(order)]  # roles and statuses are fixed words without "_"
    sections.append("## 5. Leaderboard\n\n" + reports.table(headers, rows))
    if not result.tuning_enabled:
        sections.append("## 6. Tuning\n\nTuning disabled.")
    else:
        rows = [[esc(s.candidate), reports.count(s.trials), s.stop_reason, f"{s.sampler} (seed {s.seed})",
                 esc(json.dumps(s.best_params, sort_keys=True)) if s.best_params else "none", fmt(s.best_score)]
                for s in result.studies]
        sections.append("## 6. Tuning\n\n" + (reports.table(["Candidate", "Trials", "Stop reason", "Sampler",
                                                              "Best parameters", "Best score"], rows)
                                               if rows else "No candidate has a search space."))
    sections.append("## 7. Persisted Models\n\n" + reports.table(
        ["File", "Role", "SHA-256"], [[f"[{esc(name)}]({link})", esc(role), sha] for name, link, role, sha in files]))
    leakage: list[Finding] = [f for f in loaded.notices.items if f.code in reports.LEAKAGE_CODES]
    sections.append(reports.leakage_section(leakage))
    sections.append(reports.notices_section(notices.items))
    return "\n\n".join(sections) + "\n"


def _sort_key(value: float, greater: bool) -> float:
    if value != value:  # NaN last
        return float("inf")
    return -value if greater else value
