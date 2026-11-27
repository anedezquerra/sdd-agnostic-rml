"""Predict-stage steps (spec §8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from harness import (
    INFERENCE_DROPPED,
    ROOT,
    Project,
    _audit,
    _bundle_artifact,
    _champion_bundle,
    _champion_rows,
    _inference_frame,
    _inference_path,
    _inference_rows,
    _md_tables,
    _messages,
    _predict,
    _predictions,
    _residual_frame,
    _rewrite_bundle,
    _section_of,
    _set_inference,
    _training_alias,
    _training_report,
    _unescape,
    cat,
    lit,
    s,
)
from pytest_bdd import step
from synthetic import make_inference_frame

from ml_cycle.core.use_cases import predict as predict_use_case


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
