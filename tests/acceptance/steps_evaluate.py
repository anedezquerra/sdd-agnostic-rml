"""Evaluate-stage steps (spec §7, FR-EVL-01…04)."""

from __future__ import annotations

import copy
import io
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from harness import (
    HEADER_FIELDS,
    ROOT,
    Project,
    _bundles,
    _cell,
    _champion_artifact,
    _champion_bundle,
    _champion_rows,
    _ci_column,
    _cv,
    _eda_report,
    _eval_report,
    _md_tables,
    _metrics_table,
    _partition,
    _recomputed_intervals,
    _reports,
    _residual_frame,
    _result,
    _section_of,
    _sha,
    _suite,
    _test_ids_after,
    _test_metrics,
    _test_partition,
    _test_weights,
    _train_artifacts,
    _training_report,
    _two_runs,
    _worst,
    cat,
    joblib_load,
    lit,
    s,
)
from pytest_bdd import step

from ml_cycle.core.use_cases import train as train_use_case


@step(cat("the evaluation report has a metrics table for {first:string} and {second:string}"))
def _metrics_for(project: Project, first: str, second: str) -> None:
    table = _metrics_table(project)
    headers = next(iter(table.values())).keys()
    for role in (s(first), s(second)):
        assert any(h.lower().startswith(role) for h in headers), headers


@step(cat("the table covers the Train, CV and Test partitions for every builtin and custom metric"))
def _metrics_cover(project: Project) -> None:
    table = _metrics_table(project)
    evaluation = project.cfg["evaluation"]
    expected = list(evaluation["builtin_metrics"]) + ["custom:" + m["name"] for m in evaluation["custom_metrics"]]
    assert set(expected) <= set(table), (expected, list(table))
    for row in table.values():
        for model in ("Baseline", "Champion"):
            for partition in ("Train+Val", "CV", "Test"):
                assert re.fullmatch(r"-?\d+\.\d{4}|n/a(\[\^\d+\])?", row[f"{model} {partition}"]), row


@step(cat("every Test metric has a {level:number} confidence interval from {n:int} resamples"))
def _every_ci(project: Project, level: str, n: str) -> None:
    cis = _ci_column(project)
    assert cis.pop("__header__") == f"Champion Test {level} CI"
    for metric, cell in cis.items():
        assert re.fullmatch(r"\[-?\d+\.\d{4}, -?\d+\.\d{4}\]", cell), (metric, cell)
    assert f"{int(n):,} resamples" in _section_of(_eval_report(project), "2. Metrics")


@step(cat("the lower bound is not greater than the upper bound"))
def _ci_ordered(project: Project) -> None:
    cis = _ci_column(project)
    cis.pop("__header__")
    for metric, cell in cis.items():
        lower, upper = (float(v) for v in cell.strip("[]").split(", "))
        assert lower <= upper, (metric, cell)


@step(cat("re-computing the intervals with the same random_state gives identical bounds"))
def _ci_recomputed(project: Project) -> None:
    cis = _ci_column(project)
    cis.pop("__header__")
    assert _recomputed_intervals(project) == cis


@step(cat("the evaluation report shows no confidence intervals"))
def _no_ci(project: Project) -> None:
    cis = _ci_column(project)
    cis.pop("__header__")
    assert set(cis.values()) == {"n/a"}, cis
    summary = dict(_md_tables(_section_of(_eval_report(project), "1. Summary"))[0][1])
    assert all(v == "n/a" for k, v in summary.items() if k.endswith(" CI")), summary


@step(cat("{name:string} was called with under_weight {under:number} and over_weight {over:number}"))
def _metric_kwargs(project: Project, name: str, under: str, over: str) -> None:
    (spec,) = [m for m in project.cfg["evaluation"]["custom_metrics"] if m["name"] == s(name)]
    calls = [c for c in project.metric_calls if c["function"] == spec["function"] and c["stage"] == "evaluate"]
    assert calls, project.metric_calls[:3]
    assert all(c["kwargs"] == {"under_weight": float(under), "over_weight": float(over)} for c in calls), calls[:3]


@step(cat("it is not the primary or tie-breaker metric"))
def _not_selection(project: Project) -> None:
    modeling = project.cfg["modeling"]
    custom = {"custom:" + m["name"] for m in project.cfg["evaluation"]["custom_metrics"]}
    assert not custom & {modeling["primary_metric"], modeling.get("tie_breaker_metric")}


@step(cat("{name:string} is reported as NaN"))
def _reported_nan(project: Project, name: str) -> None:
    row = _metrics_table(project)["custom:" + s(name)]
    for column in ("Baseline Test", "Champion Test", "Champion Train+Val"):
        assert row[column].startswith("n/a"), row


@step(cat("{n:int} Test rows have target value {value:number}"))
def _test_targets(project: Project, n: str, value: str) -> None:
    """The lowest Test targets become the value: every quantile edge used for stratification is unchanged."""
    target = next(v["name"] for v in project.cfg["variables"] if v["dependency"] == "dependent")

    def edit(held: set[Any]) -> None:
        frame = project.data()
        y = pd.to_numeric(frame[target], errors="coerce")
        rows = y[frame["record_id"].isin(held)].sort_values(kind="stable").index[: int(n)]
        frame[target] = frame[target].astype(object)
        frame.loc[rows, target] = float(value)
        project.edited_ids = frame.loc[rows, "record_id"].tolist()

    _test_ids_after(project, edit)


@step(cat("mape is computed on the other Test rows"))
def _mape_rows(project: Project) -> None:
    rows = _champion_rows(_residual_frame(project))
    zero = rows["y_true"] == 0
    assert zero.sum() == len(project.edited_ids), zero.sum()
    expected = 100.0 * float(np.mean(np.abs(rows.loc[~zero, "residual"]) / np.abs(rows.loc[~zero, "y_true"])))
    assert _metrics_table(project)["mape"]["Champion Test"] == f"{expected:.4f}"


@step(cat("for every row residual equals y_true minus y_pred"))
def _residual_definition(project: Project) -> None:
    frame = _residual_frame(project)
    assert (frame["residual"] == frame["y_true"] - frame["y_pred"]).all()
    assert (frame["abs_error"] == frame["residual"].abs()).all()


@step(cat("the file has one row per Test row for each evaluated model role"))
@step(cat("the test residuals contain one row per Test row"))
def _residual_rows(project: Project) -> None:
    frame, test = _residual_frame(project), _test_partition(project)
    roles = [a["role"] for a in _train_artifacts(project, "model_bundle") if a["role"] != "candidate"]
    assert sorted(frame["model_role"].unique()) == sorted(roles), (frame["model_role"].unique(), roles)
    for role in roles:
        ids = frame.loc[frame["model_role"] == role, "record_id"].tolist()
        assert ids == test["record_id"].tolist(), role


@step(cat("the test residuals have an {name:string} column"))
def _residual_column(project: Project, name: str) -> None:
    frame = _residual_frame(project)
    assert s(name) in frame.columns and frame[s(name)].dtype == bool
    bundle = _champion_bundle(project)
    rows = _champion_rows(frame)
    low, high = bundle["metadata"]["target_range"]["min"], bundle["metadata"]["target_range"]["max"]
    assert (rows[s(name)] == ((rows["y_pred"] < low) | (rows["y_pred"] > high))).all()


@step(cat("the evaluation report links to existing figures for:"))
def _figures_linked(project: Project, datatable: list[list[str]]) -> None:
    section = _section_of(_eval_report(project), "3. Diagnostic Plots")
    headings = re.findall(r"^### (.+)$", section, re.M)
    expected = [row[0] for row in datatable[1:]]
    assert headings == expected, headings
    reports_dir = project.root / project.cfg["paths"]["reports_dir"]
    for title in expected:
        body = section.split(f"### {title}\n", 1)[1].split("\n### ", 1)[0]
        (link,) = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", body)
        assert not Path(link).is_absolute() and (reports_dir / link).is_file(), link


@step(cat("the evaluation report has a worst-errors table with {n:int} rows"))
def _worst_rows(project: Project, n: str) -> None:
    assert len(_worst(project)[1]) == int(n)


@step(cat("the table is sorted by absolute error descending"))
def _worst_sorted(project: Project) -> None:
    headers, rows = _worst(project)
    errors = [float(r[headers.index("Absolute error")]) for r in rows]
    assert errors == sorted(errors, reverse=True)
    top = _champion_rows(_residual_frame(project))["abs_error"].nlargest(len(rows)).round(4).tolist()
    assert errors == top


@step(cat("every row shows {id_col:string} and the {k:int} most important feature values"))
def _worst_columns(project: Project, id_col: str, k: str) -> None:
    headers, rows = _worst(project)
    assert s(id_col) in headers
    features = headers[headers.index("Absolute error") + 1:]
    importances = [r[0] for r in _md_tables(_section_of(_eval_report(project), "5. Feature Importance"))[0][1]]
    assert features == importances[: int(k)], (features, importances)
    test = _test_partition(project).set_index("record_id")
    for row in rows:
        record = test.loc[row[headers.index(s(id_col))]]
        for feature in features:
            value = record[feature]
            shown = row[headers.index(feature)]
            assert shown == (f"{value:.4f}" if isinstance(value, float) else str(value)), (feature, shown, value)


@step(cat("the evaluation report contains permutation importances"))
def _has_importances(project: Project) -> None:
    headers, rows = _md_tables(_section_of(_eval_report(project), "5. Feature Importance"))[0]
    assert headers == ["Feature", "Mean", "Std"] and rows


@step(cat("permutation importances are listed for {name:string} and not for its onehot columns"))
def _importance_raw(project: Project, name: str) -> None:
    features = [r[0] for r in _md_tables(_section_of(_eval_report(project), "5. Feature Importance"))[0][1]]
    assert s(name) in features and not [f for f in features if f.startswith(s(name) + "_")], features
    assert set(features) == {e["name"] for e in _champion_bundle(project)["input_schema"]}


@step(cat("the evaluation report states the share of Test predictions outside the training target range"))
def _extrapolation(project: Project) -> None:
    rows = _champion_rows(_residual_frame(project))
    share = 100.0 * rows["outside_training_range"].mean()
    text = _section_of(_eval_report(project), "6. Extrapolation")
    assert (f"{share:.1f}% of the champion's Test predictions ({int(rows['outside_training_range'].sum()):,} of "
            f"{len(rows):,})") in text, text


@step(cat("the champion bundle bytes were modified after training"))
def _tamper_bundle(project: Project) -> None:
    path = Path(_champion_artifact(project.manifest())["path"])
    path.write_bytes(path.read_bytes() + b"\x00")


@step(cat("the bundle is not unpickled"))
def _not_unpickled(project: Project) -> None:
    assert project.unpickles == [], project.unpickles


@step(cat("the champion bundle has schema_version {found:string} and the engine reads bundle version {reads:string}"))
def _bundle_version(project: Project, found: str, reads: str) -> None:
    """A bundle written by another engine: consistent sidecar and manifest hash, unreadable version."""
    import hashlib

    import joblib

    from ml_cycle.adapters.outbound import bundles

    assert bundles.BUNDLE_SCHEMA_VERSION.split(".")[0] == s(reads).split(".")[0], bundles.BUNDLE_SCHEMA_VERSION
    manifest_path = project.manifest_file(next(iter(project.runs)))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact = _champion_artifact(manifest)
    path = Path(artifact["path"])
    bundle = joblib.load(path)
    bundle["schema_version"] = s(found)
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    path.write_bytes(buffer.getvalue())
    digest = hashlib.sha256(buffer.getvalue()).hexdigest()
    path.with_name(path.name + ".sha256").write_text(digest + "\n", encoding="ascii")
    artifact["sha256"] = digest
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


@step(cat("the evaluation report contains a Leakage Audit Warning block listing {name:string}"))
def _eval_leakage(project: Project, name: str) -> None:
    rows = _md_tables(_section_of(_eval_report(project), "Leakage Audit Warning"))[0][1]
    assert s(name) in [r[1] for r in rows], rows


@step(cat("the Leakage Audit Warning of every report lists {name:string}"))
def _every_leakage(project: Project, name: str) -> None:
    for report in (_eda_report(project), _training_report(project), _eval_report(project)):
        rows = _md_tables(_section_of(report, "Leakage Audit Warning"))[0][1]
        assert s(name) in [r[1] for r in rows], (report.splitlines()[0], rows)


@step(cat("the Train+Val metrics are computed in-sample with the persisted bundles"))
def _train_val_metrics(project: Project) -> None:
    from ml_cycle.adapters.outbound.bundles import load_bundle

    manifest = project.manifest()
    parts = {a["kind"]: pd.read_parquet(a["path"]) for a in manifest["stages"]["validate"]["artifacts"]
             if a["kind"] in ("train_split", "val_split")}
    train_val = pd.concat([parts["train_split"].drop(columns=["_cv_fold"], errors="ignore")]
                          + ([parts["val_split"]] if "val_split" in parts else []), ignore_index=True)
    target = next(v["name"] for v in project.cfg["variables"] if v["dependency"] == "dependent")
    suite, table = _suite(project), _metrics_table(project)
    for artifact in manifest["stages"]["train"]["artifacts"]:
        if artifact["kind"] != "model_bundle" or artifact["role"] == "candidate":
            continue
        bundle = load_bundle(Path(artifact["path"]))[0]
        X = train_val[[e["name"] for e in bundle["input_schema"]]]
        y_pred = bundle["pipeline"].predict(X)
        column = "Champion Train+Val" if artifact["role"] in ("champion", "baseline_champion") else "Baseline Train+Val"
        for metric in suite.names:
            value = suite.score(metric, train_val[target].to_numpy(dtype=float), y_pred, None,
                                len(bundle["metadata"]["feature_names"])).value
            assert table[metric][column].split("[")[0] == _cell(value), (metric, column, table[metric][column], value)


@step(cat("the champion's Test rmse is {pct:number} worse than its selection rmse"))
def _degrade(project: Project, pct: str) -> None:
    """Shuffle the informative features among the Test rows: the target (and so the split) is unchanged."""
    def edit(held: set[Any]) -> None:
        frame = project.data()
        rows = frame.index[frame["record_id"].isin(held)]
        rng = np.random.default_rng(7)
        for column in ("sensor_temp_c", "near_event_pressure", "service_tier"):
            frame.loc[rows, column] = frame.loc[rows, column].to_numpy()[rng.permutation(len(rows))]

    _test_ids_after(project, edit)
    project.case["degradation_pct"] = float(pct.rstrip("%"))


@step(cat("the Test partition has {n:int} rows"))
def _test_rows(project: Project, n: str) -> None:
    project.set_key("partitioning.test_size", int(n) / len(project.data()))


@step(cat("the Test partition has fewer rows than transformed features plus {k:int}"))
def _tiny_test(project: Project, k: str) -> None:
    project.set_key("partitioning.test_size", 10 / len(project.data()))
    project.case["tiny_test_plus"] = int(k)


@step(cat("(?P<what>adjusted_r2|r2 and explained_variance on Test) (is|are) reported as NaN"))
def _builtin_nan(project: Project, what: str) -> None:
    table = _metrics_table(project)
    metrics = ["adjusted_r2"] if what == "adjusted_r2" else ["r2", "explained_variance"]
    for metric in metrics:
        assert table[metric]["Champion Test"].startswith("n/a"), table[metric]
    if what == "adjusted_r2":
        n, p = len(_test_partition(project)), len(_champion_bundle(project)["metadata"]["feature_names"])
        assert n < p + project.case["tiny_test_plus"], (n, p)


@step(cat("y_true is {y:list} and y_pred is {yhat:list} with {p:int} transformed features and huber_delta {delta:number}"))
def _example(project: Project, y: str, yhat: str, p: str, delta: str) -> None:
    project.case.update(y=lit(y), yhat=lit(yhat), p=int(p), delta=float(delta))


@step(cat("the sample weights are {weights:value}"))
def _example_weights(project: Project, weights: str) -> None:
    value = lit(weights)
    project.case["w"] = None if value == "none" else value


@step(cat("the metric {metric:string} is computed"))
def _example_metric(project: Project, metric: str) -> None:
    from ml_cycle.core.domain.metrics import builtin_score

    c = project.case
    c["result"] = builtin_score(s(metric), c["y"], c["yhat"], c.get("w"), n_features=c["p"], huber_delta=c["delta"])


@step(cat("the result equals {value:number} to 6 decimal places"))
def _example_result(project: Project, value: str) -> None:
    assert round(project.case["result"].value, 6) == pytest.approx(float(value), abs=5e-7), project.case["result"]


@step(cat("every value of the column {col:string} in the test partition is {value:value}"))
def _constant_test(project: Project, col: str, value: str) -> None:
    """A random split does not depend on the target, so the Test rows can be given any target value."""
    project.set_key("partitioning.split_strategy", "random")

    def edit(held: set[Any]) -> None:
        frame = project.data()
        frame[s(col)] = frame[s(col)].astype(object)
        frame.loc[frame["record_id"].isin(held), s(col)] = lit(value)

    _test_ids_after(project, edit)


@step(cat("the evaluate stage read the test partition and bundles listed in the manifest of {alias:string}"))
def _evaluate_reads(project: Project, alias: str) -> None:
    manifest = project.manifest_of(s(alias))
    (test,) = [a for a in manifest["stages"]["validate"]["artifacts"] if a["kind"] == "test_split"]
    assert str(Path(test["path"]).resolve()) in project.reads
    for artifact in manifest["stages"]["train"]["artifacts"]:
        if artifact["kind"] == "model_bundle" and artifact["role"] != "candidate":
            assert str(Path(artifact["path"]).resolve()) in project.reads, artifact["path"]
    assert manifest["stages"]["evaluate"]["artifacts"]


@step(cat("the run manifest records stage statuses {statuses:string}"))
def _statuses(project: Project, statuses: str) -> None:
    expected = dict(pair.strip().split("=") for pair in s(statuses).split(","))
    found = {k: v["status"] for k, v in project.manifest()["stages"].items()}
    assert found == expected, found


@step(cat("the champion estimator is wrapped in a TransformedTargetRegressor"))
def _wrapped(project: Project) -> None:
    from sklearn.compose import TransformedTargetRegressor

    model = _champion_bundle(project)["pipeline"].steps[-1][1]
    assert isinstance(model, TransformedTargetRegressor), type(model)


@step(cat("all reported predictions are on the original target scale"))
def _original_scale(project: Project) -> None:
    rows = _champion_rows(_residual_frame(project))
    bundle = _champion_bundle(project)
    test = _test_partition(project)
    predicted = bundle["pipeline"].predict(test[[e["name"] for e in bundle["input_schema"]]])
    assert np.array_equal(predicted, rows["y_pred"].to_numpy())
    assert abs(rows["y_pred"].median() / rows["y_true"].median() - 1.0) < 0.2


@step(cat("the training rows used for fitting exclude composite outliers"))
def _fit_rows_exclude(project: Project) -> None:
    from ml_cycle.core.domain.features import outlier_bounds, outlier_mask

    result = _result(project)
    setup = train_use_case.training_setup(project.cfg)
    train = _partition(project, "train")
    dropped_any = False
    for split in result.splits:
        rows = train[train["_cv_fold"] != split.label] if split.label is not None else train
        bounds = {c: outlier_bounds(pd.to_numeric(rows[c], errors="coerce").to_numpy(dtype=float), setup.outlier_cfg)
                  for c in setup.numeric_raw_features}
        kept = rows.index[~outlier_mask(rows, setup.numeric_raw_features, bounds)]
        assert list(split.train_rows) == list(kept), split.label
        dropped_any |= len(kept) < len(rows)
    assert dropped_any


# ---------------------------------------------------------------- comparing two runs
@step(cat("a control run on the same dataset without the column {col:string}"))
def _control_run(project: Project, col: str) -> None:
    project.case["control_without"] = s(col)


@step(cat("the pipeline runs with stage {stage:string} for both runs"))
def _both_runs(project: Project, stage: str) -> None:
    project.run(["--config", str(project.config_path()), "--stage", s(stage)])
    col = project.case["control_without"]
    twin = Project(project.tmp / "control")
    twin.cfg, twin.frame = copy.deepcopy(project.cfg), project.data().drop(columns=[col])
    twin.cfg["variables"] = [v for v in twin.cfg["variables"] if v["name"] != col]
    shutil.copytree(project.root / "plugins", twin.root / "plugins")
    twin.run(["--config", str(twin.config_path()), "--stage", s(stage)])
    project.twin = twin


@step(cat("the variable {name:string} (?P<negated>is|is not) in the bundle input_schema"))
def _in_schema(project: Project, name: str, negated: str) -> None:
    for bundle in _bundles(project):
        names = [e["name"] for e in bundle["input_schema"]]
        assert (s(name) in names) == (negated == "is"), names


@step(cat("the champion Test metrics of both runs are equal to 6 decimal places"))
def _same_metrics(project: Project) -> None:
    (a, ma), (b, mb) = _two_runs(project)
    first, second = _test_metrics(a, ma), _test_metrics(b, mb)
    assert {k: round(v, 6) for k, v in first.items()} == {k: round(v, 6) for k, v in second.items()}, (first, second)


@step(cat("the champion Test r2 is below {value:number}"))
def _r2_below(project: Project, value: str) -> None:
    assert _test_metrics(project, project.manifest())["r2"] < float(value)


@step(cat("both runs select the same champion"))
def _same_champion(project: Project) -> None:
    (_, ma), (_, mb) = _two_runs(project)
    assert ma["promotion"]["champion"] == mb["promotion"]["champion"]


@step(cat("the test residuals of both runs are equal to 6 decimal places"))
def _same_residuals(project: Project) -> None:
    (a, ma), (b, mb) = _two_runs(project)
    first, second = _residual_frame(a, ma), _residual_frame(b, mb)
    numeric = first.select_dtypes("number").columns
    pd.testing.assert_frame_equal(first.drop(columns=numeric), second.drop(columns=numeric))
    assert np.allclose(first[numeric].round(6).fillna(-1), second[numeric].round(6).fillna(-1), rtol=0, atol=0)


@step(cat("the best Optuna parameters of both runs are identical"))
def _same_params(project: Project) -> None:
    (a, ma), (b, mb) = _two_runs(project)

    def params(p: Project, m: dict[str, Any]) -> dict[str, str]:
        (artifact,) = [x for x in m["stages"]["train"]["artifacts"] if x["kind"] == "cv_metrics"]
        frame = pd.read_parquet(artifact["path"])
        return frame.drop_duplicates("model_name").set_index("model_name")["params_json"].to_dict()

    assert params(a, ma) == params(b, mb)
    assert "Tuning disabled." not in _training_report(project)


@step(cat("the bootstrap confidence intervals of both runs are identical"))
def _same_cis(project: Project) -> None:
    (a, ma), (b, mb) = _two_runs(project)
    first, second = _ci_column(a, ma), _ci_column(b, mb)
    assert first == second and any(v.startswith("[") for v in first.values())


# ---------------------------------------------------------------- manifests, artifacts and reports
@step(cat("the run manifest validates against {path:string}"))
def _manifest_schema(project: Project, path: str) -> None:
    import jsonschema

    schema = json.loads((ROOT / s(path)).read_text(encoding="utf-8"))
    jsonschema.validate(project.manifest(), schema)


@step(cat("the manifest dataset_sha256 equals the SHA-256 of the input file bytes"))
def _dataset_sha(project: Project) -> None:
    assert project.manifest()["dataset_sha256"] == _sha(project.root / project.cfg["paths"]["input_data"])


@step(cat("the manifest config_sha256 equals the SHA-256 of the configuration file bytes"))
def _config_sha(project: Project) -> None:
    assert project.manifest()["config_sha256"] == _sha(project.config_path())


@step(cat("the manifest environment lists the versions of python, scikit-learn, numpy, pandas, lightgbm, xgboost and optuna"))
def _environment(project: Project) -> None:
    environment = project.manifest()["environment"]
    assert environment["python_version"]
    assert {"scikit-learn", "numpy", "pandas", "lightgbm", "xgboost", "optuna"} <= set(environment["packages"])


@step(cat("the champion bundle config_snapshot equals the base configuration merged with the overrides"))
def _snapshot_merged(project: Project) -> None:
    from ml_cycle.shared.config.hitl import apply_overrides
    from ml_cycle.shared.config.loader import load_config

    expected = apply_overrides(load_config(project.config_path())).loaded.cfg
    snapshot = _champion_bundle(project)["metadata"]["config_snapshot"]
    assert snapshot == expected
    assert snapshot != project.manifest()["resolved_config"]


@step(cat("the champion bundle metadata hitl_overrides_sha256 equals the SHA-256 of the overrides file"))
def _snapshot_hitl_sha(project: Project) -> None:
    overrides = project.root / project.cfg["paths"]["hitl_overrides"]
    assert _champion_bundle(project)["metadata"]["hitl_overrides_sha256"] == _sha(overrides)


@step(cat("the EDA, training and evaluation reports exist in reports_dir"))
def _reports_exist(project: Project) -> None:
    found = _reports(project)
    reports_dir = (project.root / project.cfg["paths"]["reports_dir"]).resolve()
    assert set(found) == {"eda", "training", "evaluation"}
    assert all(p.is_file() and p.resolve().parent == reports_dir for p in found.values())


@step(cat("every image link in every report is relative and points to an existing file"))
def _image_links(project: Project) -> None:
    links = 0
    for path in _reports(project).values():
        for link in re.findall(r"!\[(?:[^\]\\]|\\.)*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            assert "://" not in link and not Path(link).is_absolute() and (path.parent / link).is_file(), link
            links += 1
    assert links >= 4


@step(cat("every bundle in the run manifest loads after its SHA-256 check"))
def _bundles_load(project: Project) -> None:
    from ml_cycle.adapters.outbound.bundles import load_bundle

    for artifact in _train_artifacts(project, "model_bundle"):
        bundle, digest = load_bundle(Path(artifact["path"]))
        assert digest == artifact["sha256"] and set(bundle) == {"schema_version", "pipeline", "input_schema",
                                                                 "metadata", "plugins"}


@step(cat("predicting the test partition with the champion bundle reproduces the champion y_pred in the test residuals exactly"))
def _reproduces(project: Project) -> None:
    bundle = _champion_bundle(project)
    test = _test_partition(project)
    predicted = bundle["pipeline"].predict(test[[e["name"] for e in bundle["input_schema"]]])
    assert np.array_equal(predicted, _champion_rows(_residual_frame(project))["y_pred"].to_numpy())


@step(cat("the environment variable {name:string} is set to {value:string}"))
def _set_env(project: Project, name: str, value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(s(name), s(value))


@step(cat("no artifact of the run contains the text {text:string}"))
def _no_secret(project: Project, text: str) -> None:
    files = [f for f in project.root.rglob("*") if f.is_file() and "plugins" not in f.parts]
    assert len(files) > 10
    for f in files:
        assert s(text).encode() not in f.read_bytes(), f


@step(cat("the run_id matches {fmt:string} with a 24-hour clock"))
def _run_id_format(project: Project, fmt: str) -> None:
    assert s(fmt) == "yyyy-mm-dd-HHMMSS"
    run_id = project.manifest()["run_id"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{6}", run_id)
    datetime.strptime(run_id, "%Y-%m-%d-%H%M%S")


@step(cat("every file the run created starts with the run_id, except the daily log"))
def _prefixed_files(project: Project) -> None:
    run_id = project.manifest()["run_id"]
    created = [f for f in (project.root / "artifacts").rglob("*") if f.is_file()]
    assert created and all(f.name.startswith(run_id + "-") for f in created), \
        [f.name for f in created if not f.name.startswith(run_id)]
    logs = [f.name for f in (project.root / "logs").iterdir()]
    assert all(re.fullmatch(r"\d{4}-\d{2}-\d{2}\.log", n) for n in logs), logs


@step(cat("every artifact listed in the run manifest exists"))
def _artifacts_exist(project: Project) -> None:
    listed = [a for st in project.manifest()["stages"].values() for a in st.get("artifacts", [])]
    assert listed and all(Path(a["path"]).is_file() for a in listed)
    assert {"evaluation_report", "test_residuals"} <= {a["kind"] for a in listed}


@step(cat("its SHA-256 equals the recorded sha256"))
def _artifact_hashes(project: Project) -> None:
    for st in project.manifest()["stages"].values():
        for a in st.get("artifacts", []):
            assert _sha(Path(a["path"])) == a["sha256"], a["path"]


@step(cat("every {ext:string} file of the run uses Snappy compression"))
def _snappy(project: Project, ext: str) -> None:
    import pyarrow.parquet as pq

    files = list((project.root / "artifacts").rglob(f"*{s(ext)}"))
    assert len(files) >= 5
    for f in files:
        meta = pq.ParquetFile(f).metadata
        codecs = {meta.row_group(i).column(j).compression for i in range(meta.num_row_groups)
                  for j in range(meta.num_columns)}
        assert codecs <= {"SNAPPY"}, (f.name, codecs)


@step(cat("the {report:string} report starts with the title and header table defined in {contract:string}"))
def _report_header(project: Project, report: str, contract: str) -> None:
    assert (ROOT / s(contract)).is_file()
    text = _reports(project)[s(report)].read_text(encoding="utf-8")
    title = {"eda": "EDA Report", "training": "Training Report", "evaluation": "Evaluation Report"}[s(report)]
    lines = text.splitlines()
    assert lines[0] == f"# {title} — {project.cfg['project']['name'].replace('_', chr(92) + '_')}", lines[0]
    headers, rows = _md_tables(text)[0]
    rows_field = "Rows analysed" if s(report) == "eda" else "Rows used"
    assert headers == ["Field", "Value"] and [r[0] for r in rows] == HEADER_FIELDS + [rows_field], rows
    assert "\r\n" not in text
    project.case["report_text"] = text


@step(cat("its level-2 headings are exactly, in order: {headings:string}"))
def _report_headings(project: Project, headings: str) -> None:
    found = re.findall(r"^## (.+)$", project.case["report_text"], re.M)
    assert found == [h.strip() for h in s(headings).split(",")], found


@step(cat("every metric in the training Leaderboard equals the fold mean in the cv metrics file, rounded to {n:int} decimals"))
def _leaderboard_traceable(project: Project, n: str) -> None:
    headers, rows = _md_tables(_section_of(_training_report(project), "5. Leaderboard"))[0]
    cv = _cv(project)
    checked = 0
    for row in rows:
        model = row[headers.index("Model")]
        for metric in cv["metric"].unique():
            values = cv[(cv["model_name"] == model) & (cv["metric"] == metric)]["value"]
            expected = "n/a" if values.isna().any() or not len(values) else f"{values.mean():.{int(n)}f}"
            assert row[headers.index(f"{metric} mean")] == expected, (model, metric)
            checked += 1
    assert checked


@step(cat("every Test metric in the evaluation Metrics table equals the value recomputed from the test residuals, rounded to {n:int} decimals"))
def _metrics_traceable(project: Project, n: str) -> None:
    frame, table, suite = _residual_frame(project), _metrics_table(project), _suite(project)
    for artifact in _train_artifacts(project, "model_bundle"):
        if artifact["role"] == "candidate":
            continue
        rows = frame[frame["model_role"] == artifact["role"]]
        p = len(joblib_load(artifact["path"])["metadata"]["feature_names"])
        columns = (["Champion Test"] if artifact["role"] == "champion" else
                   ["Baseline Test"] + (["Champion Test"] if artifact["role"] == "baseline_champion" else []))
        for metric in suite.names:
            value = suite.score(metric, rows["y_true"].to_numpy(), rows["y_pred"].to_numpy(), _test_weights(project), p).value
            for column in columns:
                assert table[metric][column].split("[")[0] == ("n/a" if value != value else f"{value:.{int(n)}f}"), \
                    (metric, column)


@step(cat("no report contains raw HTML"))
def _no_html(project: Project) -> None:
    for path in _reports(project).values():
        assert not re.search(r"(?<!\\)<[A-Za-z/!]", path.read_text(encoding="utf-8")), path.name


@step(cat("no report contains a link that does not point to a file of the run"))
def _links_local(project: Project) -> None:
    run_id = project.manifest()["run_id"]
    for path in _reports(project).values():
        text = path.read_text(encoding="utf-8")
        for target in re.findall(r"(?<!\\)\[(?:[^\]\\]|\\.)*(?<!\\)\]\(([^)]*)\)", text):
            assert Path(target).name.startswith(run_id + "-") and (path.parent / target).is_file(), (path.name, target)


@step(cat("the category appears escaped in the EDA report"))
def _escaped_category(project: Project) -> None:
    from ml_cycle.adapters.outbound.reports import escape

    value = project.data().loc[project.data()["record_id"].isin(project.edited_ids), project.edited_col].iloc[0]
    report = _eda_report(project)
    if any(ch in str(value) for ch in "<>[]()|"):
        assert escape(value) in report, escape(value)
        assert str(value) not in report
