"""Train-stage steps (spec §6): setup, actions, outcomes, derived features, bundles and partitions."""

from __future__ import annotations

import copy
import json
import shutil
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from harness import (
    _PLUGIN_FAULTS,
    ROOT,
    Project,
    _assignment,
    _bundles,
    _cv,
    _derive,
    _eda_report,
    _enabled_models,
    _eval_report,
    _fitted_names,
    _messages,
    _partition,
    _parts,
    _plugin_calls,
    _project_module,
    _result,
    _rows_of,
    _schema_entry,
    _seeded_run,
    _sha,
    _train_artifacts,
    _train_rows,
    _training_report,
    _training_row_sets,
    _unit_count,
    cat,
    lit,
    s,
)
from pytest_bdd import step
from steps_data import _missing_rows

from ml_cycle.core.use_cases import train as train_use_case


# ================================================================ train stage: setup
@step(cat("the CV method is {method:string} with {n:int} splits"))
def _cv_method(project: Project, method: str, n: str) -> None:
    project.set_key("partitioning.cv_strategy.enabled", True)
    project.set_key("partitioning.cv_strategy.method", s(method))
    project.set_key("partitioning.cv_strategy.n_splits", int(n))


@step(cat("CV is disabled"))
def _cv_disabled(project: Project) -> None:
    project.set_key("partitioning.cv_strategy.enabled", False)


@step(cat("the validation and test partitions contain extreme values for {col:string}"))
def _extreme_values(project: Project, col: str) -> None:
    """Partitions depend only on the target, so a validate run of a twin shows which rows are held out."""
    twin = Project(project.tmp / "twin")
    twin.cfg, twin.frame = copy.deepcopy(project.cfg), project.data().copy()
    shutil.copytree(project.root / "plugins", twin.root / "plugins")
    assert twin.run(["--config", str(twin.config_path()), "--stage", "validate"]) == 0
    temp = twin.root / twin.cfg["paths"]["temp_parquet_dir"]
    held = {r for name in ("test", "val") for path in temp.glob(f"*-{name}.parquet")  # no val partition under CV
            for r in pd.read_parquet(path)["record_id"]}
    assert held
    frame = project.data()
    frame[s(col)] = frame[s(col)].astype(object)
    frame.loc[frame["record_id"].isin(held), s(col)] = (project.var(s(col)) or {}).get("max_value", 1e6) - 1


@step(cat("the column {col:string} (?P<has>has|has no) missing values in the training rows"))
def _training_missing(project: Project, col: str, has: str) -> None:
    if has == "has":
        _missing_rows(project, col, "50")  # 5% of the rows: some always land in every fold's training rows
    else:
        assert not project.data()[s(col)].astype(str).isin(["", "nan", "None"]).any()


@step(cat("{col:string} is replaced by random noise independent of every feature"))
def _noise_target(project: Project, col: str) -> None:
    frame = project.data()
    frame[s(col)] = np.random.default_rng(123).normal(1000.0, 100.0, len(frame)).clip(1.0, 9999.0)


@step(cat("one CV fold contains a single distinct target value"))
def _constant_fold(project: Project) -> None:
    """Time-ordered folds: the first 40% of rows (by time) cover the first two validation blocks."""
    project.set_key("partitioning.split_strategy", "temporal")
    project.set_key("partitioning.cv_strategy.method", "time_series_split")
    frame = project.data()
    frame.loc[: int(len(frame) * 0.4), "target_yield"] = 1000.0


@step(cat("a row where {a:string} is {x:number} and {b:string} is {y:number}"))
@step(cat("a row where {a:string} is {x:number}"))
def _a_row(project: Project, a: str, x: str, b: str | None = None, y: str | None = None) -> None:
    frame = project.data()
    row = 10
    project.edited_ids = [str(frame.loc[row, "record_id"])]
    for col, value in ((a, x), (b, y)):
        if col is not None:
            frame[s(col)] = frame[s(col)].astype(object)
            frame.loc[row, s(col)] = float(value)


@step(cat("the (?P<which>candidate {name:string}|baseline) is configured with parameters that make fitting fail"))
def _failing_params(project: Project, which: str, name: str | None = None) -> None:
    if name is None:
        project.cfg["modeling"]["baseline"]["params"]["alpha"] = -1.0  # rejected by Ridge when fitting
    else:
        candidate = next(c for c in project.cfg["modeling"]["candidates"] if c["name"] == s(name))
        candidate["params"]["max_depth"] = -5  # rejected by the estimator's parameter validation at fit


@step(cat("the candidate {name:string} produces a NaN prediction on one fold"))
def _nan_prediction(project: Project, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from ml_cycle.core.domain.estimators import load_registry
    from ml_cycle.shared.config.loader import GENERATED

    estimator = next(c for c in project.cfg["modeling"]["candidates"] if c["name"] == s(name))["estimator"]
    module_name, _, cls_name = load_registry(GENERATED)[estimator]["import_path"].rpartition(".")
    cls = getattr(__import__(module_name, fromlist=[cls_name]), cls_name)
    predict, calls = cls.predict, {"n": 0}

    def flaky(self: Any, X: Any) -> np.ndarray:
        out = np.asarray(predict(self, X), dtype=float)
        calls["n"] += 1
        if calls["n"] == 2:
            out = out.copy()
            out[0] = np.nan
        return out

    monkeypatch.setattr(cls, "predict", flaky)


@step(cat("the {cls:string} plugin (?P<fault>returns two columns while one output is declared|returns one row fewer than it "
          "received|returns text for a numerical output|adds random noise in transform|stores an open file handle when fitted)"))
def _plugin_fault(project: Project, cls: str, fault: str) -> None:
    module = _project_module(project, "feature_engineering.plugins_module")
    name = s(cls)
    if fault == "stores an open file handle when fitted":
        code = (f"_orig_fit = {name}.fit\ndef _f(self, X, y=None):\n    _orig_fit(self, X, y)\n"
                f"    self.handle_ = open(__file__ if '__file__' in globals() else 'x', 'a')\n    return self\n{name}.fit = _f\n")
    else:
        code = f"_orig_transform = {name}.transform\n" + _PLUGIN_FAULTS[fault] + f"{name}.transform = _t\n"
    module.write_text(module.read_text(encoding="utf-8") + "\n\n" + code, encoding="utf-8")


@step(cat("the custom metric (?P<fault>raises an exception|returns NaN) at compute time"))
def _metric_fault(project: Project, fault: str) -> None:
    module = project.root / project.cfg["paths"]["custom_metrics_module"]
    body = "raise RuntimeError('metric failed on purpose')" if fault == "raises an exception" else "return float('nan')"
    module.write_text(module.read_text(encoding="utf-8") + "\n\ndef asymmetric_underprediction_penalty(y_true, y_pred, "
                      f"**kwargs):\n    {body}\n", encoding="utf-8")


@step(cat("an estimator raises an unexpected exception outside the fitting guard"))
def _unexpected(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    from ml_cycle.core.domain import estimators

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("unexpected failure while building an estimator")

    monkeypatch.setattr(estimators, "make_estimator", boom)


@step(cat("run {alias:string} has stage {done:string} completed and stage {failed:string} failed"))
def _completed_and_failed(project: Project, alias: str, done: str, failed: str) -> None:
    assert s(done) == "validate"
    project.new_run(s(alias), "validate")

    def fail(manifest: dict[str, Any]) -> None:
        manifest["stages"]["eda"] = {"status": "skipped"}
        manifest["stages"][s(failed)] = {"status": "failed", "errors": ["E-TRN-001"], "warnings": [], "artifacts": []}

    project.edit_manifest(s(alias), fail)


@step(cat("the lock of {alias:string} belongs to a process on this host that no longer exists"))
def _stale_lock(project: Project, alias: str) -> None:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    owner = {"host": socket.gethostname(), "pid": dead.pid, "started_at": datetime.now(UTC).isoformat()}
    project.manifest_file(s(alias)).with_name(f"{project.runs[s(alias)]}.lock").write_text(json.dumps(owner))


# ---------------------------------------------------------------- promotion inputs (no training run)
@step(cat("the baseline selection score is {base:number} and the top candidate selection score is {cand:number}"))
def _scores(project: Project, base: str, cand: str) -> None:
    project.case = {"baseline": [float(base)] * 5, "candidates": {"lightgbm_reg": [float(cand)] * 5}}


@step(cat("candidates {a:string} and {b:string} have the same rmse and mae to 6 decimals"))
@step(cat("candidates {a:string} and {b:string} have the same rmse to 6 decimals"))
def _tied(project: Project, a: str, b: str) -> None:
    project.case = {"baseline": [20.0] * 5, "candidates": {s(a): [9.5] * 5, s(b): [9.5000001] * 5},
                    "mae": {s(a): 7.0, s(b): 7.0}}


@step(cat("{name:string} has the lower mae"))
def _lower_mae(project: Project, name: str) -> None:
    project.case["mae"][s(name)] -= 0.5


@step(cat("the top candidate beats the baseline by {pct:number} but its fold scores have a standard deviation larger "
          "than the difference"))
def _noisy(project: Project, pct: str) -> None:
    lift = float(pct.rstrip("%")) / 100
    mean = 10.0 * (1 - lift)
    project.case = {"baseline": [10.0] * 5, "candidates": {"lightgbm_reg": [mean - 2, mean + 2, mean - 1, mean + 1, mean]}}


@step(cat("champion promotion is decided"))
def _decide(project: Project) -> None:
    from ml_cycle.core.domain.estimators import ModelFactory, load_registry
    from ml_cycle.core.domain.metrics import metric_suite
    from ml_cycle.shared.config.loader import GENERATED
    from ml_cycle.shared.errors import Notices

    cfg = copy.deepcopy(project.cfg)
    notices = Notices()
    suite = metric_suite(cfg, GENERATED, None)
    trainer = train_use_case.Trainer(cfg, ModelFactory(cfg, load_registry(GENERATED), 42), suite, notices, None,
                                     lambda *_: None)
    primary, tie = cfg["modeling"]["primary_metric"], cfg["modeling"].get("tie_breaker_metric")
    worst = -1e9 if suite.greater_is_better[primary] else 1e9

    def scores(name: str, role: str, values: list[float], mae: float | None = None) -> Any:
        folds = {primary: list(values)}
        if tie and tie != primary:
            folds[tie] = [mae if mae is not None else 0.0] * len(values)
        return train_use_case.ModelScores(name, role, {}, folds=folds)

    case = project.case
    candidates = [scores(n, "candidate", v, case.get("mae", {}).get(n)) for n, v in case["candidates"].items()]
    order = [c["name"] for c in cfg["modeling"]["candidates"]]
    candidates.sort(key=lambda c: order.index(c.name))
    promotion, ranking = trainer.decide(scores(cfg["modeling"]["baseline"]["name"], "baseline", case["baseline"]),
                                        candidates, scores("naive_reference", "naive", [worst] * 5), True)
    project.decision = {"promotion": promotion, "ranking": ranking, "notices": notices.items}


@step(cat("the pipeline runs with stage {stage:string} twice with random_state {seed:int}"))
def _twice_seeded(project: Project, stage: str, seed: str) -> None:
    for _ in range(2):
        _seeded_run(project, stage, int(seed))


@step(cat("the pipeline runs with stage {stage:string} once with random_state {seed:int}"))
def _once_seeded(project: Project, stage: str, seed: str) -> None:
    _seeded_run(project, stage, int(seed))


@step(cat("the pipeline runs with stage {stage:string} twice"))
def _twice(project: Project, stage: str) -> None:
    for _ in range(2):
        _seeded_run(project, stage, None)


# ================================================================ train stage: outcomes
@step(cat("the training log shows {name:string} finished before any candidate started"))
def _baseline_first(project: Project, name: str) -> None:
    events = [e for e in project.latest_events() if e.get("stage") == "train"]
    finished = next(i for i, e in enumerate(events) if e["message"] == "model finished" and e["context"]["model"] == s(name))
    started = [i for i, e in enumerate(events) if e["message"] == "model started" and e["context"]["role"] == "candidate"]
    assert started and finished < min(started), (finished, started)


@step(cat("the cv metrics contain {n:int} folds for the baseline and every enabled candidate"))
def _n_folds(project: Project, n: str) -> None:
    cv = _cv(project)
    for name in _enabled_models(project):
        assert set(cv.loc[cv["model_name"] == name, "fold"].dropna().astype(int)) == set(range(int(n))), name


@step(cat("every model was scored on the same row indices for each fold"))
def _same_rows(project: Project) -> None:
    result = _result(project)
    held = [set(sp.test_rows) for sp in result.splits]
    assert all(not (a & b) for i, a in enumerate(held) for b in held[i + 1:])
    assert set().union(*held) == set(range(result.rows_used))
    cv = _cv(project)
    counts = cv[cv["fit_status"] == "ok"].groupby("model_name")["fold"].nunique()
    assert (counts == len(result.splits)).all(), counts


@step(cat("the cv metrics contain no rows for {name:string}"))
def _no_rows(project: Project, name: str) -> None:
    assert (_cv(project)["model_name"] != s(name)).all()


@step(cat("{name:string} is not ranked for promotion"))
def _not_ranked(project: Project, name: str) -> None:
    assert s(name) not in _result(project).ranking


@step(cat("the cv metrics show fit_status {status:string} for {name:string}"))
def _fit_status(project: Project, status: str, name: str) -> None:
    rows = _cv(project)[_cv(project)["model_name"] == s(name)]
    assert len(rows) and (rows["fit_status"] == s(status)).all() and rows["value"].isna().all(), rows


@step(cat("the cv metrics contain rows with model_role {role:string} for every fold"))
def _role_rows(project: Project, role: str) -> None:
    cv = _cv(project)
    folds = set(cv.loc[cv["model_role"] == s(role), "fold"].dropna().astype(int))
    assert folds == {sp.label for sp in _result(project).splits}, folds


@step(cat("the cv metrics still report the per-fold selection scores"))
def _per_fold(project: Project) -> None:
    cv = _cv(project)
    primary = project.cfg["modeling"]["primary_metric"]
    rows = cv[(cv["model_role"] == "baseline") & (cv["metric"] == primary)]
    assert (rows["split"] == "cv_fold").all() and rows["value"].notna().all() and len(rows) == len(_result(project).splits)


@step(cat("the fitted feature names (?P<verb>include|do not include) ({one:string}|{many:list})"))
def _feature_names(project: Project, verb: str, one: str | None = None, many: str | None = None) -> None:
    expected = [s(one)] if one else lit(many)
    names = _fitted_names(project)
    for name in expected:
        assert (name in names) == (verb == "include"), (name, names)


@step(cat("the fitted feature names contain no column derived from {cols:list}"))
def _no_derived_from(project: Project, cols: str) -> None:
    names = _fitted_names(project)
    for col in lit(cols):
        assert not [n for n in names if n == col or n.startswith(f"{col}__")], (col, names)


@step(cat("the variable {name:string} is excluded from X"))
def _excluded(project: Project, name: str) -> None:
    names = _fitted_names(project)
    assert not [n for n in names if n == s(name) or n.startswith(f"{s(name)}__")], names


@step(cat("an Optuna study ran for {a:string} and {b:string} only"))
def _studies(project: Project, a: str, b: str) -> None:
    assert sorted(st.candidate for st in _result(project).studies) == sorted([s(a), s(b)])


@step(cat("each study used a TPESampler seeded with {seed:int}"))
def _sampler(project: Project, seed: str) -> None:
    assert all(st.sampler == "TPESampler" and st.seed == int(seed) for st in _result(project).studies)


@step(cat("the training report lists the best parameters of each study"))
def _report_best(project: Project) -> None:
    report = _training_report(project)
    for st in _result(project).studies:
        assert st.best_params and all(key.replace("_", "\\_") in report for key in st.best_params), st


@step(cat("the best trial found so far is used"))
def _best_used(project: Project) -> None:
    cv = _cv(project)
    for st in _result(project).studies:
        assert st.stop_reason == "timeout" and st.best_params, st
        params = json.loads(cv.loc[cv["model_name"] == st.candidate, "params_json"].iloc[0])
        assert {k: params[k] for k in st.best_params} == st.best_params


@step(cat("the {base:string} estimator inside {ensemble:string} uses the best parameters of the {study:string} study"))
def _ensemble_tuned(project: Project, base: str, ensemble: str, study: str) -> None:
    best = next(st for st in _result(project).studies if st.candidate == s(study)).best_params
    cv = _cv(project)
    params = json.loads(cv.loc[cv["model_name"] == s(ensemble), "params_json"].iloc[0])[s(base)]
    assert {k: params[k] for k in best} == best, (params, best)


@step(cat("the promotion decision in the run manifest uses CV scores only"))
def _cv_only(project: Project) -> None:
    promotion, cv = project.manifest()["promotion"], _cv(project)
    primary = promotion["primary_metric"]
    mean = cv[(cv["metric"] == primary) & (cv["split"] == "cv_fold")].groupby("model_name")["value"].mean()
    assert promotion["baseline_score"] == pytest.approx(mean[project.cfg["modeling"]["baseline"]["name"]])
    assert promotion["candidate_score"] == pytest.approx(mean[promotion["top_candidate"]])


@step(cat("the test partition file is written but never opened for reading"))
@step(cat("the test partition file is never opened for reading"))
def _test_unread(project: Project) -> None:
    (test,) = [a for a in project.manifest()["stages"]["validate"]["artifacts"] if a["kind"] == "test_split"]
    path = str(Path(test["path"]).resolve())
    assert Path(path).is_file() and path not in project.reads, [r for r in project.reads if "test" in r]


@step(cat("the models_dir contains bundles with roles {roles:string}"))
def _roles(project: Project, roles: str) -> None:
    bundles = _train_artifacts(project, "model_bundle")
    # The roles column lists role kinds: save_all_candidates may persist several "candidate" bundles.
    assert {a["role"] for a in bundles} == {r.strip() for r in s(roles).split(",")}, bundles
    assert sum(a["role"] in ("champion", "baseline_champion") for a in bundles) == 1, bundles
    assert all(Path(a["path"]).is_file() for a in bundles)


@step(cat("the champion is the (?P<who>candidate|baseline)"))
def _champion_is(project: Project, who: str) -> None:
    if project.decision is not None:
        promotion = project.decision["promotion"]
    elif project.exit_codes:
        promotion = project.manifest()["promotion"]
    else:  # setup before a run: make the decision certain
        if who == "candidate":
            project.cfg["modeling"]["baseline"]["params"]["alpha"] = 1e9  # predicts ~the mean: every candidate wins
        else:
            project.set_key("modeling.min_baseline_lift_pct", 1e6)
        return
    baseline = project.cfg["modeling"]["baseline"]["name"]
    assert (promotion["champion"] == baseline) == (who == "baseline"), promotion


@step(cat("the lift is ({value:number}|undefined)"))
def _lift(project: Project, value: str | None = None) -> None:
    lift = project.decision["promotion"]["lift_pct"]
    assert lift is None if value is None else lift == pytest.approx(float(value), abs=1e-9), lift


@step(cat("{name:string} is the top-ranked candidate"))
def _top_ranked(project: Project, name: str) -> None:
    assert project.decision["ranking"][0] == s(name), project.decision["ranking"]


@step(cat("the training report states the baseline score, top candidate score, lift and threshold"))
def _report_decision(project: Project) -> None:
    report, p = _training_report(project), project.manifest()["promotion"]
    for label in ("Baseline score", "Top candidate score", "Lift", "Threshold"):
        assert f"| {label}" in report, label
    assert f"{p['baseline_score']:.4f}" in report and f"{p['candidate_score']:.4f}" in report
    assert f"{p['min_baseline_lift_pct']:.1f}%" in report


@step(cat("the run manifest promotion block validates against the run manifest schema"))
def _promotion_schema(project: Project) -> None:
    from jsonschema import Draft202012Validator

    schema = json.loads((ROOT / "specs/data/schemas/run_manifest.schema.json").read_text(encoding="utf-8"))
    errors = list(Draft202012Validator(schema).iter_errors(project.manifest()))
    assert not errors, [e.message for e in errors]


@step(cat("the run manifest promotion block records the naive score"))
def _naive_score(project: Project) -> None:
    cv, p = _cv(project), project.manifest()["promotion"]
    rows = cv[(cv["model_role"] == "naive") & (cv["metric"] == p["primary_metric"])]
    assert p["naive_score"] == pytest.approx(rows["value"].mean())


@step(cat("the (?P<which>EDA|training|evaluation) report contains a Leakage Audit Warning block"))
def _leakage_block(project: Project, which: str) -> None:
    report = {"training": _training_report, "EDA": _eda_report, "evaluation": _eval_report}[which](project)
    assert "## Leakage Audit Warning" in report


@step(cat("the exclusion is listed in the Leakage Audit Warning of the training report"))
def _exclusion_listed(project: Project) -> None:
    section = _training_report(project).split("## Leakage Audit Warning", 1)[1].split("## Run Notices")[0]
    assert "I-LEAK-001" in section and "inspection\\_score" in section, section


@step(cat("the training report states that no HITL overrides were applied"))
def _no_hitl_report(project: Project) -> None:
    assert "No HITL overrides were applied." in _training_report(project)


@step(cat("the manifest of {alias:string} has no hitl block"))
def _no_hitl(project: Project, alias: str) -> None:
    assert project.manifest_of(s(alias))["hitl"] is None


@step(cat("every persisted bundle's pipeline was fitted on exactly the Train+Val rows"))
def _refit_rows(project: Project) -> None:
    train_val = _partition(project, "train")
    temps = pd.to_numeric(train_val["sensor_temp_c"]).dropna().to_numpy()
    for bundle in _bundles(project):
        pipeline = bundle["pipeline"]
        edges = pipeline.named_steps["derive"].state_["temp_bin"]["edges"]
        assert edges == pytest.approx(np.unique(np.quantile(temps, np.linspace(0, 1, 6))).tolist())
        imputer = pipeline.named_steps["preprocess"].fitted("sensor_temp_c").named_steps["impute"]
        assert imputer.statistics_[0] == pytest.approx(np.median(temps))


@step(cat("the error message names the metric and the fold"))
def _names_metric_fold(project: Project) -> None:
    primary = project.cfg["modeling"]["primary_metric"]
    assert any(primary in m and "fold" in m for m in _messages(project, "ERROR")), _messages(project, "ERROR")


@step(cat("the daily log contains the traceback"))
def _log_traceback(project: Project) -> None:
    assert any("Traceback" in str(e["context"].get("traceback", "")) for e in project.latest_events())


@step(cat("the console output contains no traceback"))
def _console_clean(project: Project, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture) -> None:
    captured = capsys.readouterr()
    assert "Traceback" not in captured.out + captured.err and "Traceback" not in caplog.text


@step(cat("no artifact of {alias:string} is modified"))
def _unmodified(project: Project, alias: str) -> None:
    before = project.artifact_hashes[s(alias)]
    assert {p: _sha(Path(p)) for p in before} == before


@step(cat("the value of {name:string} for that row before imputation is ({value:number}|missing)"))
def _derived_value(project: Project, name: str, value: str | None = None) -> None:
    row = _rows_of(project.snapshot(), project.edited_ids)
    got = _derive(project).compute(row).frame[s(name)].iloc[0]
    assert pd.isna(got) if value is None else got == pytest.approx(float(value)), got


@step(cat("the fitted (?P<state>bin edges|group means|plugin group means) of {name:string} equals the value computed on "
          "the train partition only"))
def _fitted_state(project: Project, state: str, name: str) -> None:
    (split,) = _result(project).splits
    derive = split.preprocessor.named_steps["derive"]
    train = _train_rows(project)
    temp = pd.to_numeric(train["sensor_temp_c"])
    spec = next(d for d in project.cfg["feature_engineering"]["derived_features"] if d["name"] == s(name))
    if state == "bin edges":
        n_bins = spec["params"]["n_bins"]
        assert derive.state_[s(name)]["edges"] == pytest.approx(np.unique(np.quantile(temp.dropna(), np.linspace(0, 1, n_bins + 1))).tolist())
        return
    group = train[spec["inputs"][1]].astype(str)
    stats = temp.groupby(group).agg(["mean", "count"])
    expected = stats.loc[stats["count"] >= spec["params"].get("min_count", 1), "mean"].to_dict()
    got = derive.state_[s(name)]["means"] if state == "group means" else derive.state_[s(name)].group_means_
    assert {str(k): v for k, v in got.items()} == pytest.approx(expected)


@step(cat("for every fold the fitted bin edges of {name:string} equal those computed on that fold's training rows"))
def _fold_edges(project: Project, name: str) -> None:
    train = _train_rows(project)
    for split in _result(project).splits:
        temp = pd.to_numeric(train.loc[split.train_rows, "sensor_temp_c"]).dropna()
        edges = split.preprocessor.named_steps["derive"].state_[s(name)]["edges"]
        assert edges == pytest.approx(np.unique(np.quantile(temp, np.linspace(0, 1, 6))).tolist()), split.label


@step(cat("for every fold the fitted imputer median equals the median of that fold's training rows"))
def _fold_medians(project: Project) -> None:
    train = _train_rows(project)
    for split in _result(project).splits:
        imputer = split.preprocessor.named_steps["preprocess"].fitted("sensor_temp_c").named_steps["impute"]
        assert imputer.statistics_[0] == pytest.approx(pd.to_numeric(train.loc[split.train_rows, "sensor_temp_c"]).median())


@step(cat("the fitted (?P<component>imputer|scaler|encoder) parameter for {name:string} equals {statistic:string} computed on "
          "the train partition only"))
def _fitted_component(project: Project, component: str, name: str, statistic: str) -> None:
    (split,) = _result(project).splits
    fitted = split.preprocessor.named_steps["preprocess"].fitted(s(name))
    column = _train_rows(project)[s(name)]
    if component == "imputer":
        assert fitted.named_steps["impute"].statistics_[0] == pytest.approx(pd.to_numeric(column).median())
    elif component == "scaler":
        x = pd.to_numeric(column)
        scaler = fitted.named_steps["scale"]
        assert scaler.center_[0] == pytest.approx(x.median())
        assert scaler.scale_[0] == pytest.approx(x.quantile(0.75) - x.quantile(0.25))
    else:
        categories = set(fitted.named_steps["encode"].categories_[0])
        assert categories == set(column.dropna().astype(str)), categories


@step(cat("every call to {call:string} received only training rows and y None"))
def _fit_rows(project: Project, call: str) -> None:
    allowed = _training_row_sets(project)
    for c in _plugin_calls(project, call):
        assert c["y"] is None and set(c["index"]) in allowed, (len(c["index"]), c["y"] is None)


@step(cat("every call to {call:string} received the target of exactly its training rows"))
def _fit_target(project: Project, call: str) -> None:
    train = _train_rows(project)
    allowed = _training_row_sets(project)
    for c in _plugin_calls(project, call):
        assert set(c["index"]) in allowed
        assert c["y"] == pytest.approx(train.loc[c["index"], "target_yield"].astype(float).tolist())


@step(cat("no call to {call:string} received a target column"))
def _no_target(project: Project, call: str) -> None:
    target = next(v["name"] for v in project.cfg["variables"] if v["dependency"] == "dependent")
    assert all(target not in c["columns"] for c in _plugin_calls(project, call))


@step(cat("the derived feature values of both runs are identical"))
def _derived_identical(project: Project) -> None:
    first, second = project.training_results[-2:]
    rows = project.snapshot()
    a = first.persisted[0].pipeline.named_steps["derive"].compute(rows).frame
    b = second.persisted[0].pipeline.named_steps["derive"].compute(rows).frame
    pd.testing.assert_frame_equal(a, b)


@step(cat("the bundle input_schema lists only declared raw columns"))
def _raw_columns_only(project: Project) -> None:
    declared = {v["name"] for v in project.cfg["variables"]}
    for bundle in _bundles(project):
        names = [e["name"] for e in bundle["input_schema"]]
        assert names and set(names) <= declared, names


# ---------------------------------------------------------------- bundles
@step(cat("every bundle deserializes into a dictionary with keys {keys:list}"))
def _bundle_keys(project: Project, keys: str) -> None:
    for bundle in _bundles(project):
        assert sorted(bundle) == sorted(lit(keys))


@step(cat("metadata contains run_id, model_name, role, timestamp, config_snapshot, dataset_sha256, target, library_versions "
          "and metrics"))
def _metadata(project: Project) -> None:
    keys = {"run_id", "model_name", "role", "timestamp", "config_snapshot", "dataset_sha256", "target",
            "library_versions", "metrics"}
    for bundle in _bundles(project):
        assert keys <= set(bundle["metadata"]), set(bundle["metadata"])


@step(cat("input_schema lists {name:string} with min_value {lo:number}, max_value {hi:number} and out_of_range_action {action:string}"))
def _schema_range(project: Project, name: str, lo: str, hi: str, action: str) -> None:
    entry = _schema_entry(project, s(name))
    assert (entry["min_value"], entry["max_value"], entry["out_of_range_action"]) == (float(lo), float(hi), s(action))


@step(cat("input_schema lists {name:string} with categories {cats:list}"))
def _schema_categories(project: Project, name: str, cats: str) -> None:
    assert _schema_entry(project, s(name))["categories"] == lit(cats)


@step(cat("every {ext:string} in models_dir has a {sidecar:string} sidecar"))
def _sidecars(project: Project, ext: str, sidecar: str) -> None:
    models = project.root / project.cfg["paths"]["models_dir"]
    bundles = list(models.glob(f"*{s(ext)}"))
    assert bundles and all(b.with_name(b.name.removesuffix(s(ext)) + s(sidecar)).is_file() for b in bundles)


@step(cat("the sidecar contains the SHA-256 of the bundle bytes"))
def _sidecar_hash(project: Project) -> None:
    for b in (project.root / project.cfg["paths"]["models_dir"]).glob("*.pkl"):
        assert b.with_name(b.name + ".sha256").read_text(encoding="ascii") == _sha(b) + "\n"


@step(cat("the train, validation and test partitions share no {col:string}"))
def _disjoint(project: Project, col: str) -> None:
    sets = [set(f[s(col)]) for f in _parts(project).values()]
    assert all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:])


@step(cat("the union of the partitions equals the validated snapshot"))
def _union(project: Project) -> None:
    ids = [i for f in _parts(project).values() for i in f["record_id"]]
    assert sorted(ids) == sorted(project.snapshot()["record_id"])


@step(cat("the test partition holds {pct:number} of the (?P<unit>rows|groups) within 1 (row|group)"))
def _test_share(project: Project, pct: str, unit: str) -> None:
    parts = _parts(project)
    total = sum(_unit_count(f, unit) for f in parts.values())
    assert abs(_unit_count(parts["test"], unit) - total * float(pct.rstrip("%")) / 100) <= 1


@step(cat("the validation partition holds {pct:number} of the remaining (?P<unit>rows|groups) within 1 (row|group)"))
def _val_share(project: Project, pct: str, unit: str) -> None:
    parts = _parts(project)
    remaining = _unit_count(parts["train"], unit) + _unit_count(parts["val"], unit)
    assert abs(_unit_count(parts["val"], unit) - remaining * float(pct.rstrip("%")) / 100) <= 1


@step(cat("no {col:string} value appears in more than one partition"))
def _group_once(project: Project, col: str) -> None:
    sets = [set(f[s(col)]) for f in _parts(project).values()]
    assert all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:])


@step(cat("no {col:string} value appears in more than one {fold:string}"))
def _group_one_fold(project: Project, col: str, fold: str) -> None:
    train = _parts(project)["train"]
    assert (train.groupby(s(col))[s(fold)].nunique() == 1).all()


@step(cat("every {col:string} in the train partition is earlier than every {col2:string} in the test partition"))
def _earlier(project: Project, col: str, col2: str) -> None:
    parts = _parts(project)
    assert parts["train"][s(col)].max() < parts["test"][s(col2)].min()


@step(cat("rows sharing an {col:string} are in the same partition"))
def _same_partition(project: Project, col: str) -> None:
    labelled = pd.concat([f.assign(_p=name) for name, f in _parts(project).items()])
    assert (labelled.groupby(s(col))["_p"].nunique() == 1).all()


@step(cat("the share of each target decile in the test partition is within {pp:int} percentage points of the full dataset"))
def _decile_share(project: Project, pp: str) -> None:
    snap, test = project.snapshot(), _parts(project)["test"]
    edges = np.quantile(snap["target_yield"], np.linspace(0, 1, 11))
    full = pd.cut(snap["target_yield"], edges, include_lowest=True).value_counts(normalize=True).sort_index()
    held = pd.cut(test["target_yield"], edges, include_lowest=True).value_counts(normalize=True).sort_index()
    assert ((held - full).abs() * 100 <= int(pp)).all(), (held - full)


@step(cat("no validation partition file is written"))
def _no_val(project: Project) -> None:
    assert "val" not in _parts(project)


@step(cat("the train partition has a {col:string} column with values {lo:int} to {hi:int}"))
def _fold_column(project: Project, col: str, lo: str, hi: str) -> None:
    assert sorted(_parts(project)["train"][s(col)].unique()) == list(range(int(lo), int(hi) + 1))


@step(cat("both are Parquet files with Snappy compression"))
def _snappy(project: Project) -> None:
    import pyarrow.parquet as pq

    run_id = project.manifest()["run_id"]
    for name in ("train", "test"):
        meta = pq.ParquetFile(project.root / project.cfg["paths"]["temp_parquet_dir"] / f"{run_id}-{name}.parquet").metadata
        assert all(meta.row_group(0).column(i).compression == "SNAPPY" for i in range(meta.num_columns))


@step(cat("both runs with random_state {seed:int} have identical partition assignments"))
def _same_assignment(project: Project, seed: str) -> None:
    ids = [r for sd, r in project.seeded_runs if sd == int(seed)]
    assert len(ids) == 2 and _assignment(project, ids[0]) == _assignment(project, ids[1])


@step(cat("the run with random_state {seed:int} has different partition assignments"))
def _different_assignment(project: Project, seed: str) -> None:
    other = next(r for sd, r in project.seeded_runs if sd == int(seed))
    reference = next(r for sd, r in project.seeded_runs if sd != int(seed))
    assert _assignment(project, other) != _assignment(project, reference)


# ================================================================ binary classification (spec 3.1)
def _mean_score(project: Project, model: str, metric: str) -> float:
    cv = _cv(project)
    rows = cv[(cv["model_name"] == model) & (cv["metric"] == metric)]
    assert len(rows) == project.cfg["partitioning"]["cv_strategy"]["n_splits"], (model, metric, len(rows))
    return float(rows["value"].mean())


@step(cat("the mean {metric:string} of the champion in the cv metrics is at least {low:number}"))
def _champion_mean(project: Project, metric: str, low: str) -> None:
    assert _mean_score(project, project.manifest()["promotion"]["champion"], s(metric)) >= float(low)


@step(cat("the mean {metric:string} of {model:string} in the cv metrics is at least {low:number}"))
def _model_mean(project: Project, metric: str, model: str, low: str) -> None:
    found = _mean_score(project, s(model), s(metric))
    assert found >= float(low), found


@step(cat("every persisted bundle gives probabilities between 0 and 1"))
def _bundle_probabilities(project: Project) -> None:
    test = project.artifact("test")
    bundles = _bundles(project)
    assert bundles
    for bundle in bundles:
        p = bundle["pipeline"].predict_proba(test[[c["name"] for c in bundle["input_schema"]]])
        assert p.shape == (len(test), 2) and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
        assert p[:, 1].std() > 0


@step(cat("every persisted bundle records the classes {classes:list} with positive class {positive:string}"))
def _bundle_classes(project: Project, classes: str, positive: str) -> None:
    train, target = project.artifact("train"), "inspection_result"
    for bundle in _bundles(project):
        meta = bundle["metadata"]
        assert bundle["schema_version"] == "1.2" and meta["task_type"] == "binary" and "target_range" not in meta
        assert meta["classes"] == lit(classes) and meta["positive_class"] == s(positive)
        assert meta["class_counts"] == {c: int((train[target] == c).sum()) for c in meta["classes"]}


@step(cat("the training report says that class weights shift the probabilities"))
def _report_class_weights(project: Project) -> None:
    section = _training_report(project).split("## 3. Partitioning", 1)[1].split("## 4.")[0]
    assert "Class weights shift the probabilities" in section and "| Class weighting | balanced |" in section, section
