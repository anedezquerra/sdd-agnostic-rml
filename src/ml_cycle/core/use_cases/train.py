"""The train stage: benchmarking, tuning, promotion and final refit (spec §6, FR-MOD-02…07, FR-FE-02…06).

Preprocessing (derived features + ``FeatureBuilder``) is fitted once per fold on that fold's training
rows and shared by every model, so all models see identical folds and identical features (FR-MOD-03);
fitting ``derive → preprocess → model`` as one pipeline on the same rows gives the same result. Only
the final refit on all Train+Val rows builds the full pipelines that are persisted (FR-MOD-06).
"""

from __future__ import annotations

import io
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml_cycle.core.domain.estimators import ModelFactory, target_wrapped
from ml_cycle.core.domain.features import DerivedFeatures, outlier_bounds, outlier_mask, output_columns
from ml_cycle.core.domain.metrics import CUSTOM_PREFIX, MetricSuite
from ml_cycle.core.domain.partitioning import CV_FOLD
from ml_cycle.core.domain.preprocessing import FeatureBuilder, feature_specs, is_feature
from ml_cycle.core.domain.selection import Ranked, beats, promote, rank
from ml_cycle.shared.errors import Notices, PipelineError

ACQUISITION_ORDER = {"long_before_target": 0, "near_target": 1, "after_target": 2}
Progress = Callable[[str, dict[str, Any]], None]


# ---------------------------------------------------------------------- configuration views
@dataclass
class TrainingSetup:
    """What the configuration says about X, y and weights."""

    target: str
    target_transform: str
    weight: str | None
    raw_inputs: list[str]
    derived_specs: list[dict[str, Any]]
    feature_specs: list[Any]
    outlier_cfg: dict[str, Any]
    training_action: str
    add_missing_indicators: bool
    random_state: int
    numeric_raw_features: list[str]


def training_setup(cfg: dict[str, Any]) -> TrainingSetup:
    variables = cfg["variables"]
    target = next(v for v in variables if v["dependency"] == "dependent")
    weight = next((v["name"] for v in variables if v["type"] == "sample_weight"), None)
    derived = list((cfg.get("feature_engineering") or {}).get("derived_features", []))
    declared = {v["name"] for v in variables}
    features = [v["name"] for v in variables if is_feature(v)]
    inputs = [i for d in derived for i in d["inputs"] if i in declared]
    raw_inputs = list(dict.fromkeys([v["name"] for v in variables if v["name"] in set(features) | set(inputs)]))
    derived_columns = [(column, kind, d) for d in derived for column, kind in output_columns(d)]
    specs = feature_specs(cfg, derived_columns, excluded=set())
    eda = cfg.get("analytic_eda", {})
    outliers = eda.get("outlier_detection", {})
    return TrainingSetup(
        target=target["name"], target_transform=target.get("target_transform", "none"), weight=weight,
        raw_inputs=raw_inputs, derived_specs=derived, feature_specs=specs, outlier_cfg=outliers,
        training_action=outliers.get("training_action", "flag_only"),
        add_missing_indicators=bool(eda.get("missingness", {}).get("add_missing_indicators", False)),
        random_state=int(cfg["project"]["random_state"]),
        numeric_raw_features=[s.name for s in specs if s.kind == "numerical" and not s.derived])


def inherited_acquisition(cfg: dict[str, Any]) -> dict[str, str]:
    """Acquisition time of every derived feature: the latest of its inputs (FR-FE-03)."""
    times = {v["name"]: v["acquisition_time"] for v in cfg["variables"]}
    for d in (cfg.get("feature_engineering") or {}).get("derived_features", []):
        latest = max((times.get(i, "long_before_target") for i in d["inputs"]), key=ACQUISITION_ORDER.__getitem__)
        times[d["name"]] = latest
    return times


# ---------------------------------------------------------------------- results
@dataclass
class Split:
    """One CV fold or the validation split, with preprocessing fitted on its training rows."""

    label: int | None
    train_rows: pd.Index
    test_rows: pd.Index
    X_train: pd.DataFrame
    y_train: np.ndarray
    w_train: np.ndarray | None
    X_test: pd.DataFrame
    y_test: np.ndarray
    w_test: np.ndarray | None
    preprocessor: Pipeline

    @property
    def n_features(self) -> int:
        return int(self.X_train.shape[1])


@dataclass
class ModelScores:
    name: str
    role: str  # naive | baseline | candidate
    params: dict[str, Any]
    status: str = "ok"
    reason: str | None = None
    folds: dict[str, list[float]] = field(default_factory=dict)  # metric -> score per split

    def mean(self, metric: str) -> float:
        values = self.folds.get(metric, [])
        return float(np.mean(values)) if values and not any(math.isnan(v) for v in values) else float("nan")

    def std(self, metric: str) -> float | None:
        values = self.folds.get(metric, [])
        return float(np.std(values, ddof=1)) if len(values) > 1 and not any(math.isnan(v) for v in values) else None


@dataclass
class Study:
    candidate: str
    trials: int
    stop_reason: str
    best_params: dict[str, Any] | None
    best_score: float | None
    sampler: str
    seed: int


@dataclass
class Persisted:
    name: str
    role: str
    pipeline: Pipeline
    libraries: list[str]
    scores: ModelScores


@dataclass
class TrainingResult:
    split_kind: str  # cv_fold | validation
    splits: list[Split]
    models: list[ModelScores]
    promotion: dict[str, Any]
    ranking: list[str]
    persisted: list[Persisted]
    studies: list[Study]
    tuning_enabled: bool
    derived_summary: list[dict[str, Any]]
    feature_summary: list[dict[str, Any]]
    feature_names: list[str]
    dropped_constant: list[str]
    rows_used: int
    partition_rows: dict[str, int]
    target_range: dict[str, float]
    cv_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)


# ---------------------------------------------------------------------- the stage
class Trainer:
    """Runs the train stage on the Train(+Val) partitions; never sees the Test partition."""

    def __init__(self, cfg: dict[str, Any], factory: ModelFactory, suite: MetricSuite, notices: Notices,
                 plugin_module: str | None, progress: Progress) -> None:
        self.cfg = cfg
        self.setup = training_setup(cfg)
        self.factory = factory
        self.suite = suite
        self.notices = notices
        self.plugin_module = plugin_module
        self.progress = progress
        modeling = cfg["modeling"]
        self.primary = modeling["primary_metric"]
        self.tie_breaker = modeling.get("tie_breaker_metric")
        self.selection_metrics = [m for m in (self.primary, self.tie_breaker) if m]
        self.undefined: dict[tuple[str, str], int] = {}
        self.dropped_constant: set[str] = set()

    # ------------------------------------------------------------ pipelines
    def preprocessor(self) -> Pipeline:
        s = self.setup
        return Pipeline([
            ("derive", DerivedFeatures(s.derived_specs, self.plugin_module)),
            ("preprocess", FeatureBuilder(s.feature_specs, s.add_missing_indicators,
                                          s.outlier_cfg if s.training_action == "winsorize" else None,
                                          s.random_state)),
        ])

    def full_pipeline(self, name: str) -> Pipeline:
        return Pipeline(list(self.preprocessor().steps) + [
            ("model", target_wrapped(self.factory.build(name), self.setup.target_transform))])

    def _training_rows(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Drop flagged outliers from training rows only when ``training_action`` is ``drop_from_train``."""
        if self.setup.training_action != "drop_from_train" or not self.setup.numeric_raw_features:
            return frame
        bounds = {c: outlier_bounds(pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float),
                                    self.setup.outlier_cfg) for c in self.setup.numeric_raw_features}
        return frame.loc[~outlier_mask(frame, self.setup.numeric_raw_features, bounds)]

    def _xyw(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
        s = self.setup
        weights = None if s.weight is None else frame[s.weight].to_numpy(dtype=float)
        return frame[s.raw_inputs], frame[s.target].to_numpy(dtype=float), weights

    def make_splits(self, train: pd.DataFrame, val: pd.DataFrame | None) -> tuple[str, list[Split]]:
        pairs: list[tuple[int | None, pd.DataFrame, pd.DataFrame]]
        if val is None:
            # time_series_split trains on everything before the held-out block (fold -1 = the lead-in chunk
            # that is never held out); the other methods train on every other fold.
            expanding = self.cfg["partitioning"]["cv_strategy"].get("method") == "time_series_split"
            labels = sorted(int(k) for k in train[CV_FOLD].unique() if k >= 0)
            pairs = [(k, train[(train[CV_FOLD] < k) if expanding else (train[CV_FOLD] != k)], train[train[CV_FOLD] == k])
                     for k in labels]
            kind = "cv_fold"
        else:
            pairs = [(None, train, val)]
            kind = "validation"
        splits = []
        for label, fit_rows, test_rows in pairs:
            fit_rows = self._training_rows(fit_rows)
            X_fit, y_fit, w_fit = self._xyw(fit_rows)
            X_eval, y_eval, w_eval = self._xyw(test_rows)
            pre = self.preprocessor()
            Xt = pre.fit_transform(X_fit, y_fit)
            self.dropped_constant.update(pre.named_steps["preprocess"].dropped_constant_)
            splits.append(Split(label, fit_rows.index, test_rows.index, Xt, y_fit, w_fit, pre.transform(X_eval),
                                y_eval, w_eval, pre))
            self.progress("preprocessing fitted", {"split": kind, "fold": label})
        return kind, splits

    # ------------------------------------------------------------ fitting and scoring
    def _fit_predict(self, estimator: Any, split: Split) -> np.ndarray:
        kwargs = {} if split.w_train is None else {"sample_weight": split.w_train}
        estimator.fit(split.X_train, split.y_train, **kwargs)
        return np.asarray(estimator.predict(split.X_test), dtype=float).ravel()

    def _score(self, scores: ModelScores, split: Split, y_pred: np.ndarray, where: str) -> None:
        for metric in self.suite.names:
            result = self.suite.score(metric, split.y_test, y_pred, split.w_test, split.n_features)
            if not result.defined:
                self._undefined(metric, result.reason or "undefined", scores.name, where)
            scores.folds.setdefault(metric, []).append(result.value)

    def _undefined(self, metric: str, reason: str, model: str, where: str) -> None:
        if metric in self.selection_metrics:
            if metric.startswith(CUSTOM_PREFIX):
                raise PipelineError.of("E-PLG-004", f"selection metric {metric} failed for {model} on {where}: {reason}",
                                       metric=metric, model=model, split=where)
            raise PipelineError.of("E-TRN-002", f"selection metric {metric} is undefined for {model} on {where}: "
                                   f"{reason}", metric=metric, model=model, split=where)
        code = "W-PLG-001" if metric.startswith(CUSTOM_PREFIX) else "W-EVL-006"
        if (code, metric) not in self.undefined:
            self.undefined[(code, metric)] = 0
            self.notices.add(code, f"{metric} is NaN for {model} on {where}: {reason}", metric=metric, model=model)
        self.undefined[(code, metric)] += 1

    @staticmethod
    def _where(split: Split) -> str:
        return "the validation set" if split.label is None else f"CV fold {split.label}"

    def naive(self, splits: list[Split]) -> ModelScores:
        strategy = "median" if self.primary in ("mae", "median_ae", "mape") else "mean"
        scores = ModelScores("naive_reference", "naive", {"strategy": strategy})
        for split in splits:
            if strategy == "median":
                constant = float(np.median(split.y_train))
            else:
                constant = float(np.average(split.y_train, weights=split.w_train))
            self._score(scores, split, np.full(len(split.y_test), constant), self._where(split))
        return scores

    def evaluate_model(self, name: str, role: str, splits: list[Split],
                       params: dict[str, Any] | None = None) -> ModelScores:
        """Fit one model on every split; a fit failure or non-finite prediction marks it failed."""
        scores = ModelScores(name, role, self.factory.described_params(name) if params is None else params)
        self.progress("model started", {"model": name, "role": role})
        for split in splits:
            estimator = target_wrapped(self.factory.build(name), self.setup.target_transform)
            try:
                y_pred = self._fit_predict(estimator, split)
            except PipelineError:
                raise
            except Exception as exc:  # noqa: BLE001 - the fitting guard (FR-MOD-03)
                return self._failed(scores, f"failed to fit on {self._where(split)}: {exc.__class__.__name__}: {exc}")
            if not np.all(np.isfinite(y_pred)):
                return self._failed(scores, f"produced a non-finite prediction on {self._where(split)}")
            self._score(scores, split, y_pred, self._where(split))
            self.progress("model scored", {"model": name, "fold": split.label})
        self.progress("model finished", {"model": name, "role": role})
        return scores

    def _failed(self, scores: ModelScores, reason: str) -> ModelScores:
        scores.status, scores.reason, scores.folds = "failed", reason, {}
        if scores.role == "baseline":
            raise PipelineError.of("E-TRN-001", f"baseline {scores.name} {reason}", model=scores.name)
        self.notices.add("W-TRN-001", f"candidate {scores.name} excluded: {reason}", model=scores.name)
        self.progress("model finished", {"model": scores.name, "role": scores.role, "status": "failed"})
        return scores

    # ------------------------------------------------------------ tuning (FR-MOD-04)
    def tune(self, splits: list[Split]) -> list[Study]:
        tuning = self.cfg.get("hyperparameter_tuning") or {}
        if not tuning.get("enabled"):
            return []
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        candidates = self.cfg["modeling"]["candidates"]
        used = {b for c in candidates if c.get("enabled", True) and c["type"] != "single" for b in c["base_estimators"]}
        names = [c["name"] for c in candidates if c["type"] == "single" and c["name"] in tuning.get("search_spaces", {})
                 and (c.get("enabled", True) or c["name"] in used)]
        greater = self.suite.greater_is_better[self.primary]
        studies = []
        for name in names:
            space = tuning["search_spaces"][name]
            seed = self.setup.random_state
            sampler = getattr(optuna.samplers, tuning.get("sampler", "TPESampler"))(seed=seed)
            pruner = {"MedianPruner": optuna.pruners.MedianPruner, "HyperbandPruner": optuna.pruners.HyperbandPruner,
                      "NopPruner": optuna.pruners.NopPruner}[tuning.get("pruner", "MedianPruner")]()
            study = optuna.create_study(direction="maximize" if greater else "minimize", sampler=sampler, pruner=pruner,
                                        study_name=name)
            self.progress("study started", {"model": name})
            study.optimize(self._objective(name, space, splits), n_trials=int(tuning.get("n_trials", 50)),
                           timeout=tuning.get("timeout_seconds"), n_jobs=int(tuning.get("n_jobs", 1)))
            completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            n_trials = int(tuning.get("n_trials", 50))
            stopped = "timeout" if len(study.trials) < n_trials else "n_trials"
            if stopped == "timeout":
                self.notices.add("I-TRN-001", f"study for {name} stopped by timeout_seconds after {len(study.trials)} "
                                 f"of {n_trials} trials; the best trial so far is used", model=name)
            best = study.best_trial if completed else None
            if best is not None:
                self.factory.tuned[name] = dict(best.params)
            studies.append(Study(name, len(study.trials), stopped, dict(best.params) if best else None,
                                 float(best.value) if best is not None and best.value is not None else None, type(sampler).__name__, seed))
            self.progress("study finished", {"model": name, "trials": len(study.trials)})
        return studies

    def _objective(self, name: str, space: dict[str, Any], splits: list[Split]) -> Callable[[Any], float]:
        import optuna

        def objective(trial: Any) -> float:
            params = dict(self.factory.candidates[name].get("params", {}))
            for key, p in space.items():
                if p["type"] == "int":
                    params[key] = trial.suggest_int(key, p["low"], p["high"], step=p.get("step", 1), log=p.get("log", False))
                elif p["type"] == "float":
                    params[key] = trial.suggest_float(key, p["low"], p["high"], step=p.get("step"), log=p.get("log", False))
                else:
                    params[key] = trial.suggest_categorical(key, p["choices"])
            values = []
            for step, split in enumerate(splits):
                estimator = target_wrapped(self.factory.single(name, params), self.setup.target_transform)
                try:
                    y_pred = self._fit_predict(estimator, split)
                except PipelineError:
                    raise
                except Exception:  # noqa: BLE001 - a failing trial is recorded as failed by Optuna
                    return float("nan")
                score = self.suite.score(self.primary, split.y_test, y_pred, split.w_test, split.n_features)
                if not score.defined or not np.all(np.isfinite(y_pred)):
                    return float("nan")
                values.append(score.value)
                trial.report(score.value, step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(values))

        return objective

    # ------------------------------------------------------------ promotion (FR-MOD-05, FR-MOD-07)
    def decide(self, baseline: ModelScores, candidates: list[ModelScores], naive: ModelScores,
               cv: bool) -> tuple[dict[str, Any], list[str]]:
        greater = self.suite.greater_is_better[self.primary]
        tie_greater = self.suite.greater_is_better.get(self.tie_breaker) if self.tie_breaker else None
        order = {c["name"]: i for i, c in enumerate(self.cfg["modeling"]["candidates"])}
        fitted = [Ranked(c.name, c.mean(self.primary), c.mean(self.tie_breaker) if self.tie_breaker else None,
                         order[c.name]) for c in candidates if c.status == "ok"]
        ranking = rank(fitted, greater, tie_greater)
        base_score = baseline.mean(self.primary)
        top = ranking[0] if ranking else None
        top_scores = next((c for c in candidates if top and c.name == top.name), None)
        lift, champion = None, baseline.name
        if top is not None:
            decision = promote(base_score, top.primary, greater, float(self.cfg["modeling"].get("min_baseline_lift_pct", 0.0)))
            lift = decision.lift_pct
            if decision.promoted:
                champion = top.name
                std = top_scores.std(self.primary) if top_scores and cv else None
                if std is not None and abs(top.primary - base_score) < std:
                    self.notices.add("W-TRN-004", f"{top.name} beats {baseline.name} by {abs(top.primary - base_score):.6g}"
                                     f" {self.primary}, less than the std of its fold scores ({std:.6g})", model=top.name)
        champion_score = base_score if champion == baseline.name else top.primary  # type: ignore[union-attr]
        naive_score = naive.mean(self.primary)
        if not beats(champion_score, naive_score, greater):
            self.notices.add("W-TRN-003", f"champion {champion} ({self.primary} {champion_score:.6g}) does not beat the "
                             f"naive reference ({naive_score:.6g}); the features may carry no signal", model=champion)
        promotion = {
            "primary_metric": self.primary, "baseline_score": base_score, "naive_score": naive_score,
            "candidate_score_std": top_scores.std(self.primary) if top_scores and cv else None,
            "top_candidate": top.name if top else None, "candidate_score": top.primary if top else None,
            "lift_pct": lift, "min_baseline_lift_pct": float(self.cfg["modeling"].get("min_baseline_lift_pct", 0.0)),
            "champion": champion,
        }
        return promotion, [r.name for r in ranking]

    # ------------------------------------------------------------ final refit (FR-MOD-06)
    def refit(self, name: str, train_val: pd.DataFrame) -> Pipeline:
        rows = self._training_rows(train_val)
        X, y, w = self._xyw(rows)
        pipeline = self.full_pipeline(name)
        self.progress("refit started", {"model": name, "rows": len(rows)})
        try:
            pipeline.fit(X, y, **({} if w is None else {"model__sample_weight": w}))
        except PipelineError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise PipelineError.of("E-TRN-001", f"{name} failed to refit on all Train+Val rows: "
                                   f"{exc.__class__.__name__}: {exc}", model=name) from None
        self.dropped_constant.update(pipeline.named_steps["preprocess"].dropped_constant_)
        return pipeline

    def check_plugin_roundtrip(self, pipeline: Pipeline, X: pd.DataFrame) -> None:
        """A fitted feature step must survive joblib with identical output (E-FE-003)."""
        derive = pipeline.named_steps["derive"]
        if not any(s["operation"] == "plugin" for s in self.setup.derived_specs):
            return
        buffer = io.BytesIO()
        try:
            joblib.dump(derive, buffer)
            buffer.seek(0)
            reloaded = joblib.load(buffer)
            same = reloaded.compute(X).frame.equals(derive.compute(X).frame)
        except Exception as exc:  # noqa: BLE001
            raise PipelineError.of("E-FE-003", f"the fitted feature plugins cannot be serialized and reloaded: "
                                   f"{exc.__class__.__name__}: {exc}") from None
        if not same:
            raise PipelineError.of("E-FE-003", "the fitted feature plugins give different output after reloading")

    # ------------------------------------------------------------ orchestration
    def run(self, train: pd.DataFrame, val: pd.DataFrame | None) -> TrainingResult:
        started = time.monotonic()
        kind, splits = self.make_splits(train, val)
        cv = kind == "cv_fold"
        naive = self.naive(splits)
        baseline = self.evaluate_model(self.cfg["modeling"]["baseline"]["name"], "baseline", splits)
        studies = self.tune(splits)
        candidates = [self.evaluate_model(c["name"], "candidate", splits)
                      for c in self.cfg["modeling"]["candidates"] if c.get("enabled", True)]
        promotion, ranking = self.decide(baseline, candidates, naive, cv)

        train_val = pd.concat([train.drop(columns=[CV_FOLD], errors="ignore")] + ([val] if val is not None else []))
        champion = promotion["champion"]
        roles = [(baseline.name, "baseline_champion" if champion == baseline.name else "baseline")]
        if champion != baseline.name:
            roles.append((champion, "champion"))
        if self.cfg["modeling"].get("save_all_candidates"):
            roles += [(c.name, "candidate") for c in candidates if c.status == "ok" and c.name != champion]
        by_name = {m.name: m for m in [baseline, *candidates]}
        persisted: list[Persisted] = []
        for name, role in roles:
            pipeline = self.refit(name, train_val)
            if not persisted:
                self.check_plugin_roundtrip(pipeline, self._xyw(train_val)[0])
            persisted.append(Persisted(name, role, pipeline, self.factory.libraries(name), by_name[name]))

        reference = persisted[0].pipeline
        X_all = self._xyw(train_val)[0]
        derived_summary = self._derived_summary(reference, X_all)
        for name in sorted(self.dropped_constant):
            self.notices.add("W-TRN-005", f"{name} has at most one distinct value in the training rows and was dropped",
                             variable=name)
        y_all = train_val[self.setup.target].to_numpy(dtype=float)
        models = [naive, baseline, *candidates]
        self.progress("train finished", {"seconds": round(time.monotonic() - started, 1)})
        return TrainingResult(
            split_kind=kind, splits=splits, models=models, promotion=promotion, ranking=ranking, persisted=persisted,
            studies=studies, tuning_enabled=bool((self.cfg.get("hyperparameter_tuning") or {}).get("enabled")),
            derived_summary=derived_summary,
            feature_summary=[{"name": s.name, "kind": s.kind, "derived": s.derived, "options": s.describe()}
                             for s in self.setup.feature_specs],
            feature_names=list(reference.named_steps["preprocess"].feature_names_out_),
            dropped_constant=sorted(self.dropped_constant), rows_used=len(train_val),
            partition_rows={"train": len(train), **({"val": len(val)} if val is not None else {})},
            target_range={"min": float(np.min(y_all)), "max": float(np.max(y_all))},
            cv_metrics=self._cv_metrics(models, splits, kind))

    def _derived_summary(self, pipeline: Pipeline, X: pd.DataFrame) -> list[dict[str, Any]]:
        computed = pipeline.named_steps["derive"].compute(X)
        acquisition = inherited_acquisition(self.cfg)
        summary = []
        for spec in self.setup.derived_specs:
            invalid = computed.invalid.get(spec["name"], 0)
            if invalid:
                self.notices.add("W-FE-001", f"{invalid} values of derived feature {spec['name']} are invalid "
                                 f"({spec['operation']}) and were set to missing", variable=spec["name"], count=invalid)
            summary.append({"name": spec["name"], "operation": spec["operation"], "inputs": list(spec["inputs"]),
                            "acquisition_time": acquisition[spec["name"]], "invalid": invalid})
        return summary

    def _cv_metrics(self, models: list[ModelScores], splits: list[Split], kind: str) -> pd.DataFrame:
        rows = []
        for model in models:
            for metric in self.suite.names:
                for i, split in enumerate(splits):
                    value = model.folds[metric][i] if model.status == "ok" else None
                    rows.append({"model_name": model.name, "model_role": model.role, "split": kind,
                                 "fold": split.label, "metric": metric, "value": value,
                                 "greater_is_better": self.suite.greater_is_better[metric],
                                 "fit_status": model.status, "params_json": json.dumps(model.params, sort_keys=True,
                                                                                       default=str)})
        frame = pd.DataFrame(rows)
        frame["fold"] = frame["fold"].astype("Int32")
        frame["value"] = frame["value"].astype("float64")
        return frame
