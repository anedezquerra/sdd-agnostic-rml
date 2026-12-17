"""The evaluate stage: baseline and champion on the isolated Test partition (spec §7, FR-EVL-01…04).

Works on loaded bundles (``pipeline`` + ``metadata``) and the partitions; knows nothing about files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ml_cycle.core.domain import evaluation as ev
from ml_cycle.core.domain.metrics import CUSTOM_PREFIX, MetricSuite, Score
from ml_cycle.core.use_cases.regression_diagnostics import (
    RegressionDiagnostics,
    regression_diagnostics,
)
from ml_cycle.core.use_cases.train import training_setup
from ml_cycle.shared.errors import Notices

TOP_FEATURES = 5
DIAGNOSTICS = {"regression": regression_diagnostics}  # per task (ADR-010)


@dataclass
class EvaluatedModel:
    """One evaluated bundle: its scores on Train+Val (in-sample), CV/validation and Test."""

    name: str
    role: str
    pipeline: Any
    metadata: dict[str, Any]
    test: dict[str, Score] = field(default_factory=dict)
    train_val: dict[str, Score] = field(default_factory=dict)
    selection: dict[str, float] = field(default_factory=dict)
    y_pred: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def n_features(self) -> int:
        return len(self.metadata.get("feature_names") or [])

    @property
    def inputs(self) -> list[str]:
        return list(self.metadata["input_names"])


@dataclass
class EvaluationResult:
    task: str
    models: list[EvaluatedModel]
    champion: EvaluatedModel
    metrics: list[str]
    greater_is_better: dict[str, bool]
    intervals: dict[str, ev.Interval | None] | None
    interval_note: str | None
    n_resamples: int
    confidence_level: float
    diagnostics: RegressionDiagnostics
    importances: list[ev.Importance] | None
    shap: list[tuple[str, float]] | None
    shap_note: str | None
    top_features: list[str]
    degradation: float | None
    selection_score: float
    selection_kind: str
    n_test: int
    id_columns: list[str]


def _unwrap(model: Any) -> Any:
    return getattr(model, "regressor_", model)


class Evaluator:
    """Scores bundles on the Test partition and builds the residual diagnostics."""

    def __init__(self, cfg: dict[str, Any], suite: MetricSuite, notices: Notices,
                 sklearn_trees: frozenset[str] = frozenset()) -> None:
        self.cfg = cfg
        self.sklearn_trees = sklearn_trees  # scikit-learn tree estimators SHAP's TreeExplainer handles
        self.suite = suite
        self.notices = notices
        self.setup = training_setup(cfg)
        self.task = self.setup.task
        self.random_state = int(cfg["project"]["random_state"])
        self.evaluation = cfg["evaluation"]
        self.primary = cfg["modeling"]["primary_metric"]
        self.id_columns = [v["name"] for v in cfg["variables"] if v["type"] == "id"]
        self.reported: set[tuple[str, str]] = set()

    # ------------------------------------------------------------ scoring
    def _weights(self, frame: pd.DataFrame) -> np.ndarray | None:
        return None if self.setup.weight is None else frame[self.setup.weight].to_numpy(dtype=float)

    def _scores(self, model: EvaluatedModel, y: np.ndarray, y_pred: np.ndarray, w: np.ndarray | None,
                where: str) -> dict[str, Score]:
        scores = {}
        for metric in self.suite.names:
            result = self.suite.score(metric, y, y_pred, w, model.n_features)
            if not result.defined:
                self._undefined(metric, result.reason or "undefined", model, where, len(y))
            scores[metric] = result
        return scores

    def _undefined(self, metric: str, reason: str, model: EvaluatedModel, where: str, n_rows: int) -> None:
        if metric.startswith(CUSTOM_PREFIX):
            code = "W-PLG-001"
        elif metric == "adjusted_r2" and n_rows <= model.n_features + 1:
            code = "W-EVL-005"
        else:
            code = "W-EVL-006"
        if (code, metric) in self.reported:
            return
        self.reported.add((code, metric))
        self.notices.add(code, f"{metric} is NaN for {model.name} on {where}: {reason}", metric=metric,
                         model=model.name, partition=where)

    def _selection(self, model: EvaluatedModel, cv_metrics: pd.DataFrame) -> dict[str, float]:
        rows = cv_metrics[cv_metrics["model_name"] == model.name]
        out = {}
        for metric in self.suite.names:
            values = rows.loc[rows["metric"] == metric, "value"].astype(float)
            out[metric] = float(values.mean()) if len(values) and not values.isna().any() else float("nan")
        return out

    # ------------------------------------------------------------ the stage
    def run(self, bundles: list[tuple[str, str, Any, dict[str, Any]]], test: pd.DataFrame,
            train_val: pd.DataFrame, cv_metrics: pd.DataFrame) -> EvaluationResult:
        target = self.setup.target
        y_test, w_test = self.task.target_values(test[target]), self._weights(test)
        y_tv, w_tv = self.task.target_values(train_val[target]), self._weights(train_val)
        models = []
        for name, role, pipeline, metadata in bundles:
            model = EvaluatedModel(name, role, pipeline, metadata)
            model.y_pred = self.task.predict(pipeline, test[model.inputs])
            model.test = self._scores(model, y_test, model.y_pred, w_test, "Test")
            tv_pred = self.task.predict(pipeline, train_val[model.inputs])
            model.train_val = self._scores(model, y_tv, tv_pred, w_tv, "Train+Val")
            model.selection = self._selection(model, cv_metrics)
            models.append(model)
        champion = next(m for m in models if m.role in ("champion", "baseline_champion"))

        excluded = champion.test.get("mape", Score(0.0)).excluded_rows if "mape" in self.suite.names else 0
        if excluded:
            self.notices.add("W-EVL-001", f"mape excludes {excluded} Test rows whose target is 0", metric="mape",
                             count=excluded)

        intervals, note = self._intervals(champion, y_test, w_test)
        selection_kind = "CV mean" if (champion.metadata.get("metrics") or {}).get("cv") else "validation"
        selection = champion.selection.get(self.primary, float("nan"))
        degradation = ev.degradation_pct(champion.test[self.primary].value, selection,
                                         self.suite.greater_is_better[self.primary])
        threshold = float(self.evaluation.get("degradation_warning_pct", 20.0))
        if degradation is not None and degradation > threshold:
            self.notices.add("W-EVL-003", f"champion {champion.name}: Test {self.primary} is {degradation:.1f}% worse "
                             f"than its selection score (threshold {threshold:.1f}%); possible overfitting or "
                             "distribution shift", model=champion.name, metric=self.primary,
                             degradation_pct=round(degradation, 4))

        wanted = self.evaluation.get("residual_diagnostics", {})
        importances = None
        if wanted.get("compute_permutation_importance"):
            importances = self._permutation(champion, test, y_test, w_test)
        shap, shap_note = (self._shap(champion, test) if wanted.get("compute_shap") else (None, None))
        top = self._top_features(champion, importances)
        diagnostics = DIAGNOSTICS[self.task.name](self.cfg, self.setup, models, champion, test, train_val,
                                                  self.id_columns, top)
        bootstrap = self.evaluation.get("bootstrap", {})
        return EvaluationResult(
            task=self.task.name, models=models, champion=champion, metrics=list(self.suite.names),
            greater_is_better=dict(self.suite.greater_is_better), intervals=intervals, interval_note=note,
            n_resamples=int(bootstrap.get("n_resamples", 1000)),
            confidence_level=float(bootstrap.get("confidence_level", 0.95)), diagnostics=diagnostics,
            importances=importances, shap=shap, shap_note=shap_note, top_features=top,
            degradation=degradation, selection_score=selection, selection_kind=selection_kind, n_test=len(test),
            id_columns=self.id_columns)

    def _intervals(self, champion: EvaluatedModel, y: np.ndarray,
                   w: np.ndarray | None) -> tuple[dict[str, ev.Interval | None] | None, str | None]:
        bootstrap = self.evaluation.get("bootstrap", {})
        if not bootstrap.get("enabled", True):
            return None, "Bootstrap confidence intervals are disabled (evaluation.bootstrap.enabled is false)."
        if len(y) < ev.MIN_BOOTSTRAP_ROWS:
            self.notices.add("W-EVL-004", f"the Test partition has {len(y)} rows, fewer than {ev.MIN_BOOTSTRAP_ROWS}; "
                             "bootstrap confidence intervals are omitted", rows=len(y))
            return None, (f"Confidence intervals are omitted: the Test partition has {len(y)} rows, fewer than "
                          f"{ev.MIN_BOOTSTRAP_ROWS} (W-EVL-004).")
        n_features = champion.n_features

        def score(metric: str, yt: np.ndarray, yp: np.ndarray, wt: np.ndarray | None) -> Score:
            return self.suite.score(metric, yt, yp, wt, n_features)

        return ev.bootstrap_intervals(self.suite.names, y, champion.y_pred, w, score,
                                      int(bootstrap.get("n_resamples", 1000)),
                                      float(bootstrap.get("confidence_level", 0.95)), self.random_state), None

    def _permutation(self, champion: EvaluatedModel, test: pd.DataFrame, y: np.ndarray,
                     w: np.ndarray | None) -> list[ev.Importance]:
        n_features = champion.n_features

        def predict(X: pd.DataFrame) -> np.ndarray:
            return self.task.predict(champion.pipeline, X)

        def score(yt: np.ndarray, yp: np.ndarray, wt: np.ndarray | None) -> Score:
            return self.suite.score(self.primary, yt, yp, wt, n_features)

        return ev.permutation_importance(predict, test[champion.inputs].reset_index(drop=True), y, w, score,
                                         self.suite.greater_is_better[self.primary], self.random_state)

    def _shap(self, champion: EvaluatedModel, test: pd.DataFrame) -> tuple[list[tuple[str, float]] | None, str | None]:
        """Mean |SHAP| per transformed feature for tree-based champions; W-EVL-002 otherwise."""
        estimator = _unwrap(champion.pipeline.steps[-1][1])
        kind = type(estimator).__name__
        Xt = champion.pipeline[:-1].transform(test[champion.inputs])
        contributions: Any = None
        reason = None
        if kind == "LGBMRegressor":
            contributions = estimator.predict(Xt, pred_contrib=True)
        elif kind == "XGBRegressor":
            import xgboost

            contributions = estimator.get_booster().predict(xgboost.DMatrix(Xt), pred_contribs=True)
        elif kind == "CatBoostRegressor":
            from catboost import Pool

            contributions = estimator.get_feature_importance(Pool(Xt), type="ShapValues")
        elif kind == "NGBRegressor":
            reason = (f"the champion {champion.name} ({kind}) has no SHAP explainer for its point predictions "
                      "(its trees model the distribution parameters)")
        elif kind in self.sklearn_trees:
            try:
                import shap  # type: ignore[import-not-found, unused-ignore]  # shap is optional
            except ImportError:
                reason = f"the champion {champion.name} ({kind}) needs the optional shap package, which is not installed"
            else:
                contributions = shap.TreeExplainer(estimator).shap_values(Xt)
        else:
            reason = f"the champion {champion.name} ({kind}) is not tree-based"
        if contributions is None:
            self.notices.add("W-EVL-002", f"compute_shap is true but {reason}; SHAP skipped", model=champion.name,
                             estimator=kind)
            return None, f"SHAP values were skipped: {reason} (W-EVL-002)."
        values = np.abs(np.asarray(contributions, dtype=float))[:, : champion.n_features].mean(axis=0)
        names = champion.metadata.get("feature_names") or [f"f{i}" for i in range(len(values))]
        ranked = sorted(zip(names, values.tolist(), strict=False), key=lambda kv: -kv[1])
        return ranked, None

    def _top_features(self, champion: EvaluatedModel, importances: list[ev.Importance] | None) -> list[str]:
        if importances:
            return [i.column for i in importances][:TOP_FEATURES]
        return champion.inputs[:TOP_FEATURES]
