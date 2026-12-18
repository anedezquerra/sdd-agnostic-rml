"""What depends on the kind of prediction (ADR-010 §2): one ``Task`` per task type, regression today.

Stages ask ``task_for(cfg)`` and call the interface; they never test the task type themselves. A task holds
no state: everything it needs is passed in. Metrics are not part of it, because a metric name already
identifies its formula (``metrics.py``).
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import FunctionTransformer, PowerTransformer

from ml_cycle.shared.errors import Notices, PipelineError

INNER_CV_SPLITS = 5
MIN_DISTINCT_TARGET_VALUES = 10  # fewer suggest a class label rather than a quantity (W-ING-007)
MEDIAN_OPTIMAL_METRICS = ("mae", "median_ae", "mape")  # the median is the best constant for these (FR-MOD-07)


class Task(Protocol):
    """Everything the stages need to know about one kind of prediction."""

    name: str
    stratified_split: str  # the split strategy that stratifies on this kind of target
    stratified_cv: str  # the CV method that does
    target_encoding: str  # ``target_type`` of scikit-learn's TargetEncoder

    def check_target(self, y: pd.Series, variable: dict[str, Any], notices: Notices) -> None:
        """Check the non-missing target values against the variable's declaration (validate)."""

    def target_values(self, target: pd.Series) -> np.ndarray:
        """The target column as the array models are fitted on and scored against."""

    def strata(self, target: pd.Series, partitioning: dict[str, Any], min_count: int) -> pd.Series | None:
        """Stratum per row with at least ``min_count`` rows each; None when stratifying is impossible."""

    def wrap(self, estimator: Any, target_transform: str) -> Any:
        """The estimator with the target transform applied around it (FR-MOD-02)."""

    def voting(self, bases: list[tuple[str, Any]], weights: list[float] | None) -> Any:
        """A voting ensemble of the base estimators."""

    def stacking(self, bases: list[tuple[str, Any]], final: Any, passthrough: bool, random_state: int) -> Any:
        """A stacking ensemble whose base predictions come from inner folds of the training rows."""

    def predict(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        """Predictions in the form the metrics take."""

    def naive_strategy(self, primary_metric: str) -> str:
        """Name of the constant prediction used as naive reference (FR-MOD-07)."""

    def naive_prediction(self, strategy: str, y: np.ndarray, weights: np.ndarray | None, n_rows: int) -> np.ndarray:
        """The naive reference for ``n_rows`` rows, learned from training rows only."""

    def target_metadata(self, y: np.ndarray) -> dict[str, Any]:
        """What the bundle metadata records about the Train+Val target."""

    def audit_predictions(self, y_pred: np.ndarray, metadata: dict[str, Any], notices: Notices) -> dict[str, Any]:
        """Entries of the inference audit that compare predictions with the training target (FR-PRD-04)."""

    def prediction_columns(self, y_pred: np.ndarray) -> dict[str, np.ndarray]:
        """Columns of the predictions file that hold the prediction (FR-PRD-05)."""


def target_bins(y: pd.Series, n_bins: int, min_count: int) -> pd.Series | None:
    """Quantile bins of the target, merged upwards until each holds ``min_count`` rows (FR-MOD-01).

    Closing a bin as soon as it is full gives as many full bins as the quantiles allow, so None (fewer than
    2 bins) means that no two full bins exist.
    """
    if y.nunique() < 2:
        return None
    edges = np.unique(np.quantile(y.to_numpy(dtype=float), np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return None
    codes = pd.Series(np.searchsorted(edges[1:-1], y.to_numpy(), side="right"), index=y.index)
    merged: dict[int, int] = {}
    current, rows = 0, 0
    for code, count in codes.value_counts().sort_index().items():
        if rows >= min_count:
            current, rows = current + 1, 0
        merged[code] = current
        rows += count
    if rows < min_count:  # the remainder joins the last full bin
        merged = {code: min(group, max(current - 1, 0)) for code, group in merged.items()}
    return codes.map(merged) if len(set(merged.values())) >= 2 else None


class RegressionTask:
    """A numerical target, predicted on its original scale."""

    name = "regression"
    stratified_split = "stratified_binned"
    stratified_cv = "stratified_binned_kfold"
    target_encoding = "continuous"

    def check_target(self, y: pd.Series, variable: dict[str, Any], notices: Notices) -> None:
        name, transform = variable["name"], variable.get("target_transform", "none")
        if transform == "box-cox" and (y <= 0).any():
            raise PipelineError.of("E-ING-011", f"box-cox needs a strictly positive target; {name} has "
                                   f"{int((y <= 0).sum())} values <= 0; consider yeo-johnson")
        if transform == "log1p" and (y <= -1).any():
            raise PipelineError.of("E-ING-011", "log1p needs target values > -1; consider yeo-johnson")
        if y.nunique() < MIN_DISTINCT_TARGET_VALUES:
            notices.add("W-ING-007", f"target {name} has only {y.nunique()} distinct values; regression may be "
                        "inappropriate", variable=name, count=int(y.nunique()))

    def target_values(self, target: pd.Series) -> np.ndarray:
        return np.asarray(target.to_numpy(dtype=float), dtype=float)

    def strata(self, target: pd.Series, partitioning: dict[str, Any], min_count: int) -> pd.Series | None:
        return target_bins(target, partitioning.get("stratify_bins", 10), min_count)

    def wrap(self, estimator: Any, target_transform: str) -> Any:
        if target_transform in (None, "none"):
            return estimator
        if target_transform == "log1p":
            transformer = FunctionTransformer(np.log1p, np.expm1, check_inverse=False)
        else:
            transformer = PowerTransformer(method=target_transform)
        return TransformedTargetRegressor(regressor=estimator, transformer=transformer, check_inverse=False)

    def voting(self, bases: list[tuple[str, Any]], weights: list[float] | None) -> Any:
        return VotingRegressor(bases, weights=weights)

    def stacking(self, bases: list[tuple[str, Any]], final: Any, passthrough: bool, random_state: int) -> Any:
        return StackingRegressor(bases, final_estimator=final, passthrough=passthrough,
                                 cv=KFold(INNER_CV_SPLITS, shuffle=True, random_state=random_state))

    def predict(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(model.predict(X), dtype=float).ravel()

    def naive_strategy(self, primary_metric: str) -> str:
        return "median" if primary_metric in MEDIAN_OPTIMAL_METRICS else "mean"

    def naive_prediction(self, strategy: str, y: np.ndarray, weights: np.ndarray | None, n_rows: int) -> np.ndarray:
        constant = float(np.median(y)) if strategy == "median" else float(np.average(y, weights=weights))
        return np.full(n_rows, constant)

    def target_metadata(self, y: np.ndarray) -> dict[str, Any]:
        return {"target_range": {"min": float(np.min(y)), "max": float(np.max(y))}}

    def audit_predictions(self, y_pred: np.ndarray, metadata: dict[str, Any], notices: Notices) -> dict[str, Any]:
        low, high = metadata["target_range"]["min"], metadata["target_range"]["max"]
        outside = (y_pred < float(low)) | (y_pred > float(high))
        share = float(outside.mean())
        if outside.any():
            notices.add("I-PRD-001", f"{share:.1%} of the predictions ({int(outside.sum())} of {len(y_pred)}) "
                                     f"fall outside the training target range [{low}, {high}]",
                        share=share, count=int(outside.sum()))
        return {"extrapolation_share": share}

    def prediction_columns(self, y_pred: np.ndarray) -> dict[str, np.ndarray]:
        return {"prediction": y_pred}


REGRESSION: Task = RegressionTask()
TASKS: dict[str, Task] = {REGRESSION.name: REGRESSION}


def task_for(cfg: dict[str, Any]) -> Task:
    """The task of a configuration. Contract 2.6 has no ``project.task_type``, so it is always regression."""
    return TASKS[cfg.get("project", {}).get("task_type", REGRESSION.name)]
