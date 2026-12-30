"""What depends on the kind of prediction (ADR-010 §2): one ``Task`` per task type.

Stages ask ``task_for(cfg)`` and call the interface; they never test the task type themselves. A task holds
what the configuration declares about the target and nothing learned from data. Metrics are not part of it,
because a metric name already identifies its formula (``metrics.py``).
"""

from __future__ import annotations

import csv
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import FunctionTransformer, PowerTransformer

from ml_cycle.shared.errors import Notices, PipelineError

TASK_TABLE = "specs/behavior/matrices/task-compatibility.csv"
INNER_CV_SPLITS = 5
LABEL_THRESHOLD = 0.5  # probability from which a row counts as positive (FR-TSK-04)
MIN_DISTINCT_TARGET_VALUES = 10  # fewer suggest a class label rather than a quantity (W-ING-007)
MEDIAN_OPTIMAL_METRICS = ("mae", "median_ae", "mape")  # the median is the best constant for these (FR-MOD-07)


class Task(Protocol):
    """Everything the stages need to know about one kind of prediction."""

    name: str
    stratified_split: str  # the split strategy that stratifies on this kind of target
    stratified_cv: str  # the CV method that does
    target_encoding: str  # ``target_type`` of scikit-learn's TargetEncoder

    def declaration_problems(self, variable: dict[str, Any]) -> list[str]:
        """What is wrong with the target's class declaration (E-CFG-021), decided without data."""

    def check_target(self, y: pd.Series, variable: dict[str, Any], notices: Notices) -> None:
        """Check the non-missing target values against the variable's declaration (validate)."""

    def target_values(self, target: pd.Series) -> np.ndarray:
        """The target column as the array models are fitted on and scored against."""

    def strata(self, target: pd.Series, partitioning: dict[str, Any], min_count: int) -> pd.Series | None:
        """Stratum per row with at least ``min_count`` rows each; None when stratifying is impossible."""

    def check_presence(self, target: pd.Series, where: str) -> None:
        """Refuse rows that cannot train or score a model because a class is absent (E-PRT-002)."""

    def training_weights(self, y: np.ndarray, weights: np.ndarray | None, class_weight: str) -> np.ndarray | None:
        """Weights for fitting: the declared sample weights times any class weights learned from ``y``."""

    def wrap(self, estimator: Any, target_transform: str) -> Any:
        """The estimator with the target transform applied around it (FR-MOD-02)."""

    def voting(self, bases: list[tuple[str, Any]], weights: list[float] | None) -> Any:
        """A voting ensemble of the base estimators."""

    def stacking(self, bases: list[tuple[str, Any]], final: Any, passthrough: bool, random_state: int) -> Any:
        """A stacking ensemble whose base predictions come from inner folds of the training rows."""

    def predict(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        """Predictions in the form the metrics take."""

    def plugin_values(self, y_pred: np.ndarray) -> np.ndarray:
        """Predictions in the form custom metric plugins take."""

    def naive_strategy(self, primary_metric: str) -> str:
        """Name of the constant prediction used as naive reference (FR-MOD-07)."""

    def naive_prediction(self, strategy: str, y: np.ndarray, weights: np.ndarray | None, n_rows: int) -> np.ndarray:
        """The naive reference for ``n_rows`` rows, learned from training rows only."""

    def target_metadata(self, target: Any) -> dict[str, Any]:
        """What the bundle metadata records about the Train+Val target column."""

    def report_rows(self, metadata: dict[str, Any], class_weight: str) -> tuple[list[tuple[str, str]], str | None]:
        """Rows for the partitioning table of the training report, and a sentence to put under it."""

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

    def declaration_problems(self, variable: dict[str, Any]) -> list[str]:
        return ["positive_class applies to a classification target"] if "positive_class" in variable else []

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

    def check_presence(self, target: pd.Series, where: str) -> None:
        return None

    def training_weights(self, y: np.ndarray, weights: np.ndarray | None, class_weight: str) -> np.ndarray | None:
        return weights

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

    def plugin_values(self, y_pred: np.ndarray) -> np.ndarray:
        return y_pred

    def naive_strategy(self, primary_metric: str) -> str:
        return "median" if primary_metric in MEDIAN_OPTIMAL_METRICS else "mean"

    def naive_prediction(self, strategy: str, y: np.ndarray, weights: np.ndarray | None, n_rows: int) -> np.ndarray:
        constant = float(np.median(y)) if strategy == "median" else float(np.average(y, weights=weights))
        return np.full(n_rows, constant)

    def target_metadata(self, target: Any) -> dict[str, Any]:
        y = np.asarray(target, dtype=float)
        return {"target_range": {"min": float(np.min(y)), "max": float(np.max(y))}}

    def report_rows(self, metadata: dict[str, Any], class_weight: str) -> tuple[list[tuple[str, str]], str | None]:
        return [], None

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


def _labels(target: pd.Series) -> pd.Series:
    """Class labels as text; booleans become ``true`` and ``false``, as YAML writes them."""
    if pd.api.types.is_bool_dtype(target.dtype):
        return target.map(lambda value: "true" if value else "false").astype(object)
    return target.astype(str).astype(object)


@dataclass(frozen=True)
class BinaryTask:
    """Two classes, predicted as the probability of the positive one (spec §3.1). The positive class is 1."""

    positive: str
    categories: tuple[str, ...]  # declared class order; empty when only the data tells the labels

    name = "binary"
    stratified_split = "stratified"
    stratified_cv = "stratified_kfold"
    target_encoding = "binary"

    @classmethod
    def of(cls, variable: dict[str, Any]) -> BinaryTask:
        if variable.get("type") == "boolean":
            return cls("true", ("false", "true"))
        return cls(str(variable.get("positive_class")), tuple(str(c) for c in variable.get("categories") or ()))

    def classes(self, target: pd.Series) -> list[str]:
        """The class order: declared categories, otherwise the observed labels sorted as text."""
        return list(self.categories) or sorted(_labels(target).unique())

    def declaration_problems(self, variable: dict[str, Any]) -> list[str]:
        if variable.get("type") == "boolean":
            return ["the positive_class of a boolean target is always true and cannot be set"] if "positive_class" in variable else []
        problems = [] if "positive_class" in variable else ["a categorical target needs its positive_class"]
        if self.categories and len(set(self.categories)) != 2:
            problems.append(f"a binary target has exactly two categories, not {len(set(self.categories))}")
        if "positive_class" in variable and self.categories and self.positive not in self.categories:
            problems.append(f"positive_class {self.positive} is not one of the categories {list(self.categories)}")
        return problems

    def check_target(self, y: pd.Series, variable: dict[str, Any], notices: Notices) -> None:
        found = sorted(_labels(y).unique())
        if len(found) != 2:
            shown = ", ".join(found[:10]) + (", ..." if len(found) > 10 else "")
            raise PipelineError.of("E-ING-015", f"binary target {variable['name']} has {len(found)} classes: {shown}",
                                   variable=variable["name"], count=len(found))
        if self.positive not in found:
            raise PipelineError.of("E-ING-015", f"positive_class {self.positive} of target {variable['name']} is not among "
                                   f"the classes found: {', '.join(found)}", variable=variable["name"], count=len(found))

    def target_values(self, target: pd.Series) -> np.ndarray:
        return np.asarray(_labels(target) == self.positive, dtype=np.int64)

    def strata(self, target: pd.Series, partitioning: dict[str, Any], min_count: int) -> pd.Series | None:
        """The labels themselves: classes are never merged, so ``min_count`` does not apply."""
        labels = _labels(target)
        self.check_presence(target, "the rows to split")
        smallest = labels.value_counts().sort_values(kind="stable")
        if smallest.iloc[0] < 2:
            raise PipelineError.of("E-PRT-002", f"class {smallest.index[0]} has {int(smallest.iloc[0])} row in the rows to "
                                   "split; stratifying needs at least 2", label=str(smallest.index[0]), count=int(smallest.iloc[0]))
        return labels

    def check_presence(self, target: pd.Series, where: str) -> None:
        y = self.target_values(target)
        if 0 < y.sum() < len(y):
            return
        others = [c for c in self.categories if c != self.positive]
        absent = self.positive if y.sum() == 0 else others[0] if others else f"other than {self.positive}"
        raise PipelineError.of("E-PRT-002", f"class {absent} has 0 of {len(y)} rows in {where}; use a stratified split, fewer "
                               "folds or more data of this class", label=absent, count=0, where=where)

    def training_weights(self, y: np.ndarray, weights: np.ndarray | None, class_weight: str) -> np.ndarray | None:
        if class_weight != "balanced":
            return weights
        positives = int(y.sum())
        per_row = np.where(y == 1, len(y) / (2 * max(positives, 1)), len(y) / (2 * max(len(y) - positives, 1)))
        return per_row if weights is None else per_row * weights

    def wrap(self, estimator: Any, target_transform: str) -> Any:
        return estimator  # a class has no target transform (E-CFG-012)

    def voting(self, bases: list[tuple[str, Any]], weights: list[float] | None) -> Any:
        return VotingClassifier(bases, voting="soft", weights=weights)

    def stacking(self, bases: list[tuple[str, Any]], final: Any, passthrough: bool, random_state: int) -> Any:
        return StackingClassifier(bases, final_estimator=final, passthrough=passthrough, stack_method="predict_proba",
                                  cv=StratifiedKFold(INNER_CV_SPLITS, shuffle=True, random_state=random_state))

    def predict(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(model.predict_proba(X), dtype=float)[:, 1]

    def plugin_values(self, y_pred: np.ndarray) -> np.ndarray:
        return (np.asarray(y_pred, dtype=float) >= LABEL_THRESHOLD).astype(float)

    def naive_strategy(self, primary_metric: str) -> str:
        return "class_shares"

    def naive_prediction(self, strategy: str, y: np.ndarray, weights: np.ndarray | None, n_rows: int) -> np.ndarray:
        return np.full(n_rows, float(np.average(y, weights=weights)))

    def target_metadata(self, target: Any) -> dict[str, Any]:
        counts, classes = _labels(target).value_counts(), self.classes(target)
        return {"task_type": self.name, "classes": classes, "positive_class": self.positive,
                "class_counts": {c: int(counts.get(c, 0)) for c in classes}}

    def report_rows(self, metadata: dict[str, Any], class_weight: str) -> tuple[list[tuple[str, str]], str | None]:
        counts = metadata["class_counts"]
        total = sum(counts.values())
        rows = [(f"Train+Val rows of class {c}", f"{n:,} ({n / total:.1%})") for c, n in counts.items()]
        rows += [("Positive class", metadata["positive_class"]), ("Class weighting", class_weight)]
        return rows, ("Class weights shift the probabilities: the models were trained as if both classes were equally "
                      "frequent, so a predicted probability overstates how often the rarer class occurs."
                      if class_weight == "balanced" else None)

    def audit_predictions(self, y_pred: np.ndarray, metadata: dict[str, Any], notices: Notices) -> dict[str, Any]:
        raise NotImplementedError("predict does not support binary tasks yet (contract 2.7 in development)")

    def prediction_columns(self, y_pred: np.ndarray) -> dict[str, np.ndarray]:
        raise NotImplementedError("predict does not support binary tasks yet (contract 2.7 in development)")


REGRESSION: Task = RegressionTask()
TASKS: dict[str, Callable[[dict[str, Any]], Task]] = {"regression": lambda variable: REGRESSION, "binary": BinaryTask.of}


def task_for(cfg: dict[str, Any]) -> Task:
    """The task of a configuration, built from its target variable; without ``project.task_type`` it is regression."""
    target: dict[str, Any] = next((v for v in cfg.get("variables", []) if v.get("dependency") == "dependent"), {})
    return TASKS[cfg.get("project", {}).get("task_type", "regression")](target)


def task_rules(root: Path, task: Task) -> dict[str, str]:
    """The task's row of task-compatibility.csv."""
    rows = csv.DictReader(io.StringIO((root / TASK_TABLE).read_text(encoding="utf-8")))
    return next(r for r in rows if r["task_type"] == task.name)
