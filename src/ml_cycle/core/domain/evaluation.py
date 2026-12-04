"""Evaluation arithmetic on the isolated Test partition (FR-EVL-01, FR-EVL-03, metric-definitions.md).

Pure functions: no I/O and no knowledge of bundles; callers pass predictions and a scoring function.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml_cycle.core.domain.metrics import Score

MIN_BOOTSTRAP_ROWS = 30  # below this, intervals are omitted (W-EVL-004)
PERMUTATION_REPEATS = 5

ScoreFn = Callable[[str, np.ndarray, np.ndarray, np.ndarray | None], Score]


@dataclass(frozen=True)
class Interval:
    """A percentile bootstrap interval and how many resamples it rests on."""

    lower: float
    upper: float
    resamples: int  # resamples on which the metric was defined
    skipped: int  # resamples on which it was undefined


def bootstrap_indices(n_rows: int, n_resamples: int, random_state: int) -> np.ndarray:
    """Row indices of every resample (with replacement), seeded: identical across reruns."""
    rng = np.random.default_rng(random_state)
    return rng.integers(0, n_rows, size=(n_resamples, n_rows))


def bootstrap_intervals(metrics: list[str], y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray | None,
                        score: ScoreFn, n_resamples: int, confidence_level: float,
                        random_state: int) -> dict[str, Interval | None]:
    """Percentile bootstrap intervals per metric; each resample keeps the rows' weights.

    Resamples on which a metric is undefined are skipped and counted; a metric undefined on every
    resample has no interval (None).
    """
    indices = bootstrap_indices(len(y_true), n_resamples, random_state)
    alpha = (1.0 - confidence_level) / 2.0
    out: dict[str, Interval | None] = {}
    for metric in metrics:
        values = []
        for rows in indices:
            result = score(metric, y_true[rows], y_pred[rows], None if weights is None else weights[rows])
            if result.defined:
                values.append(result.value)
        if not values:
            out[metric] = None
            continue
        lower, upper = np.quantile(np.asarray(values), [alpha, 1.0 - alpha])
        out[metric] = Interval(float(lower), float(upper), len(values), n_resamples - len(values))
    return out


def degradation_pct(test: float, selection: float, greater_is_better: bool) -> float | None:
    """How much worse the Test score is than the selection score, in percent of |selection| (W-EVL-003).

    Positive means worse. None when either score is undefined or the selection score is 0.
    """
    if math.isnan(test) or math.isnan(selection) or selection == 0:
        return None
    worse_by = (selection - test) if greater_is_better else (test - selection)
    return 100.0 * worse_by / abs(selection)


def target_bin_edges(y_train_val: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile edges of the Train+Val target (the same edges the EDA target diagnostics use)."""
    return np.asarray(np.quantile(np.asarray(y_train_val, dtype=float), np.linspace(0, 1, n_bins + 1)), dtype=float)


def assign_bins(y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin number 1…n per value; values outside the Train+Val range go to the first or last bin."""
    return (np.searchsorted(edges[1:-1], np.asarray(y, dtype=float), side="right") + 1).astype(np.int16)


def residual_columns(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, np.ndarray]:
    """residual, abs_error and pct_error (NaN where y_true == 0) per test-residuals-schema.md."""
    residual = y_true - y_pred
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = np.where(y_true != 0, 100.0 * residual / np.where(y_true != 0, y_true, 1.0), np.nan)
    return {"residual": residual, "abs_error": np.abs(residual), "pct_error": pct}


def outside_range(y_pred: np.ndarray, target_range: dict[str, float]) -> np.ndarray:
    return (y_pred < float(target_range["min"])) | (y_pred > float(target_range["max"]))


@dataclass(frozen=True)
class Importance:
    column: str
    mean: float
    std: float


def permutation_importance(predict: Callable[[pd.DataFrame], np.ndarray], X: pd.DataFrame, y: np.ndarray,
                           weights: np.ndarray | None, score: Callable[[np.ndarray, np.ndarray, np.ndarray | None], Score],
                           greater_is_better: bool, random_state: int,
                           repeats: int = PERMUTATION_REPEATS) -> list[Importance]:
    """Permutation importance of each raw input column through the full pipeline (FR-EVL-03).

    The importance is the loss of the score when one column's values are shuffled across rows, so a
    positive value means the model relies on the column. Shuffles are seeded and identical across reruns.
    Returned sorted by mean importance, descending (columns with an undefined score last).
    """
    base = score(y, predict(X), weights)
    rng = np.random.default_rng(random_state)
    out = []
    for column in X.columns:
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[column] = X[column].to_numpy()[rng.permutation(len(X))]
            result = score(y, predict(shuffled), weights)
            if result.defined and base.defined:
                drops.append(base.value - result.value if greater_is_better else result.value - base.value)
        mean = float(np.mean(drops)) if len(drops) == repeats else float("nan")
        std = float(np.std(drops)) if len(drops) == repeats else float("nan")
        out.append(Importance(str(column), mean, std))
    return sorted(out, key=lambda i: (math.isnan(i.mean), -i.mean if not math.isnan(i.mean) else 0.0))
