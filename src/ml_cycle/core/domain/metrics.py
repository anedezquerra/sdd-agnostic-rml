"""Built-in and custom metrics (FR-EVL-04, FR-EVL-02; specs/ai/evals/metric-definitions.md).

Classification formulas are in ``classification_metrics.py``. Every metric works on the original target scale, honours sample weights (except ``max_error``) and
reports undefined cases as ``NaN`` with a reason instead of raising, so callers decide whether an
undefined value is fatal (selection: E-TRN-002) or a notice (W-EVL-006).
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml_cycle.core.domain.classification_metrics import NAMES as BINARY_METRICS
from ml_cycle.core.domain.classification_metrics import binary_score
from ml_cycle.core.domain.task import LABEL_THRESHOLD, task_for

DIRECTION_TABLE = "specs/behavior/matrices/metric-direction.csv"
CUSTOM_PREFIX = "custom:"


@dataclass(frozen=True)
class Score:
    """A metric value, or NaN with the reason it is undefined."""

    value: float
    reason: str | None = None
    excluded_rows: int = 0  # rows left out of the formula (mape: y == 0)

    @property
    def defined(self) -> bool:
        return not math.isnan(self.value)


def _undefined(reason: str) -> Score:
    return Score(float("nan"), reason)


def _wmean(v: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * v) / np.sum(w))


def _wvar(v: np.ndarray, w: np.ndarray) -> float:
    mean = _wmean(v, w)
    return _wmean((v - mean) ** 2, w)


def _median_ae(r: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(np.abs(r), kind="stable")
    cumulative = np.cumsum(w[order])
    return float(np.abs(r)[order][np.searchsorted(cumulative, cumulative[-1] / 2.0 - 1e-12)])


def _r2(y: np.ndarray, r: np.ndarray, w: np.ndarray) -> Score:
    if _wvar(y, w) == 0:
        return _undefined("the target is constant (weighted variance 0)")
    return Score(1.0 - float(np.sum(w * r**2)) / float(np.sum(w * (y - _wmean(y, w)) ** 2)))


def _mape(y: np.ndarray, r: np.ndarray, w: np.ndarray) -> Score:
    keep = y != 0
    excluded = int((~keep).sum())
    if not keep.any():
        return Score(float("nan"), "every observed target is 0", excluded)
    return Score(100.0 * float(np.sum(w[keep] * np.abs(r[keep]) / np.abs(y[keep])) / np.sum(w[keep])), None, excluded)


def _smape(y: np.ndarray, yhat: np.ndarray, r: np.ndarray, w: np.ndarray) -> float:
    denominator = np.abs(y) + np.abs(yhat)
    terms = np.divide(2.0 * np.abs(r), denominator, out=np.zeros_like(r), where=denominator != 0)
    return 100.0 * _wmean(terms, w)


def _huber(r: np.ndarray, w: np.ndarray, delta: float) -> float:
    a = np.abs(r)
    return _wmean(np.where(a <= delta, 0.5 * r**2, delta * (a - 0.5 * delta)), w)


def builtin_score(metric: str, y_true: Any, y_pred: Any, sample_weight: Any = None, *,
                  n_features: int | None = None, huber_delta: float = 1.0) -> Score:
    """Compute one built-in metric exactly as defined in metric-definitions.md.

    Args:
        metric: Built-in metric name.
        y_true: Observed target, original scale; 1 (positive) and 0 for a binary metric.
        y_pred: Predictions, original scale; probabilities of the positive class for a binary metric.
        sample_weight: Row weights, or None for unit weights.
        n_features: Columns of the transformed feature matrix (``adjusted_r2`` only).
        huber_delta: Huber threshold in target units.

    Returns:
        The score, NaN with a reason when the metric is undefined for these rows.
    """
    y = np.asarray(y_true, dtype=float)
    yhat = np.asarray(y_pred, dtype=float)
    w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if metric in BINARY_METRICS:
        return Score(*binary_score(metric, y, yhat, w, LABEL_THRESHOLD))
    r = y - yhat
    if metric == "mse":
        return Score(_wmean(r**2, w))
    if metric == "rmse":
        return Score(math.sqrt(_wmean(r**2, w)))
    if metric == "mae":
        return Score(_wmean(np.abs(r), w))
    if metric == "median_ae":
        return Score(_median_ae(r, w))
    if metric == "r2":
        return _r2(y, r, w)
    if metric == "adjusted_r2":
        n, p = len(y), n_features
        if p is None or n <= p + 1:
            return _undefined(f"n = {n} rows is not above p + 1 = {p if p is None else p + 1} (W-EVL-005)")
        base = _r2(y, r, w)
        return base if not base.defined else Score(1.0 - (1.0 - base.value) * (n - 1) / (n - p - 1))
    if metric == "explained_variance":
        if _wvar(y, w) == 0:
            return _undefined("the target is constant (weighted variance 0)")
        return Score(1.0 - _wvar(r, w) / _wvar(y, w))
    if metric == "mape":
        return _mape(y, r, w)
    if metric == "smape":
        return Score(_smape(y, yhat, r, w))
    if metric == "max_error":
        return Score(float(np.max(np.abs(r))))
    if metric == "huber":
        return Score(_huber(r, w, huber_delta))
    raise KeyError(f"unknown built-in metric {metric}")


def builtin_directions(root: Path) -> dict[str, bool]:
    """``greater_is_better`` per built-in metric from metric-direction.csv."""
    rows = csv.DictReader(io.StringIO((root / DIRECTION_TABLE).read_text(encoding="utf-8")))
    return {r["metric"]: r["greater_is_better"] == "true" for r in rows if not r["metric"].startswith(CUSTOM_PREFIX)}


@dataclass(frozen=True)
class MetricSuite:
    """The metrics of a configuration with their directions and custom-metric callables."""

    names: list[str]
    greater_is_better: dict[str, bool]
    custom: dict[str, tuple[Callable[..., Any], dict[str, Any]]]
    huber_delta: float = 1.0
    plugin_values: Callable[[np.ndarray], np.ndarray] | None = None  # predictions as plugins take them

    def score(self, metric: str, y_true: Any, y_pred: Any, sample_weight: Any = None,
              n_features: int | None = None) -> Score:
        """Score one metric; a custom metric that raises or returns a non-finite scalar is NaN with a reason."""
        if not metric.startswith(CUSTOM_PREFIX):
            return builtin_score(metric, y_true, y_pred, sample_weight, n_features=n_features,
                                 huber_delta=self.huber_delta)
        fn, kwargs = self.custom[metric]
        predicted = np.asarray(y_pred, dtype=float)
        if self.plugin_values is not None:
            predicted = self.plugin_values(predicted)
        try:
            value = fn(np.asarray(y_true, dtype=float), predicted, **kwargs)
        except Exception as exc:  # plugin code; policy decided by the caller (W-PLG-001 / E-PLG-004)
            return _undefined(f"{metric} raised {exc.__class__.__name__}: {exc}")
        if isinstance(value, np.ndarray) and value.shape == ():
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            return _undefined(f"{metric} returned a non-scalar {type(value).__name__}")
        if not math.isfinite(float(value)):
            return _undefined(f"{metric} returned the non-finite value {value}")
        return Score(float(value))


def metric_suite(cfg: dict[str, Any], root: Path, custom_module: Any | None) -> MetricSuite:
    """Collect the evaluation metrics plus the selection metrics, with their directions."""
    directions = builtin_directions(root)
    evaluation = cfg["evaluation"]
    custom: dict[str, tuple[Callable[..., Any], dict[str, Any]]] = {}
    for m in evaluation.get("custom_metrics", []):
        name = CUSTOM_PREFIX + m["name"]
        directions[name] = bool(m["greater_is_better"])
        if custom_module is not None:
            custom[name] = (getattr(custom_module, m["function"]), dict(m.get("kwargs", {})))
    modeling = cfg["modeling"]
    selection = [modeling["primary_metric"]] + ([modeling["tie_breaker_metric"]] if modeling.get("tie_breaker_metric") else [])
    names = list(dict.fromkeys(selection + list(evaluation.get("builtin_metrics", []))
                               + [CUSTOM_PREFIX + m["name"] for m in evaluation.get("custom_metrics", [])]))
    return MetricSuite(names, directions, custom, float(evaluation.get("huber_delta", 1.0)),
                       task_for(cfg).plugin_values)
