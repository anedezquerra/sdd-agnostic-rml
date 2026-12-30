"""Binary classification metrics (specs/ai/evals/classification-metric-definitions.md).

``y`` is 1 for the positive class and 0 for the other; ``p`` is the predicted probability of the positive
class. Zero denominators caused by the model score 0; those caused by the data are undefined, with a reason.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

NAMES = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc", "roc_auc", "pr_auc", "log_loss", "brier")
NEEDS_POSITIVE = ("balanced_accuracy", "recall", "f1", "mcc", "roc_auc", "pr_auc")
NEEDS_NEGATIVE = ("balanced_accuracy", "mcc", "roc_auc")
EPSILON = 2.0**-52


def binary_score(metric: str, y: np.ndarray, p: np.ndarray, w: np.ndarray, threshold: float) -> tuple[float, str | None]:
    """One metric, or NaN and the reason it is undefined for these rows."""
    positive, negative = float(np.sum(w[y == 1])), float(np.sum(w[y == 0]))
    if metric in NEEDS_POSITIVE and positive == 0:
        return float("nan"), "no row of the positive class is observed"
    if metric in NEEDS_NEGATIVE and negative == 0:
        return float("nan"), "only the positive class is observed"
    if metric == "roc_auc":
        return float(roc_auc_score(y, p, sample_weight=w)), None
    if metric == "pr_auc":
        return float(average_precision_score(y, p, sample_weight=w)), None
    if metric == "brier":
        return float(np.average((p - y) ** 2, weights=w)), None
    if metric == "log_loss":
        clipped = np.clip(p, EPSILON, 1 - EPSILON)
        return float(-np.average(np.log(np.where(y == 1, clipped, 1 - clipped)), weights=w)), None
    predicted = p >= threshold
    tp, fp = float(np.sum(w[predicted & (y == 1)])), float(np.sum(w[predicted & (y == 0)]))
    fn, tn = positive - tp, negative - fp
    if metric == "accuracy":
        return (tp + tn) / (positive + negative), None
    if metric == "balanced_accuracy":
        return (tp / positive + tn / negative) / 2, None
    if metric == "precision":
        return (tp / (tp + fp) if tp + fp > 0 else 0.0), None
    if metric == "recall":
        return tp / positive, None
    if metric == "f1":
        return 2 * tp / (2 * tp + fp + fn), None
    if metric == "mcc":
        denominator = math.sqrt(max(tp + fp, 0.0)) * math.sqrt(max(tn + fn, 0.0)) * math.sqrt(positive * negative)
        return ((tp * tn - fp * fn) / denominator if denominator > 0 else 0.0), None
    raise KeyError(f"unknown binary metric {metric}")
