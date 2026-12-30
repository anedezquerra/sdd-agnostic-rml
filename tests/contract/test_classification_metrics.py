"""The worked examples of specs/ai/evals/classification-metric-definitions.md equal scikit-learn's values.

The engine implements the binary metrics (tests/unit/test_binary_metrics.py) but not yet the multi-class ones
(ADR-010). Checking the document first means an implementation is tested against numbers known to be right.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from sklearn import metrics as sk

DOC = Path(__file__).resolve().parents[2] / "specs/ai/evals/classification-metric-definitions.md"
ROW = re.compile(r"^\| `(\w+)` \| ([-\d.]+) \| ([-\d.]+) \|$", re.MULTILINE)
WEIGHTS = {"unweighted": np.ones(6), "weighted": np.array([1.0, 2.0, 1.0, 1.0, 1.0, 1.0])}

BINARY_Y = np.array([1, 0, 1, 1, 0, 0])
BINARY_P = np.array([0.9, 0.4, 0.35, 0.8, 0.7, 0.1])
MULTI_Y = np.array([0, 0, 1, 1, 2, 2])
MULTI_P = np.array([[0.7, 0.2, 0.1], [0.4, 0.5, 0.1], [0.2, 0.6, 0.2],
                    [0.3, 0.4, 0.3], [0.1, 0.3, 0.6], [0.5, 0.1, 0.4]])


def binary_scores(w: np.ndarray) -> dict[str, float]:
    y, p, label = BINARY_Y, BINARY_P, (BINARY_P >= 0.5).astype(int)
    return {
        "accuracy": sk.accuracy_score(y, label, sample_weight=w),
        "balanced_accuracy": sk.balanced_accuracy_score(y, label, sample_weight=w),
        "precision": sk.precision_score(y, label, sample_weight=w),
        "recall": sk.recall_score(y, label, sample_weight=w),
        "f1": sk.f1_score(y, label, sample_weight=w),
        "mcc": sk.matthews_corrcoef(y, label, sample_weight=w),
        "roc_auc": sk.roc_auc_score(y, p, sample_weight=w),
        "pr_auc": sk.average_precision_score(y, p, sample_weight=w),
        "log_loss": sk.log_loss(y, p, sample_weight=w),
        "brier": sk.brier_score_loss(y, p, sample_weight=w),
    }


def multiclass_scores(w: np.ndarray) -> dict[str, float]:
    y, p, label = MULTI_Y, MULTI_P, MULTI_P.argmax(axis=1)
    onehot = np.eye(3)[y]
    return {
        "accuracy": sk.accuracy_score(y, label, sample_weight=w),
        "balanced_accuracy": sk.balanced_accuracy_score(y, label, sample_weight=w),
        "precision_macro": sk.precision_score(y, label, average="macro", sample_weight=w),
        "f1_macro": sk.f1_score(y, label, average="macro", sample_weight=w),
        "f1_weighted": sk.f1_score(y, label, average="weighted", sample_weight=w),
        "mcc": sk.matthews_corrcoef(y, label, sample_weight=w),
        "roc_auc_macro": float(np.mean([sk.roc_auc_score(onehot[:, k], p[:, k], sample_weight=w) for k in range(3)])),
        "pr_auc_macro": float(np.mean([sk.average_precision_score(onehot[:, k], p[:, k], sample_weight=w)
                                       for k in range(3)])),
        "log_loss": sk.log_loss(y, p, sample_weight=w),
        "brier_multiclass": float(np.average(((p - onehot) ** 2).sum(axis=1), weights=w)),
    }


def documented(heading: str) -> dict[str, tuple[str, str]]:
    section = DOC.read_text(encoding="utf-8").split(f"## Worked example: {heading}\n", 1)[1].split("\n## ", 1)[0]
    return {name: (plain, weighted) for name, plain, weighted in ROW.findall(section)}


@pytest.mark.parametrize(("heading", "scores"), [("binary", binary_scores), ("multi-class", multiclass_scores)])
def test_worked_examples_match_scikit_learn(heading: str, scores) -> None:
    plain, weighted = scores(WEIGHTS["unweighted"]), scores(WEIGHTS["weighted"])
    expected = {name: (f"{plain[name]:.6f}", f"{weighted[name]:.6f}") for name in plain}
    assert documented(heading) == expected


def test_every_defined_metric_has_a_worked_example_for_its_tasks() -> None:
    text = DOC.read_text(encoding="utf-8")
    rows = re.findall(r"^\| `(\w+)` \| ((?:binary|multi-class)(?:, multi-class)?) \|", text, re.MULTILINE)
    assert rows, "the definitions table was not found"
    for heading in ("binary", "multi-class"):
        assert {name for name, tasks in rows if heading in tasks.split(", ")} == set(documented(heading))
