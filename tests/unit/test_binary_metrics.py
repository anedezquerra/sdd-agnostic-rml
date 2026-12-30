"""Binary metrics of the engine (specs/ai/evals/classification-metric-definitions.md)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from ml_cycle.core.domain.metrics import MetricSuite, builtin_score
from ml_cycle.core.domain.task import task_for

DOC = Path(__file__).resolve().parents[2] / "specs/ai/evals/classification-metric-definitions.md"
SECTION = DOC.read_text(encoding="utf-8").split("## Worked example: binary\n", 1)[1].split("\n## ", 1)[0]
EXPECTED = {name: (float(a), float(b)) for name, a, b in
            re.findall(r"^\| `(\w+)` \| ([-\d.]+) \| ([-\d.]+) \|$", SECTION, re.MULTILINE)}
Y = np.array([1, 0, 1, 1, 0, 0])
P = np.array([0.9, 0.4, 0.35, 0.8, 0.7, 0.1])
W = np.array([1.0, 2.0, 1.0, 1.0, 1.0, 1.0])


def test_the_document_covers_ten_metrics() -> None:
    assert len(EXPECTED) == 10


@pytest.mark.parametrize("metric", sorted(EXPECTED))
def test_worked_example(metric: str) -> None:
    plain, weighted = EXPECTED[metric]
    assert builtin_score(metric, Y, P).value == pytest.approx(plain, abs=1e-6)
    assert builtin_score(metric, Y, P, W).value == pytest.approx(weighted, abs=1e-6)


@pytest.mark.parametrize("metric", ["balanced_accuracy", "recall", "f1", "mcc", "roc_auc", "pr_auc"])
def test_no_positive_rows_is_undefined_with_a_reason(metric: str) -> None:
    score = builtin_score(metric, np.zeros(4), np.array([0.1, 0.6, 0.2, 0.3]))
    assert not score.defined and score.reason


@pytest.mark.parametrize(("metric", "defined"), [("balanced_accuracy", False), ("roc_auc", False), ("mcc", False),
                                                 ("recall", True), ("f1", True), ("pr_auc", True)])
def test_no_negative_rows(metric: str, defined: bool) -> None:
    assert builtin_score(metric, np.ones(3), np.array([0.1, 0.6, 0.2])).defined is defined


def test_a_model_that_never_predicts_the_positive_class_scores_zero() -> None:
    p = np.full(6, 0.2)
    assert [builtin_score(m, Y, p).value for m in ("precision", "recall", "f1", "mcc")] == [0.0] * 4


def test_certain_mistakes_keep_log_loss_finite() -> None:
    assert builtin_score("log_loss", np.array([1.0, 0.0]), np.array([0.0, 1.0])).value == pytest.approx(36.0437, abs=1e-3)


def test_custom_metrics_get_labels_not_probabilities() -> None:
    seen = {}

    def metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        seen["y"], seen["p"] = y_true, y_pred
        return 1.0

    task = task_for({"project": {"task_type": "binary"},
                     "variables": [{"name": "y", "type": "boolean", "dependency": "dependent"}]})
    suite = MetricSuite(["custom:m"], {"custom:m": True}, {"custom:m": (metric, {})}, plugin_values=task.plugin_values)
    assert suite.score("custom:m", Y, P).value == 1.0
    assert seen["p"].tolist() == [1, 0, 0, 1, 1, 0] and seen["y"].dtype == seen["p"].dtype == np.float64
