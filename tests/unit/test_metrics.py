"""Metric formulas reproduce the worked example of specs/ai/evals/metric-definitions.md to 6 decimals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml_cycle.core.domain.metrics import MetricSuite, builtin_score

Y = [3, 0, 2, 7, 4]
YHAT = [2.5, 0.5, 2, 8, 3]
W = [1, 2, 1, 1, 1]
EXPECTED = {  # metric: (unweighted, weighted)
    "mse": (0.500000, 0.458333), "rmse": (0.707107, 0.677003), "mae": (0.600000, 0.583333),
    "median_ae": (0.500000, 0.500000), "r2": (0.906716, 0.922170), "adjusted_r2": (0.813433, 0.844340),
    "explained_variance": (0.906716, 0.923349), "mape": (13.988095, 13.988095), "smape": (52.017316, 76.681097),
    "max_error": (1.000000, 1.000000), "huber": (0.250000, 0.229167),
}


@pytest.mark.parametrize("metric", sorted(EXPECTED))
@pytest.mark.parametrize("weighted", [False, True])
def test_worked_example(metric: str, weighted: bool) -> None:
    score = builtin_score(metric, Y, YHAT, W if weighted else None, n_features=2, huber_delta=1.0)
    assert round(score.value, 6) == pytest.approx(EXPECTED[metric][weighted], abs=1e-6)


def test_mape_counts_excluded_zero_rows() -> None:
    assert builtin_score("mape", Y, YHAT).excluded_rows == 1


@pytest.mark.parametrize("metric", ["r2", "explained_variance"])
def test_constant_target_is_undefined(metric: str) -> None:
    score = builtin_score(metric, [1, 1, 1], [1, 2, 3])
    assert math.isnan(score.value) and score.reason


def test_adjusted_r2_needs_rows() -> None:
    assert not builtin_score("adjusted_r2", Y, YHAT, n_features=4).defined


def test_custom_metric_failures_become_nan() -> None:
    def boom(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        raise ValueError("bad")

    suite = MetricSuite([], {}, {"custom:a": (boom, {}), "custom:b": (lambda t, p: [1.0], {}),
                                 "custom:c": (lambda t, p: float("inf"), {}), "custom:d": (lambda t, p, k: k, {"k": 2})})
    assert [suite.score(m, Y, YHAT).defined for m in ("custom:a", "custom:b", "custom:c")] == [False] * 3
    assert suite.score("custom:d", Y, YHAT).value == 2.0
