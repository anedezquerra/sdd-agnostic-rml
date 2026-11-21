"""Reference custom-metric plugin for tests/fixtures/valid/pipeline_config.yaml.

Follows specs/data/contracts/custom-metric-plugin.md: pure, deterministic,
module-level functions taking (y_true, y_pred, **kwargs) and returning a finite float.
"""

import numpy as np


def asymmetric_underprediction_penalty(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    under_weight: float = 2.0,
    over_weight: float = 1.0,
) -> float:
    """Mean absolute error with under-predictions weighted more heavily.

    Args:
        y_true: Observed targets on the original scale.
        y_pred: Predictions on the original scale.
        under_weight: Weight applied when the model predicts below the truth.
        over_weight: Weight applied when the model predicts at or above the truth.

    Returns:
        The weighted mean absolute error (lower is better).
    """
    residual = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    weights = np.where(residual > 0, under_weight, over_weight)
    return float(np.mean(weights * np.abs(residual)))


def only_y_true(y_true: np.ndarray) -> float:
    """Invalid on purpose: cannot take (y_true, y_pred) (E-PLG-003)."""
    return float(np.mean(y_true))
