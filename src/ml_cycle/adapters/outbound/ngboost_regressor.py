"""scikit-learn adapter for ``ngboost.NGBRegressor`` (estimator registry, FR-CFG-05).

``ngboost.NGBRegressor`` does not inherit ``RegressorMixin``, so scikit-learn 1.6+ does not tag it as a
regressor and ``StackingRegressor`` / ``VotingRegressor`` reject it. This subclass only adds the tag; fitting
and seeding are ngboost's own. The engine uses point predictions (``predict``, the mean of the predictive
distribution), never ``pred_dist``.
"""

from __future__ import annotations

from typing import Any

import ngboost
from sklearn.base import RegressorMixin


class NGBRegressor(RegressorMixin, ngboost.NGBRegressor):  # type: ignore[misc]
    """``ngboost.NGBRegressor`` tagged as a scikit-learn regressor; parameters are unchanged."""

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.estimator_type = "regressor"
        return tags

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """R² like every scikit-learn regressor (ngboost's own ``score`` is the negative log-likelihood)."""
        return float(RegressorMixin.score(self, X, y, sample_weight=sample_weight))
