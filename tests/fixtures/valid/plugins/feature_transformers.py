"""Reference feature-plugin module for tests/fixtures/valid/pipeline_config.yaml.

Follows specs/data/contracts/feature-plugin.md: scikit-learn transformers that learn
only from training rows, never see the target in transform, are deterministic and
survive joblib serialization.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class GroupDeviation(BaseEstimator, TransformerMixin):
    """Value minus the training mean of its group.

    Inputs (in order): one numerical column, one grouping column.
    Output: ``deviation``.

    Args:
        min_count: Groups with fewer training rows use the overall training mean.
    """

    def __init__(self, min_count: int = 1) -> None:
        self.min_count = min_count

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> GroupDeviation:
        """Learn per-group means from training rows.

        Args:
            X: Training rows with the value column and the group column.
            y: Unused; this plugin does not declare ``uses_target``.

        Returns:
            The fitted transformer.
        """
        value, group = X.columns
        stats = X.groupby(group, observed=True)[value].agg(["mean", "count"])
        self.overall_mean_ = float(X[value].mean())
        self.group_means_ = stats.loc[stats["count"] >= self.min_count, "mean"].to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Subtract the learned group mean from each value.

        Args:
            X: Rows with the same two columns used in ``fit``.

        Returns:
            One column, ``deviation``, aligned with ``X``.
        """
        value, group = X.columns
        means = X[group].map(self.group_means_).astype(float).fillna(self.overall_mean_)
        return pd.DataFrame({"deviation": X[value] - means}, index=X.index)
