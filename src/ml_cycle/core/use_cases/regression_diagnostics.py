"""Residual diagnostics of the evaluate stage (FR-EVL-03, test-residuals-schema.md): the regression task only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ml_cycle.core.domain import evaluation as ev
from ml_cycle.core.domain.features import outlier_bounds, outlier_mask

if TYPE_CHECKING:
    from ml_cycle.core.use_cases.evaluate import EvaluatedModel
    from ml_cycle.core.use_cases.train import TrainingSetup


@dataclass
class RegressionDiagnostics:
    """Per-row residuals of every evaluated model, and what the report shows about the champion's."""

    frame: pd.DataFrame
    worst: pd.DataFrame
    outside_count: int
    target_range: dict[str, float]


def regression_diagnostics(cfg: dict[str, Any], setup: TrainingSetup, models: list[EvaluatedModel],
                           champion: EvaluatedModel, test: pd.DataFrame, train_val: pd.DataFrame,
                           id_columns: list[str], top_features: list[str]) -> RegressionDiagnostics:
    """Build the test-residuals frame and the champion's largest errors with its most important features."""
    residuals = _residuals(cfg, setup, models, test, train_val, id_columns)
    champion_rows = residuals[residuals["model_role"] == champion.role]
    n_worst = int(cfg["evaluation"].get("residual_diagnostics", {}).get("top_n_worst_errors", 25))
    worst = champion_rows.sort_values("abs_error", ascending=False, kind="stable").head(n_worst)
    worst = worst[id_columns + ["y_true", "y_pred", "residual", "abs_error"]].copy()
    for column in top_features:
        worst[column] = test[column].reindex(worst.index % len(test)).to_numpy()
    return RegressionDiagnostics(residuals, worst, int(champion_rows["outside_training_range"].sum()),
                                 champion.metadata["target_range"])


def _residuals(cfg: dict[str, Any], setup: TrainingSetup, models: list[EvaluatedModel], test: pd.DataFrame,
               train_val: pd.DataFrame, id_columns: list[str]) -> pd.DataFrame:
    y_test, y_tv = setup.task.target_values(test[setup.target]), setup.task.target_values(train_val[setup.target])
    n_bins = int(cfg.get("analytic_eda", {}).get("target_diagnostics", {}).get("quantile_bins", 10))
    bins = ev.assign_bins(y_test, ev.target_bin_edges(y_tv, n_bins))
    numeric = setup.numeric_raw_features
    bounds = {c: outlier_bounds(pd.to_numeric(train_val[c], errors="coerce").to_numpy(dtype=float),
                                setup.outlier_cfg) for c in numeric}
    outliers = outlier_mask(test, numeric, bounds).to_numpy() if numeric and setup.outlier_cfg else \
        np.zeros(len(test), dtype=bool)
    parts = []
    for model in models:
        frame = test[id_columns].reset_index(drop=True).copy()
        frame["model_name"] = model.name
        frame["model_role"] = model.role
        frame["y_true"] = y_test
        frame["y_pred"] = model.y_pred
        for column, values in ev.residual_columns(y_test, model.y_pred).items():
            frame[column] = values
        frame["target_quantile_bin"] = bins
        frame["outside_training_range"] = ev.outside_range(model.y_pred, model.metadata["target_range"])
        frame["is_composite_outlier"] = outliers
        parts.append(frame)
    residuals = pd.concat(parts, ignore_index=True)
    residuals["target_quantile_bin"] = residuals["target_quantile_bin"].astype("int16")
    residuals["outside_training_range"] = residuals["outside_training_range"].astype(bool)
    residuals["is_composite_outlier"] = residuals["is_composite_outlier"].astype(bool)
    return residuals
