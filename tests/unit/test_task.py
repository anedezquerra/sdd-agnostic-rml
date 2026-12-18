"""The task interface (ADR-010 §2) with regression as its only implementation."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression

import ml_cycle
from ml_cycle.core.domain.task import REGRESSION, TASKS, target_bins, task_for
from ml_cycle.shared.config.loader import GENERATED
from ml_cycle.shared.errors import Notices, PipelineError

PACKAGE = Path(ml_cycle.__file__).parent
MATRIX = GENERATED / "specs/behavior/matrices/split-cv-compatibility.csv"


def test_regression_is_the_only_task_until_the_contract_offers_another() -> None:
    schema = json.loads((GENERATED / "specs/data/schemas/pipeline_config.schema.json").read_text(encoding="utf-8"))
    declared = schema["properties"]["project"]["properties"].get("task_type", {"enum": ["regression"]})["enum"]
    assert sorted(TASKS) == sorted(declared)
    assert task_for({"project": {"name": "p"}}) is REGRESSION and task_for({}) is REGRESSION


def test_the_stages_never_test_the_task_type() -> None:
    """ADR-010 §2: only task.py reads ``task_type``; the stages call the interface or look up a table."""
    offenders = [p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*.py")
                 if "task_type" in p.read_text(encoding="utf-8") and p.name != "task.py"]
    assert offenders == []
    compared = [p.name for p in PACKAGE.rglob("*.py")
                if re.search(r"task(\.name)?\s*(==|!=)", p.read_text(encoding="utf-8"))]
    assert compared == []


def test_stratified_names_exist_in_the_split_table() -> None:
    table = pd.read_csv(MATRIX)
    assert REGRESSION.stratified_split in set(table["split_strategy"])
    assert REGRESSION.stratified_cv in set(table["cv_method"])


@pytest.mark.parametrize(("transform", "values"), [("box-cox", [0.0, 1.0, 2.0]), ("log1p", [-1.0, 1.0, 2.0])])
def test_a_transform_the_target_cannot_take_is_refused(transform: str, values: list[float]) -> None:
    with pytest.raises(PipelineError) as error:
        REGRESSION.check_target(pd.Series(values), {"name": "y", "target_transform": transform}, Notices())
    assert error.value.code == "E-ING-011"


def test_few_distinct_target_values_are_noticed() -> None:
    few, many = Notices(), Notices()
    REGRESSION.check_target(pd.Series(np.arange(9.0)), {"name": "y"}, few)
    REGRESSION.check_target(pd.Series(np.arange(10.0)), {"name": "y"}, many)
    assert few.codes() == ["W-ING-007"] and many.codes() == []


def test_strata_are_target_quantiles_or_none() -> None:
    y = pd.Series(np.arange(100.0), index=np.arange(100) + 7)
    strata = REGRESSION.strata(y, {"stratify_bins": 10}, 10)
    assert strata is not None and strata.index.equals(y.index)
    assert strata.value_counts().tolist() == [10] * 10 and strata.is_monotonic_increasing
    assert target_bins(pd.Series([1.0] * 50 + [2.0]), 10, 10) is None


@pytest.mark.parametrize(("rows", "merged"), [(80, [16] * 5), (90, [18] * 5), (70, [14] * 5), (50, [10] * 5),
                                              (25, [10, 15]), (19, None)])
def test_sparse_target_bins_merge_into_as_many_filled_bins_as_possible(rows: int, merged: list[int] | None) -> None:
    """All ten quantile bins are below the minimum of 10: they pair up instead of collapsing into one."""
    strata = target_bins(pd.Series(np.arange(float(rows))), 10, 10)
    assert (None if strata is None else strata.value_counts().sort_index().tolist()) == merged


@pytest.mark.parametrize(("transform", "wrapped"), [("none", False), ("log1p", True), ("yeo-johnson", True)])
def test_wrap_applies_the_target_transform_and_predicts_on_the_original_scale(transform: str, wrapped: bool) -> None:
    X = pd.DataFrame({"x": np.arange(50.0)})
    y = REGRESSION.target_values(3.0 * X["x"] + 5.0)
    model = REGRESSION.wrap(LinearRegression(), transform).fit(X, y)
    assert isinstance(model, TransformedTargetRegressor) is wrapped
    predicted = REGRESSION.predict(model, X)
    assert predicted.shape == (50,) and np.corrcoef(predicted, y)[0, 1] > 0.9 and 60 < predicted.mean() < 100


def test_naive_reference_is_the_weighted_mean_or_the_median() -> None:
    y, w = np.array([1.0, 2.0, 9.0]), np.array([1.0, 1.0, 2.0])
    assert [REGRESSION.naive_strategy(m) for m in ("rmse", "mae", "median_ae", "mape", "custom:x")] == [
        "mean", "median", "median", "median", "mean"]
    assert REGRESSION.naive_prediction("mean", y, w, 2).tolist() == [5.25, 5.25]
    assert REGRESSION.naive_prediction("mean", y, None, 1).tolist() == [4.0]
    assert REGRESSION.naive_prediction("median", y, w, 2).tolist() == [2.0, 2.0]


def test_predictions_outside_the_training_range_are_counted() -> None:
    metadata = REGRESSION.target_metadata(np.array([10.0, 20.0]))
    assert metadata == {"target_range": {"min": 10.0, "max": 20.0}}
    notices = Notices()
    assert REGRESSION.audit_predictions(np.array([9.0, 10.0, 20.0, 21.0]), metadata, notices) == {
        "extrapolation_share": 0.5}
    assert notices.codes() == ["I-PRD-001"]
    quiet = Notices()
    assert REGRESSION.audit_predictions(np.array([10.0, 20.0]), metadata, quiet) == {"extrapolation_share": 0.0}
    assert quiet.codes() == []
