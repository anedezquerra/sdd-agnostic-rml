"""Property tests for partitioning (FR-MOD-01, ADR-007, split-cv-compatibility.csv).

Hypothesis generates datasets and partition settings; every strategy and every split/CV combination that
the compatibility table allows must keep these guarantees, whatever the data:

* Train, Validation and Test are disjoint, cover every row, are non-empty and are reproducible;
* a group never appears in two partitions, nor in two CV folds (group split, group k-fold);
* with a temporal split, every Train/Validation row is strictly earlier than every Test row, and
  time-series folds never validate on rows older than the rows before them;
* a binary target has both classes in Test and in the training rows of every fold, or the run is refused;
* target bins hold enough rows, and stratification is given up only when two such bins are impossible.
"""

from __future__ import annotations

import csv
import io
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ml_cycle.core.domain.partitioning import CV_FOLD, fold_training_rows, partition
from ml_cycle.core.domain.task import REGRESSION, target_bins, task_for, task_rules
from ml_cycle.shared.config.loader import GENERATED
from ml_cycle.shared.errors import Notices, PipelineError

COMPATIBILITY = GENERATED / "specs/behavior/matrices/split-cv-compatibility.csv"
TABLE = [(r["split_strategy"], r["cv_method"])
         for r in csv.DictReader(io.StringIO(COMPATIBILITY.read_text(encoding="utf-8")))
         if r["verdict"] == "allowed"]
BINARY = {"project": {"task_type": "binary"},
          "variables": [{"name": "label", "type": "categorical", "dependency": "dependent", "positive_class": "yes"}]}


def _allowed(task: Any) -> list[tuple[str, str]]:
    rules = task_rules(GENERATED, task)
    return [(split, cv) for split, cv in TABLE
            if split in rules["split_strategies"].split("|") and cv in rules["cv_methods"].split("|")]


ALLOWED, ALLOWED_BINARY = _allowed(REGRESSION), _allowed(task_for(BINARY))
STRATEGIES = ("random", "stratified_binned", "group", "temporal")
PROFILE = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@st.composite
def datasets(draw: Any) -> pd.DataFrame:
    """Rows with a unique id, a target, a group (several rows per group) and timestamps with ties."""
    n = draw(st.integers(min_value=60, max_value=240))
    n_groups = draw(st.integers(min_value=12, max_value=40))
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    rng = np.random.default_rng(seed)
    hours = np.sort(rng.integers(0, n // 2, n))  # repeated hours: ties at the temporal cutoff
    return pd.DataFrame({
        "row_id": np.arange(n),
        "y": rng.normal(100, 25, n).round(draw(st.integers(min_value=0, max_value=3))),
        "group": rng.integers(0, n_groups, n).astype(str),
        "when": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.permutation(hours), unit="h"),
    })


def _cfg(split: str, cv_method: str | None, seed: int, test_size: float, validation_size: float) -> dict[str, Any]:
    part: dict[str, Any] = {"test_size": test_size, "validation_size": validation_size, "split_strategy": split,
                            "stratify_bins": 5, "temporal_column": "when", "group_column": "group",
                            "cv_strategy": {"enabled": cv_method is not None, "method": cv_method or "kfold",
                                            "n_splits": 5}}
    return {"project": {"random_state": seed}, "partitioning": part,
            "variables": [{"name": "y", "dependency": "dependent"}]}


def _ids(frame: pd.DataFrame | None) -> set[int]:
    return set() if frame is None else set(frame["row_id"])


def _check_disjoint_cover(parts: Any, frame: pd.DataFrame) -> None:
    train, val, test = _ids(parts.train), _ids(parts.val), _ids(parts.test)
    assert train and test and (parts.val is None or val)
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == set(frame["row_id"])


def _check_groups(parts: Any) -> None:
    owners: dict[str, set[str]] = {}
    for label, frame in (("train", parts.train), ("val", parts.val), ("test", parts.test)):
        for group in ([] if frame is None else frame["group"].unique()):
            owners.setdefault(group, set()).add(label)
    assert all(len(labels) == 1 for labels in owners.values()), "a group straddles two partitions"


def _check_temporal(parts: Any) -> None:
    earlier = parts.train if parts.val is None else pd.concat([parts.train, parts.val])
    assert earlier["when"].max() < parts.test["when"].min(), "a Train/Validation row is not earlier than Test"
    if parts.val is not None:
        assert parts.train["when"].max() < parts.val["when"].min(), "a Train row is not earlier than Validation"


@PROFILE
@given(frame=datasets(), split=st.sampled_from(STRATEGIES), seed=st.integers(0, 10_000),
       test_size=st.sampled_from([0.1, 0.2, 0.3]), validation_size=st.sampled_from([0.15, 0.25]))
def test_holdout_partitions_are_disjoint_complete_and_reproducible(frame: pd.DataFrame, split: str, seed: int,
                                                                   test_size: float, validation_size: float) -> None:
    cfg = _cfg(split, None, seed, test_size, validation_size)
    parts = partition(frame, cfg, Notices())
    _check_disjoint_cover(parts, frame)
    again = partition(frame, cfg, Notices())
    for a, b in ((parts.train, again.train), (parts.val, again.val), (parts.test, again.test)):
        pd.testing.assert_frame_equal(a, b)
    if split == "group":
        _check_groups(parts)
    if split == "temporal":
        _check_temporal(parts)


@pytest.mark.parametrize(("split", "cv_method"), ALLOWED)
@PROFILE
@given(frame=datasets(), seed=st.integers(0, 10_000), test_size=st.sampled_from([0.1, 0.2, 0.3]))
def test_allowed_split_and_cv_combinations_never_leak(split: str, cv_method: str, frame: pd.DataFrame, seed: int,
                                                      test_size: float) -> None:
    parts = partition(frame, _cfg(split, cv_method, seed, test_size, 0.2), Notices())
    _check_disjoint_cover(parts, frame)
    folds = parts.train[CV_FOLD]
    assert set(folds) <= set(range(-1, 5))
    if cv_method == "time_series_split":
        times = parts.train["when"]
        for k in range(5):
            assert (folds == k).any(), f"fold {k} is empty"
            assert times[folds < k].max() <= times[folds == k].min(), f"fold {k} validates on older rows"
    else:
        assert (folds >= 0).all(), "a Train+Val row is in no validation fold"
        assert set(folds) == set(range(5)), "a fold is empty"
    if split == "group":
        _check_groups(parts)
        assert parts.train.groupby("group")[CV_FOLD].nunique().max() == 1, "a group straddles two folds"
    if split == "temporal":
        _check_temporal(parts)


@PROFILE
@given(frame=datasets(), n_bins=st.integers(2, 20), min_count=st.integers(2, 60))
def test_target_bins_are_filled_and_dropped_only_when_two_are_impossible(frame: pd.DataFrame, n_bins: int,
                                                                         min_count: int) -> None:
    y = frame["y"]
    unmerged, bins = target_bins(y, n_bins, 1), target_bins(y, n_bins, min_count)
    assert unmerged is not None
    below = unmerged.value_counts().sort_index().cumsum().iloc[:-1]  # rows under every possible cut
    two_possible = bool(((below >= min_count) & (len(y) - below >= min_count)).any())
    assert (bins is not None) is two_possible
    if bins is not None:
        assert bins.value_counts().min() >= min_count
        assert bins.loc[y.sort_values().index].is_monotonic_increasing, "a bin is not a range of target values"


@PROFILE
@given(frame=datasets(), seed=st.integers(0, 10_000), test_size=st.sampled_from([0.02, 0.05, 0.9]))
def test_a_stratified_split_works_with_a_very_small_or_large_test_size(frame: pd.DataFrame, seed: int,
                                                                       test_size: float) -> None:
    cfg = _cfg("stratified_binned", "kfold", seed, test_size, 0.2)
    cfg["partitioning"]["stratify_bins"] = 20
    cfg["partitioning"]["cv_strategy"]["enabled"] = False
    _check_disjoint_cover(partition(frame, cfg, Notices()), frame)


def test_the_compatibility_table_allows_each_strategy_at_least_once() -> None:
    """Guards the parametrisation above: an empty or renamed table would silently test nothing."""
    assert {split for split, _ in ALLOWED} == set(STRATEGIES)
    assert {split for split, _ in ALLOWED_BINARY} == {"random", "stratified", "group", "temporal"}
    assert {split for split, _ in TABLE} == {split for split, _ in ALLOWED + ALLOWED_BINARY}


@pytest.mark.parametrize(("split", "cv_method"), ALLOWED_BINARY)
@PROFILE
@given(frame=datasets(), share=st.sampled_from([0.03, 0.1, 0.4]), seed=st.integers(0, 10_000))
def test_a_binary_partitioning_has_both_classes_everywhere_or_is_refused(split: str, cv_method: str, frame: pd.DataFrame,
                                                                         share: float, seed: int) -> None:
    positive = np.random.default_rng(seed).permutation(len(frame)) < max(1, round(share * len(frame)))
    frame = frame.assign(label=np.where(positive, "yes", "no"))
    cfg = _cfg(split, cv_method, seed, 0.2, 0.2)
    cfg = {**cfg, "project": {**cfg["project"], **BINARY["project"]}, "variables": BINARY["variables"]}
    try:
        parts = partition(frame, cfg, Notices())
    except PipelineError as error:
        assert error.code == "E-PRT-002"
        assert split != "stratified" or positive.sum() < 10, "a stratified split of enough rows never loses a class"
        return
    _check_disjoint_cover(parts, frame)
    assert set(parts.test["label"]) == {"yes", "no"}
    folds = parts.train[CV_FOLD]
    for k in range(5):
        assert set(parts.train.loc[fold_training_rows(folds, k, cv_method), "label"]) == {"yes", "no"}
