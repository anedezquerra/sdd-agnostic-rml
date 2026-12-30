"""Isolated partitioning at the end of validate (FR-MOD-01, ADR-007)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from ml_cycle.core.domain.task import task_for
from ml_cycle.shared.errors import Notices, PipelineError

CV_FOLD = "_cv_fold"


@dataclass
class Partitions:
    train: pd.DataFrame
    val: pd.DataFrame | None
    test: pd.DataFrame


def _split(frame: pd.DataFrame, fraction: float, cfg: dict[str, Any], notices: Notices, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into (rest, held_out) with the configured strategy; held_out has `fraction` of rows or groups."""
    part, seed, task = cfg["partitioning"], cfg["project"]["random_state"], task_for(cfg)
    strategy = part["split_strategy"]
    if len(frame) < 2:
        raise PipelineError.of("E-PRT-001", f"{label}: {len(frame)} rows cannot be split")
    if strategy == "group":
        groups = frame[part["group_column"]].astype(str)
        if groups.nunique() < 2:
            raise PipelineError.of("E-PRT-001", f"{label}: {groups.nunique()} group(s) cannot be split")
        rest_idx, held_idx = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(frame, groups=groups))
    elif strategy == "temporal":
        times = frame[part["temporal_column"]]
        n_held = max(1, int(round(len(frame) * fraction)))
        cutoff = times.sort_values(kind="stable").iloc[len(frame) - n_held]
        held_mask = (times >= cutoff).to_numpy()  # rows sharing the cutoff timestamp stay together
        rest_idx, held_idx = np.flatnonzero(~held_mask), np.flatnonzero(held_mask)
    else:
        stratify = None
        if strategy == task.stratified_split:
            n_splits = part.get("cv_strategy", {}).get("n_splits", 5)
            on_both_sides = math.ceil(1 / min(fraction, 1 - fraction))  # never more strata than rows on either side
            stratify = task.strata(frame[_target_name(cfg)], part, max(2 * max(n_splits, 2), on_both_sides))
            if stratify is None:
                notices.add("W-PRT-004", f"{label}: fewer than 2 target bins after merging; split made at random")
            else:
                n_held, n_strata = math.ceil(len(frame) * fraction), stratify.nunique()
                if min(n_held, len(frame) - n_held) < n_strata:
                    raise PipelineError.of("E-PRT-001", f"{label}: {n_held} held-out and {len(frame) - n_held} other rows "
                                           f"cannot both hold {n_strata} classes")
        rest_idx, held_idx = train_test_split(np.arange(len(frame)), test_size=fraction, random_state=seed,
                                              stratify=None if stratify is None else stratify.to_numpy())
    if len(rest_idx) == 0 or len(held_idx) == 0:
        raise PipelineError.of("E-PRT-001", f"{label}: a partition would be empty")
    return frame.iloc[np.sort(rest_idx)], frame.iloc[np.sort(held_idx)]


def _target_name(cfg: dict[str, Any]) -> str:
    return str(next(v["name"] for v in cfg["variables"] if v["dependency"] == "dependent"))


def _assign_folds(frame: pd.DataFrame, cfg: dict[str, Any], notices: Notices) -> pd.Series:
    """Fold index per row; -1 marks rows that are never in a validation fold (time_series_split's first chunk)."""
    part, seed, task = cfg["partitioning"], cfg["project"]["random_state"], task_for(cfg)
    cv = part["cv_strategy"]
    n_splits, method = cv.get("n_splits", 5), cv.get("method", "kfold")
    if len(frame) < n_splits:
        raise PipelineError.of("E-PRT-001", f"{len(frame)} Train+Val rows cannot form {n_splits} folds")
    folds = np.full(len(frame), -1)
    index = np.arange(len(frame))
    if method == "group_kfold":
        groups = frame[part["group_column"]].astype(str).to_numpy()
        if len(set(groups)) < n_splits:
            raise PipelineError.of("E-PRT-001", f"{len(set(groups))} groups cannot form {n_splits} folds")
        splits = GroupKFold(n_splits=n_splits).split(index, groups=groups)
    elif method == "time_series_split":
        order = np.argsort(frame[part["temporal_column"]].to_numpy(), kind="stable")
        splits = ((order[tr], order[te]) for tr, te in TimeSeriesSplit(n_splits=n_splits).split(order))
    elif method == task.stratified_cv:
        strata = task.strata(frame[_target_name(cfg)], part, 2 * n_splits)
        if strata is None:
            notices.add("W-PRT-004", "fewer than 2 target bins for stratified folds; using k-fold")
            splits = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(index)
        else:
            if strata.value_counts().max() < n_splits:
                raise PipelineError.of("E-PRT-001", f"no class has the {n_splits} Train+Val rows that {n_splits} stratified "
                                       "folds need")
            splits = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(index, strata.to_numpy())
    else:
        splits = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(index)
    with warnings.catch_warnings():  # a class with fewer rows than folds is allowed; _check_classes decides
        warnings.filterwarnings("ignore", message="The least populated class", category=UserWarning)
        for fold, (_, held) in enumerate(splits):
            folds[held] = fold
    return pd.Series(folds, index=frame.index, name=CV_FOLD)


def fold_training_rows(folds: pd.Series, fold: int, method: str) -> pd.Series:
    """Mask of the rows a fold trains on.

    ``time_series_split`` trains on everything before the held-out block (fold -1 is the lead-in chunk that is
    never held out); the other methods train on every other fold.
    """
    return folds < fold if method == "time_series_split" else folds != fold


def _check_classes(parts: Partitions, cfg: dict[str, Any]) -> None:
    """Every class must be in Test and in the training rows of every fold, or in Train (FR-TSK-03)."""
    task, target = task_for(cfg), _target_name(cfg)
    task.check_presence(parts.test[target], "the Test partition")
    if parts.val is not None:
        task.check_presence(parts.train[target], "the Train partition")
        return
    folds, method = parts.train[CV_FOLD], cfg["partitioning"]["cv_strategy"].get("method", "kfold")
    for fold in sorted(int(k) for k in folds.unique() if k >= 0):
        task.check_presence(parts.train.loc[fold_training_rows(folds, fold, method), target],
                            f"the training rows of fold {fold}")


def partition(frame: pd.DataFrame, cfg: dict[str, Any], notices: Notices) -> Partitions:
    """Create Train(/Validation)/Test; with CV, fold numbers go into the train partition's _cv_fold column."""
    part = cfg["partitioning"]
    train_val, test = _split(frame, part["test_size"], cfg, notices, "Train+Val/Test split")
    if part.get("cv_strategy", {}).get("enabled"):
        train = train_val.copy()
        train[CV_FOLD] = _assign_folds(train_val, cfg, notices).to_numpy()
        parts = Partitions(train=train.reset_index(drop=True), val=None, test=test.reset_index(drop=True))
        _check_classes(parts, cfg)
        return parts
    train, val = _split(train_val, part.get("validation_size", 0.2), cfg, notices, "Train/Validation split")
    parts = Partitions(train=train.reset_index(drop=True), val=val.reset_index(drop=True), test=test.reset_index(drop=True))
    _check_classes(parts, cfg)
    return parts
