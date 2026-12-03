"""Isolated partitioning at the end of validate (FR-MOD-01, ADR-007)."""

from __future__ import annotations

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

from ml_cycle.shared.errors import Notices, PipelineError

CV_FOLD = "_cv_fold"


@dataclass
class Partitions:
    train: pd.DataFrame
    val: pd.DataFrame | None
    test: pd.DataFrame


def target_bins(y: pd.Series, n_bins: int, min_count: int) -> pd.Series | None:
    """Quantile bins of the target; sparse bins merge into a neighbour. None when fewer than 2 bins remain."""
    if y.nunique() < 2:
        return None
    edges = np.unique(np.quantile(y.to_numpy(dtype=float), np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return None
    codes = pd.Series(np.searchsorted(edges[1:-1], y.to_numpy(), side="right"), index=y.index)
    counts = codes.value_counts().sort_index()
    while len(counts) > 1 and counts.min() < min_count:
        small = counts.idxmin()
        position = list(counts.index).index(small)
        neighbour = counts.index[position - 1] if position > 0 else counts.index[position + 1]
        codes = codes.replace(small, neighbour)
        counts = codes.value_counts().sort_index()
    return codes if len(counts) >= 2 else None


def _split(frame: pd.DataFrame, fraction: float, cfg: dict[str, Any], notices: Notices, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into (rest, held_out) with the configured strategy; held_out has `fraction` of rows or groups."""
    part, seed = cfg["partitioning"], cfg["project"]["random_state"]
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
        if strategy == "stratified_binned":
            n_splits = part.get("cv_strategy", {}).get("n_splits", 5)
            bins = target_bins(frame[_target_name(cfg)], part.get("stratify_bins", 10), 2 * max(n_splits, 2))
            if bins is None:
                notices.add("W-PRT-004", f"{label}: fewer than 2 target bins after merging; split made at random")
            stratify = bins
        rest_idx, held_idx = train_test_split(np.arange(len(frame)), test_size=fraction, random_state=seed,
                                              stratify=None if stratify is None else stratify.to_numpy())
    if len(rest_idx) == 0 or len(held_idx) == 0:
        raise PipelineError.of("E-PRT-001", f"{label}: a partition would be empty")
    return frame.iloc[np.sort(rest_idx)], frame.iloc[np.sort(held_idx)]


def _target_name(cfg: dict[str, Any]) -> str:
    return str(next(v["name"] for v in cfg["variables"] if v["dependency"] == "dependent"))


def _assign_folds(frame: pd.DataFrame, cfg: dict[str, Any], notices: Notices) -> pd.Series:
    """Fold index per row; -1 marks rows that are never in a validation fold (time_series_split's first chunk)."""
    part, seed = cfg["partitioning"], cfg["project"]["random_state"]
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
    elif method == "stratified_binned_kfold":
        bins = target_bins(frame[_target_name(cfg)], part.get("stratify_bins", 10), 2 * n_splits)
        if bins is None:
            notices.add("W-PRT-004", "fewer than 2 target bins for stratified folds; using k-fold")
            splits = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(index)
        else:
            splits = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(index, bins.to_numpy())
    else:
        splits = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(index)
    for fold, (_, held) in enumerate(splits):
        folds[held] = fold
    return pd.Series(folds, index=frame.index, name=CV_FOLD)


def partition(frame: pd.DataFrame, cfg: dict[str, Any], notices: Notices) -> Partitions:
    """Create Train(/Validation)/Test; with CV, fold numbers go into the train partition's _cv_fold column."""
    part = cfg["partitioning"]
    train_val, test = _split(frame, part["test_size"], cfg, notices, "Train+Val/Test split")
    if part.get("cv_strategy", {}).get("enabled"):
        train = train_val.copy()
        train[CV_FOLD] = _assign_folds(train_val, cfg, notices).to_numpy()
        return Partitions(train=train.reset_index(drop=True), val=None, test=test.reset_index(drop=True))
    train, val = _split(train_val, part.get("validation_size", 0.2), cfg, notices, "Train/Validation split")
    return Partitions(train=train.reset_index(drop=True), val=val.reset_index(drop=True), test=test.reset_index(drop=True))
