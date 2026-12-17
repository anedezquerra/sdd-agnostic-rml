"""Deterministic synthetic regression and classification data (specs/data/contracts/synthetic-dataset.md)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TIERS = ["basic", "standard", "premium", "enterprise"]
TIER_P = [0.4, 0.3, 0.2, 0.1]
REGIONS = [f"R{i}" for i in range(1, 9)]
START = pd.Timestamp("2024-01-01 00:00:00")
TEMP_MEAN, TEMP_SD = 40.0, 15.0
YIELD_MEAN, YIELD_SD = 1595.0, 306.0  # approximate, only used to scale the classification ground truth
GRADES = ["A", "B", "C"]


def _clean(n_rows: int, n_groups: int, random_state: int) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    idx = np.arange(n_rows)
    temp = np.clip(rng.normal(TEMP_MEAN, TEMP_SD, n_rows), -50, 150)
    pressure = rng.uniform(50, 450, n_rows)
    tier = rng.choice(len(TIERS), size=n_rows, p=TIER_P)
    region = rng.integers(1, 9, n_rows)
    hours = idx % 24
    y = (500 + 12 * temp + 1.5 * pressure + 150 * tier + 20 * region + 80 * np.sin(2 * np.pi * hours / 24)
         + rng.normal(0, 60, n_rows))
    return pd.DataFrame({
        "record_id": [f"R-{i + 1:06d}" for i in idx],
        "event_timestamp": [(START + pd.Timedelta(hours=int(i))).strftime("%Y-%m-%d %H:%M:%S") for i in idx],
        "entity_group_id": [f"G-{i % n_groups + 1:03d}" for i in idx],
        "sensor_temp_c": temp,
        "near_event_pressure": pressure,
        "service_tier": [TIERS[t] for t in tier],
        "region_code": [REGIONS[r - 1] for r in region],
        "post_inspection_notes": [f"note-{i + 1}" for i in idx],
        "target_yield": np.clip(y, 0, 10000),
    })


def _rows(rng: np.random.Generator, n: int, count: int) -> np.ndarray:
    return np.sort(rng.choice(n, size=min(count, n), replace=False))


def make_synthetic_regression(n_rows: int = 1000, n_groups: int = 50, random_state: int = 42, *,
                              defects: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Return the synthetic frame; the same arguments always give an identical frame."""
    frame = _clean(n_rows, n_groups, random_state).astype(object)
    rng = np.random.default_rng(random_state + 1)
    n = len(frame)
    for key, spec in (defects or {}).items():
        if key == "missing":
            for col, pct in spec.items():
                frame.loc[_rows(rng, n, int(round(n * pct / 100))), col] = ""
        elif key in ("sentinels", "out_of_range", "unparseable"):
            for col, (value, count) in spec.items():
                frame.loc[_rows(rng, n, count), col] = value
        elif key == "infinite":
            for col, count in spec.items():
                for k, row in enumerate(_rows(rng, n, count)):
                    frame.loc[row, col] = "inf" if k % 2 == 0 else "-inf"
        elif key == "exact_duplicates":
            frame = pd.concat([frame] + [frame.iloc[[0]]] * spec, ignore_index=True)
        elif key == "duplicate_keys":
            frame.loc[_rows(rng, n, spec), "record_id"] = frame.loc[0, "record_id"]
        elif key == "leak_copy":
            frame[spec] = frame["target_yield"]
        elif key == "near_copy":
            source, new, sd = spec
            frame[new] = frame[source].astype(float) + rng.normal(0, sd, n)
        elif key == "extra_column":
            frame[spec] = "constant"
        elif key == "constant":
            frame[spec] = frame[spec].iloc[0]
        elif key == "zero_target_pct":
            frame.loc[_rows(rng, n, int(round(n * spec / 100))), "target_yield"] = 0.0
        elif key == "skew_target" and spec:
            y = frame["target_yield"].astype(float)
            frame["target_yield"] = np.exp((y - y.mean()) / y.std())
        else:
            raise ValueError(f"unknown defect switch {key!r}")
    return frame


def classification_probabilities(target_yield: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """True P(fail) per row and P(grade) per row and grade, from the regression target of the same rows."""
    z = (target_yield - YIELD_MEAN) / YIELD_SD
    fail = 1 / (1 + np.exp(-(2.5 * z - 2.2)))
    scores = np.exp(np.column_stack([-2 * z, np.full(len(z), 0.5), 2 * z - 0.8]))
    return fail, scores / scores.sum(axis=1, keepdims=True)


def make_synthetic_classification(n_rows: int = 1000, n_groups: int = 50, random_state: int = 42) -> pd.DataFrame:
    """The clean frame with a binary (`inspection_result`) and a three-class (`quality_grade`) target (ADR-010)."""
    frame = _clean(n_rows, n_groups, random_state)
    fail, grades = classification_probabilities(frame.pop("target_yield").to_numpy(dtype=float))
    rng = np.random.default_rng(random_state + 2)
    frame["inspection_result"] = np.where(rng.random(n_rows) < fail, "fail", "pass")
    drawn = (rng.random(n_rows)[:, None] > grades.cumsum(axis=1)).sum(axis=1)
    frame["quality_grade"] = np.array(GRADES)[np.minimum(drawn, len(GRADES) - 1)]
    return frame


def make_inference_frame(n_rows: int = 200, random_state: int = 7, drift: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Same columns without the target; `drift` shifts a column's mean by k training standard deviations."""
    frame = _clean(n_rows, 50, random_state).drop(columns=["target_yield"])
    training = _clean(1000, 50, 42)
    for col, k in (drift or {}).items():
        frame[col] = frame[col] + k * training[col].std()
    return frame


def write_dataset(frame: pd.DataFrame, path: Path, file_format: str = "csv") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if file_format == "csv":
        frame.to_csv(path, index=False)
    elif file_format == "parquet":
        frame.astype(str).to_parquet(path, index=False)
    else:
        frame.to_excel(path, index=False)
