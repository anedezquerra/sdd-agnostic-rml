"""Training profiles stored in model bundles for inference drift checks (model-bundle-schema.md, FR-PRD-04)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DECILE_EDGES = 11


def training_profile(series: pd.Series, kind: str) -> dict[str, Any]:
    """Missing share plus decile edges and bin shares (numerical, datetime) or category shares (others)."""
    n = len(series)
    profile: dict[str, Any] = {"missing_share": float(series.isna().mean()) if n else 0.0}
    present = series.dropna()
    if kind in ("numerical", "datetime"):
        if kind == "datetime":
            values = pd.to_datetime(present, utc=True).astype("int64").to_numpy(dtype=float) / 1e9
        else:
            values = pd.to_numeric(present, errors="coerce").dropna().to_numpy(dtype=float)
        if len(values):
            edges = np.quantile(values, np.linspace(0, 1, DECILE_EDGES))
            counts = np.histogram(values, bins=np.unique(edges))[0] if len(np.unique(edges)) > 1 else np.array([len(values)])
            profile["quantile_edges"] = [float(e) for e in edges]
            profile["bin_shares"] = [float(c) / len(values) for c in counts]
        else:
            profile["quantile_edges"], profile["bin_shares"] = [], []
    else:
        shares = present.astype(str).value_counts(normalize=True).sort_index()
        profile["category_shares"] = {str(k): float(v) for k, v in shares.items()}
    return profile


PSI_FLOOR = 1e-4  # a bin share of 0 is floored before the log ratio (FR-PRD-04)


def _numbers(series: pd.Series) -> np.ndarray:
    """Present values as floats; datetimes as epoch seconds, as in ``training_profile``."""
    present = series.dropna()
    if isinstance(present.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(present.dtype):
        return np.asarray(pd.to_datetime(present, utc=True).astype("int64").to_numpy(dtype=float) / 1e9, dtype=float)
    return np.asarray(pd.to_numeric(present, errors="coerce").dropna().to_numpy(dtype=float), dtype=float)


def _psi(actual: np.ndarray, expected: np.ndarray) -> float:
    a, e = np.maximum(actual, PSI_FLOOR), np.maximum(expected, PSI_FLOOR)
    return float(np.sum((a - e) * np.log(a / e)))


def population_stability(series: pd.Series, profile: dict[str, Any]) -> float | None:
    """PSI of ``series`` against a training profile; None when either side has no present values.

    Numerical profiles use the training decile bins (values beyond the outer edges fall in the end bins);
    categorical profiles use the training categories plus one bin for unseen values. Missing values are
    left out on both sides: their share is tracked separately as ``missing_share``.
    """
    if "quantile_edges" in profile:
        edges = np.unique(np.asarray(profile["quantile_edges"], dtype=float))
        values = _numbers(series)
        if not len(values) or not len(edges):
            return None
        expected = np.asarray(profile["bin_shares"], dtype=float)
        bins = np.searchsorted(edges[1:-1], values, side="right") if len(edges) > 1 else np.zeros(len(values), int)
        actual = np.bincount(bins, minlength=len(expected))[: len(expected)] / len(values)
        return _psi(actual, expected)
    shares = profile.get("category_shares") or {}
    present = series.dropna().astype(str)
    if not len(present) or not shares:
        return None
    categories = list(shares)
    observed = present.value_counts(normalize=True)
    actual = np.array([float(observed.get(c, 0.0)) for c in categories]
                      + [float(observed[~observed.index.isin(categories)].sum())])
    expected = np.array([float(shares[c]) for c in categories] + [0.0])
    return _psi(actual, expected)
