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
