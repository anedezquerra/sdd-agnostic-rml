"""Derived features computed inside the model pipeline (ADR-009, FR-FE-01…04).

``DerivedFeatures`` is the first step of every model pipeline. Stateful operations and plugins learn
only in ``fit`` (training rows of a fold, or Train+Val for the final refit); ``transform`` applies the
learned state to any rows. Operations follow specs/behavior/matrices/derived-feature-operations.csv.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ml_cycle.shared.errors import PipelineError

DATE_UNITS = {"days": 86400.0, "hours": 3600.0, "seconds": 1.0}
NUMERIC_OPERATIONS = {"sum", "difference", "product", "ratio", "log1p", "sqrt", "square", "abs", "clip",
                      "date_diff", "group_mean", "group_count"}


def output_columns(spec: dict[str, Any]) -> list[tuple[str, str]]:
    """Generated column names and types of one derived feature (plugin outputs are ``<name>__<output>``)."""
    if spec["operation"] == "plugin":
        return [(f"{spec['name']}__{o['name']}", o["type"]) for o in spec["outputs"]]
    if spec["operation"] == "bin":
        return [(spec["name"], "ordinal")]
    if spec["operation"] == "concat":
        return [(spec["name"], "categorical")]
    return [(spec["name"], "numerical")]


def _numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[columns].apply(lambda s: pd.to_numeric(s, errors="coerce")).astype(float)


def _key(series: pd.Series) -> pd.Series:
    """Group keys as plain strings, missing kept as missing."""
    return series.astype(object).where(series.notna(), None).map(lambda v: None if v is None else str(v))


@dataclass
class Computed:
    """Derived columns for some rows plus the invalid-value count per derived feature (W-FE-001)."""

    frame: pd.DataFrame
    invalid: dict[str, int] = field(default_factory=dict)


class DerivedFeatures(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Append the configured derived features to the raw input frame.

    Args:
        specs: ``feature_engineering.derived_features`` entries, in declaration order.
        plugin_module: Name under which the feature plugin module is registered in ``sys.modules``.
    """

    def __init__(self, specs: list[dict[str, Any]] | None = None, plugin_module: str | None = None) -> None:
        self.specs = specs
        self.plugin_module = plugin_module

    # ------------------------------------------------------------------ fitting
    def fit(self, X: pd.DataFrame, y: Any = None) -> DerivedFeatures:
        """Learn bin edges, group statistics and plugin state from the given (training) rows."""
        self.state_: dict[str, Any] = {}
        work = X.copy()
        target = None if y is None else pd.Series(np.asarray(y, dtype=float), index=X.index)
        for spec in self.specs or []:
            self.state_[spec["name"]] = self._fit_one(spec, work, target)
            values, _ = self._apply(spec, work)
            for column in values.columns:
                work[column] = values[column]
        return self

    def _fit_one(self, spec: dict[str, Any], work: pd.DataFrame, y: pd.Series | None) -> Any:
        op, inputs, params = spec["operation"], spec["inputs"], spec.get("params", {})
        if op == "bin":
            x = _numeric(work, inputs).iloc[:, 0].dropna().to_numpy()
            n_bins = int(params.get("n_bins", 5))
            if params.get("strategy", "quantile") == "uniform":
                edges = np.linspace(x.min(), x.max(), n_bins + 1) if len(x) else np.zeros(n_bins + 1)
            else:
                edges = np.quantile(x, np.linspace(0, 1, n_bins + 1)) if len(x) else np.zeros(n_bins + 1)
            return {"edges": np.unique(edges).tolist()}
        if op == "group_mean":
            value = _numeric(work, inputs[:1]).iloc[:, 0]
            group = _key(work[inputs[1]])
            stats = value.groupby(group, dropna=True).agg(["mean", "count"])
            min_count = int(params.get("min_count", 1))
            return {"means": {str(k): float(v) for k, v in stats.loc[stats["count"] >= min_count, "mean"].items()},
                    "overall_mean": float(value.mean())}
        if op == "group_count":
            return {"counts": {str(k): int(v) for k, v in _key(work[inputs[0]]).value_counts(dropna=True).items()}}
        if op == "plugin":
            return self._fit_plugin(spec, work, y)
        return None

    def _plugin_class(self, spec: dict[str, Any]) -> Any:
        module = sys.modules.get(self.plugin_module or "")
        if module is None:
            raise PipelineError.of("E-PLG-005", f"feature plugin module {self.plugin_module} is not loaded")
        return getattr(module, spec["plugin_class"])

    def _fit_plugin(self, spec: dict[str, Any], work: pd.DataFrame, y: pd.Series | None) -> Any:
        """Fit a plugin and check its output contract on the training rows (feature-plugin.md, E-FE-001/002)."""
        plugin = self._plugin_class(spec)(**spec.get("params", {}))
        inputs = work[spec["inputs"]].copy()
        plugin.fit(inputs, y if spec.get("uses_target") else None)
        first = self._plugin_output(spec, plugin, inputs)
        second = self._plugin_output(spec, plugin, work[spec["inputs"]].copy())
        if not first.equals(second):
            raise PipelineError.of("E-FE-002", f"plugin {spec['plugin_class']} of {spec['name']} gave different "
                                   "results on two transform calls with the same rows", feature=spec["name"])
        return plugin

    def _plugin_output(self, spec: dict[str, Any], plugin: Any, inputs: pd.DataFrame) -> pd.DataFrame:
        columns = output_columns(spec)
        try:
            raw = plugin.transform(inputs)
        except Exception as exc:  # noqa: BLE001 - plugin code; any failure breaks the output contract
            raise PipelineError.of("E-FE-001", f"plugin {spec['plugin_class']} of {spec['name']} failed in "
                                   f"transform: {exc!r}", feature=spec["name"]) from None
        values = raw.to_numpy() if isinstance(raw, pd.DataFrame) else np.asarray(raw)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.ndim != 2 or values.shape != (len(inputs), len(columns)):
            raise PipelineError.of("E-FE-001", f"plugin {spec['plugin_class']} of {spec['name']} returned shape "
                                   f"{values.shape}; expected ({len(inputs)}, {len(columns)})", feature=spec["name"])
        out = pd.DataFrame(values, index=inputs.index, columns=[c for c, _ in columns])
        for column, kind in columns:
            if kind == "numerical":
                converted = pd.to_numeric(out[column], errors="coerce")
                if (converted.isna() & out[column].notna()).any():
                    raise PipelineError.of("E-FE-001", f"plugin {spec['plugin_class']} of {spec['name']} returned "
                                           f"non-numeric values for numerical output {column}", feature=spec["name"])
                out[column] = converted.astype(float)
            else:
                out[column] = out[column].astype(object).where(out[column].notna(), None)
        return out

    # ------------------------------------------------------------------ applying
    def _apply(self, spec: dict[str, Any], work: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Compute one derived feature for ``work``; return its column(s) and the invalid-value count."""
        op, inputs, params, name = spec["operation"], spec["inputs"], spec.get("params", {}), spec["name"]
        state: Any = self.state_.get(name)
        invalid = pd.Series(False, index=work.index)
        if op in ("sum", "product", "difference", "ratio", "log1p", "sqrt", "square", "abs", "clip"):
            x = _numeric(work, inputs)
            first = x.iloc[:, 0]
            if op == "sum":
                value = x.sum(axis=1, skipna=False)
            elif op == "product":
                value = x.prod(axis=1, skipna=False)
            elif op == "difference":
                value = first - x.iloc[:, 1]
            elif op == "ratio":
                invalid = x.iloc[:, 1].eq(0)
                value = (first / x.iloc[:, 1].where(~invalid))
            elif op == "log1p":
                invalid = first.le(-1)
                value = np.log1p(first.where(~invalid))
            elif op == "sqrt":
                invalid = first.lt(0)
                value = np.sqrt(first.where(~invalid))
            elif op == "square":
                value = first**2
            elif op == "abs":
                value = first.abs()
            else:
                value = first.clip(lower=params.get("lower"), upper=params.get("upper"))
            value = value.replace([np.inf, -np.inf], np.nan)
            return pd.DataFrame({name: value.astype(float)}), int(invalid.sum())
        if op == "bin":
            x = _numeric(work, inputs).iloc[:, 0]
            inner = np.asarray(state["edges"][1:-1], dtype=np.float64)
            codes = np.digitize(x.to_numpy(), inner, right=False).astype(float)
            return pd.DataFrame({name: np.where(x.isna(), np.nan, codes)}, index=work.index), 0
        if op == "date_diff":
            a, b = (pd.to_datetime(work[c], utc=True) for c in inputs)
            seconds = (a - b).dt.total_seconds()
            return pd.DataFrame({name: seconds / DATE_UNITS[params.get("unit", "days")]}), 0
        if op == "concat":
            parts = [_key(work[c]) for c in inputs]
            missing = pd.concat([p.isna() for p in parts], axis=1).any(axis=1)
            joined = parts[0].fillna("").astype(str)
            for p in parts[1:]:
                joined = joined + params.get("separator", "_") + p.fillna("").astype(str)
            return pd.DataFrame({name: joined.where(~missing, None)}), 0
        if op == "group_mean":
            means = _key(work[inputs[1]]).map(state["means"]).astype(float)
            return pd.DataFrame({name: means.fillna(state["overall_mean"])}), 0
        if op == "group_count":
            counts = _key(work[inputs[0]]).map(state["counts"]).astype(float)
            return pd.DataFrame({name: counts.fillna(0.0)}), 0
        out = self._plugin_output(spec, state, work[inputs].copy())
        non_finite = 0
        for column, kind in output_columns(spec):
            if kind == "numerical":
                bad = ~np.isfinite(out[column]) & out[column].notna()
                non_finite += int(bad.sum())
                out[column] = out[column].where(~bad)
        return out, non_finite

    def compute(self, X: pd.DataFrame) -> Computed:
        """Return ``X`` with every derived feature appended and the invalid-value counts per feature."""
        work = X.copy()
        invalid: dict[str, int] = {}
        for spec in self.specs or []:
            values, bad = self._apply(spec, work)
            invalid[spec["name"]] = bad
            for column in values.columns:
                work[column] = values[column].to_numpy()
        return Computed(work, invalid)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.compute(X).frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        names = list(input_features or [])
        return np.asarray(names + [c for s in self.specs or [] for c, _ in output_columns(s)], dtype=object)


# ---------------------------------------------------------------------- outlier thresholds (FR-EDA-02)
def outlier_bounds(x: np.ndarray, outlier_cfg: dict[str, Any]) -> tuple[float, float]:
    """Lower and upper bounds outside which the composite outlier score reaches the cutoff.

    Each enabled method defines an interval; a value outside a method's interval adds that method's
    weight. Walking each side's thresholds from the narrowest outwards, the bound is the first threshold
    at which the accumulated weight reaches ``combined_score_cutoff``. Methods with MAD = 0 or σ = 0
    contribute nothing (FR-EDA-02). Returns (-inf, inf) when no combination reaches the cutoff.
    """
    x = x[np.isfinite(x)]
    cutoff = float(outlier_cfg.get("combined_score_cutoff", 0.5))
    methods = outlier_cfg.get("methods", {})
    sides: list[tuple[float, float, float]] = []  # (lower, upper, weight)
    if len(x):
        median = float(np.median(x))
        m = methods.get("modified_z_score", {})
        mad = float(np.median(np.abs(x - median)))
        if m.get("enabled") and mad > 0:
            half = float(m["threshold"]) * mad / 0.6745
            sides.append((median - half, median + half, float(m["weight"])))
        m = methods.get("mean_std_z_score", {})
        sd = float(np.std(x))
        if m.get("enabled") and sd > 0:
            mean = float(np.mean(x))
            sides.append((mean - float(m["std_multiplier"]) * sd, mean + float(m["std_multiplier"]) * sd, float(m["weight"])))
        m = methods.get("tail_percentile", {})
        if m.get("enabled"):
            lo, hi = np.percentile(x, [float(m["lower_percentile"]), float(m["upper_percentile"])])
            sides.append((float(lo), float(hi), float(m["weight"])))

    def bound(values: list[tuple[float, float]], reverse: bool) -> float:
        total = 0.0
        for threshold, weight in sorted(values, reverse=reverse):
            total += weight
            if total >= cutoff - 1e-12:
                return threshold
        return float("inf") if not reverse else float("-inf")

    lower = bound([(lo, w) for lo, _, w in sides], reverse=True)
    upper = bound([(hi, w) for _, hi, w in sides], reverse=False)
    return lower, upper


def outlier_mask(frame: pd.DataFrame, columns: list[str], bounds: dict[str, tuple[float, float]]) -> pd.Series:
    """Rows flagged as outliers on any of the given numerical columns, using learned bounds."""
    flagged = pd.Series(False, index=frame.index)
    for column in columns:
        lower, upper = bounds[column]
        x = pd.to_numeric(frame[column], errors="coerce")
        flagged |= x.lt(lower) | x.gt(upper)
    return flagged
