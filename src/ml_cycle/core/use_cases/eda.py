"""The eda stage (spec §5, FR-EDA-01…05, FR-VIS-01…03, FR-FE-05, ADR-007).

Statistics cover the analysed rows: Train+Val by default, all rows with ``analytic_eda.include_test_rows``.
Derived features are computed by fitting the feature step on those rows. Nothing computed here is used by
training (FR-MOD-02).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ml_cycle.core.domain import eda
from ml_cycle.core.domain.charts import ChartPlan, plan_charts
from ml_cycle.core.domain.features import DerivedFeatures, output_columns
from ml_cycle.core.domain.partitioning import CV_FOLD
from ml_cycle.core.domain.preprocessing import FEATURE_KINDS
from ml_cycle.core.use_cases.train import inherited_acquisition
from ml_cycle.shared.errors import Notices

EDA_FEATURE_KINDS = tuple(k for k in FEATURE_KINDS if k != "datetime")  # datetime features are not profiled
SUMMARY_COLUMNS = [
    "variable", "type", "dependency", "acquisition_time", "leakage_flag", "n_rows", "n_missing", "missing_pct",
    "missingness_recommendation", "n_out_of_range", "out_of_range_pct", "n_unique", "mean", "std", "min", "q1",
    "median", "q3", "max", "skewness", "excess_kurtosis", "n_outliers_composite", "outlier_pct",
    "pearson_with_target", "spearman_with_target", "mutual_info_with_target", "vif", "high_corr_partners",
]
INT_COLUMNS = ("n_rows", "n_missing", "n_out_of_range", "n_unique", "n_outliers_composite")


@dataclass
class Column:
    """A declared variable or a derived-feature output analysed by EDA."""

    name: str
    kind: str
    dependency: str
    acquisition_time: str
    derived: bool = False

    @property
    def leakage_flag(self) -> str:
        if self.dependency == "dependent":
            return "target"
        if self.acquisition_time == "after_target":
            return "after_target_stripped"
        if self.acquisition_time == "near_target" and self.dependency == "independent":
            return "near_target_allowed"
        return "none"

    @property
    def numerical_feature(self) -> bool:
        return self.kind == "numerical" and self.dependency == "independent"


@dataclass
class EdaResult:
    frame: pd.DataFrame  # analysed rows with derived columns appended
    columns: list[Column]
    summary: pd.DataFrame
    target: eda.TargetDiagnostics
    target_name: str
    pairs: list[tuple[str, str, float]]  # flagged high-correlation pairs, each once
    charts: list[ChartPlan]
    derived_invalid: dict[str, int]


def run_eda(frames: dict[str, pd.DataFrame], cfg: dict[str, Any], notices: Notices, plugin_module: str | None,
            out_of_range: dict[str, int], matrix: dict[tuple[str, str], dict[str, str]]) -> EdaResult:
    """Analyse the given partitions (train/val, plus test when included); ``out_of_range`` covers the same rows."""
    order = [k for k in ("train_split", "val_split", "test_split") if k in frames]
    frame = pd.concat([frames[k].drop(columns=[CV_FOLD], errors="ignore") for k in order], ignore_index=True)
    random_state = int(cfg["project"]["random_state"])
    target = next(v for v in cfg["variables"] if v["dependency"] == "dependent")
    y = frame[target["name"]]
    columns = [Column(v["name"], v["type"], v["dependency"], v["acquisition_time"]) for v in cfg["variables"]]

    derived_specs = list((cfg.get("feature_engineering") or {}).get("derived_features", []))
    invalid: dict[str, int] = {}
    if derived_specs:
        declared = {v["name"] for v in cfg["variables"]}
        inputs = [v["name"] for v in cfg["variables"]
                  if v["name"] in {i for d in derived_specs for i in d["inputs"] if i in declared}]
        step = DerivedFeatures(derived_specs, plugin_module).fit(frame[inputs], y)
        computed = step.compute(frame[inputs])
        invalid = {k: v for k, v in computed.invalid.items() if v}
        acquisition = inherited_acquisition(cfg)
        new = [c for c in computed.frame.columns if c not in frame.columns]
        frame = pd.concat([frame, computed.frame[new].reset_index(drop=True)], axis=1)
        for spec in derived_specs:
            for column, kind in output_columns(spec):
                columns.append(Column(column, kind, "independent", acquisition[spec["name"]], derived=True))
            if invalid.get(spec["name"]):
                notices.add("W-FE-001", f"{invalid[spec['name']]} values of derived feature {spec['name']} are invalid "
                            f"({spec['operation']}) and were set to missing", variable=spec["name"],
                            count=invalid[spec["name"]])

    analytic = cfg.get("analytic_eda", {})
    outlier_cfg = analytic.get("outlier_detection", {})
    collinearity = analytic.get("collinearity", {})
    numeric = [c.name for c in columns if c.numerical_feature]
    features = {c.name: c.kind for c in columns if c.dependency == "independent" and c.kind in EDA_FEATURE_KINDS}
    mutual = eda.mutual_information(frame, features, y, random_state)
    matrix_corr = eda.correlation_matrix(frame[numeric], collinearity.get("correlation_method", "spearman"))
    threshold = float(collinearity.get("high_corr_threshold", 0.9))
    partners = eda.high_corr_partners(matrix_corr, threshold)
    pairs = [(a, b, float(matrix_corr.loc[a, b])) for i, a in enumerate(numeric) for b in numeric[i + 1:]
             if b in partners[a]]
    vifs = eda.vif(frame[numeric]) if collinearity.get("compute_vif", True) else {}

    n_rows = len(frame)
    rows = []
    for c in columns:
        series = frame[c.name]
        n_missing = int(series.isna().sum())
        missing_pct = 100.0 * n_missing / n_rows if n_rows else 0.0
        row: dict[str, Any] = dict.fromkeys(SUMMARY_COLUMNS)
        row.update(variable=c.name, type=c.kind, dependency=c.dependency, acquisition_time=c.acquisition_time,
                   leakage_flag=c.leakage_flag, n_rows=n_rows, n_missing=n_missing, missing_pct=missing_pct,
                   missingness_recommendation=eda.missingness_recommendation(missing_pct, analytic.get("missingness", {})),
                   n_unique=int(series.nunique(dropna=True)), high_corr_partners=partners.get(c.name, []))
        if not c.derived and c.name in out_of_range:
            row["n_out_of_range"] = out_of_range[c.name]
            row["out_of_range_pct"] = 100.0 * out_of_range[c.name] / n_rows if n_rows else 0.0
        if c.kind == "numerical":
            values = series.dropna().to_numpy(dtype=float)
            if len(values):
                q1, median, q3 = np.percentile(values, [25, 50, 75])
                row.update(mean=float(values.mean()), std=float(values.std(ddof=1)) if len(values) > 1 else None,
                           min=float(values.min()), q1=float(q1), median=float(median), q3=float(q3), max=float(values.max()))
                if len(values) > 2 and values.std() > 0:
                    from scipy import stats

                    row.update(skewness=float(stats.skew(values)), excess_kurtosis=float(stats.kurtosis(values)))
        if c.numerical_feature:
            flagged = eda.composite_outliers(series.to_numpy(dtype=float), outlier_cfg)
            present = int(series.notna().sum())
            row["n_outliers_composite"] = int(flagged.sum())
            row["outlier_pct"] = 100.0 * int(flagged.sum()) / present if present else 0.0
            row["pearson_with_target"], row["spearman_with_target"] = eda.target_correlations(series, y)
            row["vif"] = vifs.get(c.name)
        if c.name in features:
            row["mutual_info_with_target"] = mutual.get(c.name)
        rows.append(row)
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    for name in INT_COLUMNS:
        summary[name] = summary[name].astype("Int64")
    for name in SUMMARY_COLUMNS:
        if name not in INT_COLUMNS and name not in ("variable", "type", "dependency", "acquisition_time", "leakage_flag",
                                                    "missingness_recommendation", "high_corr_partners"):
            summary[name] = summary[name].astype("float64")

    diagnostics = eda.target_diagnostics(y, analytic, target.get("target_transform", "none"))
    kinds = {c.name: c.kind for c in columns}
    charts = plan_charts(frame, kinds, cfg, matrix, random_state)
    return EdaResult(frame, columns, summary, diagnostics, target["name"], pairs, charts, invalid)
