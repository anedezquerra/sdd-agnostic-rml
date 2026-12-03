"""Analytic EDA (spec §5.1, FR-EDA-01…04): descriptive statistics only; nothing here is reused by training.

Every function takes the analysed rows (Train+Val by default) and the ``analytic_eda`` configuration and
returns plain values, so the use case can assemble the EDA summary (eda-summary-schema.md) and the report.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression

SCORE_TOLERANCE = 1e-9  # S_i >= cutoff is decided with this tolerance (weights such as 0.25 + 0.35)
NORMALITY_SWITCH = 5000  # Shapiro-Wilk up to this many values, D'Agostino-Pearson above (FR-EDA-03)


# ---------------------------------------------------------------------- FR-EDA-01
def missingness_recommendation(missing_pct: float, missingness: dict[str, Any]) -> str:
    """The row of missingness-triage.csv that ``missing_pct`` falls into."""
    if missing_pct <= float(missingness.get("keep_max_pct", 5.0)):
        return "keep_variable"
    if missing_pct <= float(missingness.get("impute_max_pct", 40.0)):
        return "analyze_imputation"
    return "drop_variable"


# ---------------------------------------------------------------------- FR-EDA-02
def method_indicators(x: np.ndarray, outlier_cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Binary indicator I_m(x_i) of every enabled method; missing values are never flagged.

    A method whose scale is zero (MAD = 0 for modified_z_score, σ = 0 for mean_std_z_score) flags nothing.
    """
    values = np.asarray(x, dtype=float)
    finite = np.isfinite(values)
    present = values[finite]
    methods = outlier_cfg.get("methods", {})
    out: dict[str, np.ndarray] = {}
    for name, m in methods.items():
        if not m.get("enabled"):
            continue
        flags = np.zeros(len(values), dtype=bool)
        if len(present):
            if name == "modified_z_score":
                median = float(np.median(present))
                mad = float(np.median(np.abs(present - median)))
                if mad > 0:
                    flags[finite] = np.abs(0.6745 * (present - median) / mad) > float(m["threshold"])
            elif name == "mean_std_z_score":
                sd = float(np.std(present))
                if sd > 0:
                    flags[finite] = np.abs(present - float(np.mean(present))) > float(m["std_multiplier"]) * sd
            elif name == "tail_percentile":
                lo, hi = np.percentile(present, [float(m["lower_percentile"]), float(m["upper_percentile"])])
                flags[finite] = (present < lo) | (present > hi)
        out[name] = flags
    return out


def composite_scores(x: np.ndarray, outlier_cfg: dict[str, Any]) -> np.ndarray:
    """S_i = Σ w_m · I_m(x_i) over the enabled methods; NaN where x_i is missing."""
    values = np.asarray(x, dtype=float)
    methods = outlier_cfg.get("methods", {})
    score = np.zeros(len(values))
    for name, flags in method_indicators(values, outlier_cfg).items():
        score += float(methods[name]["weight"]) * flags
    score[~np.isfinite(values)] = np.nan
    return score


def composite_outliers(x: np.ndarray, outlier_cfg: dict[str, Any]) -> np.ndarray:
    """Rows whose composite score reaches ``combined_score_cutoff``."""
    score = composite_scores(x, outlier_cfg)
    cutoff = float(outlier_cfg.get("combined_score_cutoff", 0.5))
    return np.asarray(np.nan_to_num(score, nan=-1.0) >= cutoff - SCORE_TOLERANCE, dtype=bool)


# ---------------------------------------------------------------------- FR-EDA-03
@dataclass
class TargetDiagnostics:
    n: int
    skewness: float | None
    excess_kurtosis: float | None
    zero_inflation_pct: float
    normality_test: str
    normality_p_value: float | None
    bins: list[dict[str, Any]]  # {bin, lower, upper, share_pct}
    sparse_bins: list[int]  # 1-based numbers of bins below min_bin_share_pct
    warnings: list[str] = field(default_factory=list)
    recommendation: str | None = None  # transform name


def quantile_bins(y: np.ndarray, n_bins: int) -> list[dict[str, Any]]:
    """Share of rows in each of ``n_bins`` quantile bins.

    Edges are the quantiles at 0, 1/n, …, 1; a value belongs to bin i when edge_i ≤ value < edge_{i+1}
    (the last bin also holds the maximum). Ties at an edge collapse bins, which then hold no rows.
    """
    values = np.asarray(y, dtype=float)
    edges = np.quantile(values, np.linspace(0, 1, n_bins + 1))
    codes = np.searchsorted(edges[1:-1], values, side="right")
    counts = np.bincount(codes, minlength=n_bins)
    return [{"bin": i + 1, "lower": float(edges[i]), "upper": float(edges[i + 1]),
             "share_pct": 100.0 * float(counts[i]) / len(values)} for i in range(n_bins)]


def target_diagnostics(y: pd.Series, cfg: dict[str, Any], target_transform: str) -> TargetDiagnostics:
    td = cfg.get("target_diagnostics", {})
    values = y.dropna().to_numpy(dtype=float)
    n = len(values)
    constant = n < 2 or float(np.std(values)) == 0
    skew = None if constant else float(stats.skew(values))
    kurt = None if constant else float(stats.kurtosis(values))  # Fisher: excess kurtosis
    zero_pct = 100.0 * float((values == 0).sum()) / n if n else 0.0
    test = "Shapiro-Wilk" if n <= NORMALITY_SWITCH else "D'Agostino-Pearson"
    p_value: float | None = None
    if not constant and n >= (3 if test == "Shapiro-Wilk" else 8):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_value = float(stats.shapiro(values).pvalue if test == "Shapiro-Wilk" else stats.normaltest(values).pvalue)
    bins = quantile_bins(values, int(td.get("quantile_bins", 10))) if n else []
    min_share = float(td.get("min_bin_share_pct", 3.0))
    sparse = [b["bin"] for b in bins if b["share_pct"] < min_share]
    out = TargetDiagnostics(n, skew, kurt, zero_pct, test, p_value, bins, sparse)
    skew_limit, kurt_limit = float(td.get("skewness_warning_threshold", 1.0)), float(td.get("kurtosis_warning_threshold", 3.0))
    if skew is not None and abs(skew) > skew_limit:
        out.warnings.append(f"Skewness {skew:.4f} exceeds the threshold of {skew_limit:.4f} in absolute value.")
        if target_transform == "none":
            out.recommendation = "log1p" if float(values.min()) > 0 else "yeo-johnson"
    if kurt is not None and abs(kurt) > kurt_limit:
        out.warnings.append(f"Excess kurtosis {kurt:.4f} exceeds the threshold of {kurt_limit:.4f} in absolute value.")
    zero_limit = float(td.get("zero_inflation_warning_pct", 20.0))
    if zero_pct > zero_limit:
        out.warnings.append(f"Zero inflation: {zero_pct:.1f}% of target values are 0, above the threshold of {zero_limit:.1f}%.")
    if sparse:
        out.warnings.append(f"Sparse quantile bins (below {min_share:.1f}% of rows): {', '.join(map(str, sparse))}.")
    return out


# ---------------------------------------------------------------------- FR-EDA-04
def _corr(a: pd.Series, b: pd.Series, method: str) -> float | None:
    both = pd.concat([a, b], axis=1).dropna()
    if len(both) < 3 or both.iloc[:, 0].nunique() < 2 or both.iloc[:, 1].nunique() < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = both.iloc[:, 0].corr(both.iloc[:, 1], method=method)
    return None if value is None or math.isnan(value) else float(value)


def target_correlations(x: pd.Series, y: pd.Series) -> tuple[float | None, float | None]:
    """Pearson and Spearman correlation with the target; None for constant features."""
    return _corr(x, y, "pearson"), _corr(x, y, "spearman")


def mutual_information(frame: pd.DataFrame, kinds: dict[str, str], y: pd.Series, random_state: int) -> dict[str, float | None]:
    """Mutual information with the target per feature, seeded; categorical-like features are discrete.

    Each feature is scored on the rows where it is present (missing values are not imputed).
    """
    out: dict[str, float | None] = {}
    for name, kind in kinds.items():
        x = frame[name]
        mask = x.notna() & y.notna()
        if mask.sum() < 4 or x[mask].nunique() < 2:
            out[name] = None
            continue
        discrete = kind != "numerical"
        values = (pd.factorize(x[mask].astype(str), sort=True)[0] if discrete else x[mask].to_numpy(dtype=float))
        out[name] = float(mutual_info_regression(values.reshape(-1, 1), y[mask].to_numpy(dtype=float),
                                                 discrete_features=discrete, random_state=random_state)[0])
    return out


def correlation_matrix(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    """Pairwise feature correlation; constant columns give null correlations."""
    names = list(frame.columns)
    matrix = pd.DataFrame(np.nan, index=names, columns=names)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            value = _corr(frame[a], frame[b], method)
            matrix.loc[a, b] = matrix.loc[b, a] = np.nan if value is None else value
    return matrix


def high_corr_partners(matrix: pd.DataFrame, threshold: float) -> dict[str, list[str]]:
    """Partners whose absolute correlation exceeds the threshold, in column order."""
    return {a: [b for b in matrix.columns if b != a and abs(matrix.loc[a, b]) > threshold] for a in matrix.index}


def vif(frame: pd.DataFrame) -> dict[str, float | None]:
    """Variance inflation factor per numerical feature on complete rows; None for constant features.

    VIF_j = 1 / (1 - R²_j), with R²_j from regressing feature j on the others with an intercept.
    """
    complete = frame.dropna()
    names = [c for c in frame.columns if len(complete) and complete[c].nunique() > 1]
    out: dict[str, float | None] = dict.fromkeys(frame.columns)
    if len(names) < 2 or len(complete) <= len(names) + 1:
        return out
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    design = np.column_stack([np.ones(len(complete))] + [complete[c].to_numpy(dtype=float) for c in names])
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        for j, name in enumerate(names, start=1):
            value = float(variance_inflation_factor(design, j))
            out[name] = value if math.isfinite(value) else float("inf")
    return out
