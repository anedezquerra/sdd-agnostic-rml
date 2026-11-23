"""Unit tests for the EDA analytics and chart planning (FR-EDA-01…04, FR-VIS-02, FR-VIS-03)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_cycle.core.domain import eda
from ml_cycle.core.domain.charts import capped_categories, declared_charts, slugify
from ml_cycle.core.domain.features import outlier_bounds

OUTLIERS = {
    "methods": {
        "modified_z_score": {"enabled": True, "threshold": 3.5, "weight": 0.40},
        "mean_std_z_score": {"enabled": True, "std_multiplier": 3.0, "weight": 0.25},
        "tail_percentile": {"enabled": True, "lower_percentile": 1.5, "upper_percentile": 97.0, "weight": 0.35},
    },
    "combined_score_cutoff": 0.60,
}


@pytest.mark.parametrize("pct, expected", [(0.0, "keep_variable"), (5.0, "keep_variable"), (5.0001, "analyze_imputation"),
                                           (40.0, "analyze_imputation"), (40.0001, "drop_variable"), (100.0, "drop_variable")])
def test_missingness_triage_boundaries(pct: float, expected: str) -> None:
    assert eda.missingness_recommendation(pct, {"keep_max_pct": 5.0, "impute_max_pct": 40.0}) == expected


def test_composite_score_is_the_weighted_sum_and_missing_values_score_nan() -> None:
    x = np.concatenate([50 + 5 * np.random.default_rng(0).standard_normal(500), [75.0, np.nan]])
    scores = eda.composite_scores(x, OUTLIERS)
    flags = eda.method_indicators(x, OUTLIERS)
    expected = sum(OUTLIERS["methods"][m]["weight"] * f for m, f in flags.items())
    assert np.allclose(scores[:-1], expected[:-1]) and np.isnan(scores[-1])
    assert scores[-2] == pytest.approx(1.0)


def test_zero_scale_methods_flag_nothing() -> None:
    x = np.full(100, 40.0)
    assert not eda.composite_outliers(x, OUTLIERS).any()


def test_weights_summing_to_the_cutoff_are_flagged_despite_rounding() -> None:
    cfg = {"methods": {k: dict(v) for k, v in OUTLIERS["methods"].items()}, "combined_score_cutoff": 0.60}
    cfg["methods"]["modified_z_score"]["enabled"] = False
    x = np.concatenate([np.zeros(200), [1e6]])  # MAD = 0; σ and the tail flag the extreme value: 0.25 + 0.35
    assert eda.composite_outliers(x, cfg)[-1]


def test_composite_flags_agree_with_the_winsorizer_bounds() -> None:
    x = np.concatenate([50 + 5 * np.random.default_rng(1).standard_normal(1000), [90.0, 10.0, 70.0]])
    low, high = outlier_bounds(x, OUTLIERS)
    assert ((x < low) | (x > high)).tolist() == eda.composite_outliers(x, OUTLIERS).tolist()


def test_quantile_bins_collapse_on_ties() -> None:
    y = np.concatenate([np.zeros(25), np.arange(1, 76, dtype=float)])
    bins = eda.quantile_bins(y, 10)
    assert [b["bin"] for b in bins if b["share_pct"] < 3.0] == [1, 2]
    assert sum(b["share_pct"] for b in bins) == pytest.approx(100.0)


@pytest.mark.parametrize("shift, expected", [(1.0, "log1p"), (0.0, "yeo-johnson")])
def test_skewed_target_gets_a_transform_recommendation(shift: float, expected: str) -> None:
    y = pd.Series(np.random.default_rng(0).exponential(1.0, 2000) ** 2 + shift)
    if shift == 0.0:
        y.iloc[0] = 0.0
    diag = eda.target_diagnostics(y, {}, "none")
    assert diag.skewness > 1.0 and diag.recommendation == expected and diag.normality_test == "Shapiro-Wilk"
    assert eda.target_diagnostics(y, {}, "yeo-johnson").recommendation is None


def test_constant_features_have_null_correlations_and_vif() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal(300)
    frame = pd.DataFrame({"a": a, "copy": a + 0.01 * rng.standard_normal(300), "const": 1.0, "b": rng.standard_normal(300)})
    assert eda.target_correlations(frame["const"], frame["a"]) == (None, None)
    partners = eda.high_corr_partners(eda.correlation_matrix(frame, "spearman"), 0.9)
    assert partners["a"] == ["copy"] and partners["const"] == [] and partners["b"] == []
    vifs = eda.vif(frame)
    assert vifs["const"] is None and vifs["a"] > 10 and vifs["b"] < 2


def test_slugs_are_sanitized_truncated_and_disambiguated() -> None:
    assert slugify("hist_kde", ["Temp (°C)/raw"]) == "hist_kde-temp___c__raw"
    assert slugify("hist_kde", ["../../escape"]) == "hist_kde-______escape"
    assert len(slugify("hist_kde", ["x" * 200])) == 100
    charts = declared_charts({"combinations": {"univariate": [{"variables": ["a"], "plot_type": "hist_kde"},
                                                              {"variables": ["A"], "plot_type": "hist_kde"}]}})
    assert [c.slug for c in charts] == ["hist_kde-a", "hist_kde-a-2"]


def test_category_axes_keep_the_twelve_most_frequent() -> None:
    series = pd.Series([f"c{i:02d}" for i in range(30) for _ in range(30 - i)])
    shown = capped_categories(series)
    assert shown == [f"c{i:02d}" for i in range(12)] + ["other"]
    assert capped_categories(pd.Series(["a", "b"])) == ["a", "b"]
