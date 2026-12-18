"""Matplotlib/seaborn renderer for planned EDA charts (FR-VIS-02, FR-VIS-03).

Every figure uses the ``visual_eda.layout`` size, dpi, style and palette and is saved without timestamps,
so the same rows and ``random_state`` produce the same bytes.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ml_cycle.core.domain.charts import ChartPlan, cap, capped_categories

NO_DATES = {"png": {"Software": None}, "svg": {"Date": None}, "pdf": {"CreationDate": None, "Producer": None}}
ROLLING_POINTS = 50  # rolling_trend window: rows / 50, at least 1


def render(plan: ChartPlan, frame: pd.DataFrame, layout: dict[str, Any], correlation_method: str) -> bytes:
    """The chart as bytes in ``layout.format``."""
    return _save(lambda fig, palette: _DRAW[plan.plot_type](fig, plan, frame, palette, correlation_method), layout)


# ---------------------------------------------------------------------- evaluation diagnostics (FR-EVL-03)
DIAGNOSTICS = {  # report sub-heading -> chart slug, in the order of FR-EVL-03
    "Actual vs. Predicted": "actual-vs-predicted",
    "Residuals vs. Predicted": "residuals-vs-predicted",
    "Residual Distribution & Q-Q Plot": "residual-distribution-qq",
    "Error Boxplot by Target Decile": "error-boxplot-by-target-decile",
}


def render_diagnostic(slug: str, rows: pd.DataFrame, layout: dict[str, Any]) -> bytes:
    """One mandatory diagnostic plot of the champion's test residuals (columns of test-residuals-schema.md)."""
    return _save(lambda fig, palette: _DIAGNOSTIC[slug](fig, rows, palette), layout)


def _actual_vs_predicted(fig: Any, rows: pd.DataFrame, palette: Any) -> None:
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter(rows["y_pred"], rows["y_true"], s=12, alpha=0.6, color=palette[0])
    low = float(min(rows["y_true"].min(), rows["y_pred"].min()))
    high = float(max(rows["y_true"].max(), rows["y_pred"].max()))
    ax.plot([low, high], [low, high], color=palette[-1], linewidth=1, label="y = x")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.legend()


def _residuals_vs_predicted(fig: Any, rows: pd.DataFrame, palette: Any) -> None:
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter(rows["y_pred"], rows["residual"], s=12, alpha=0.6, color=palette[0])
    ax.axhline(0.0, color=palette[-1], linewidth=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual (actual - predicted)")


def _residual_distribution(fig: Any, rows: pd.DataFrame, palette: Any) -> None:
    from scipy import stats

    left, right = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    residual = rows["residual"].astype(float)
    sns.histplot(residual, kde=residual.nunique() > 1, ax=left, color=palette[0])
    left.set_xlabel("Residual")
    (theoretical, ordered), _ = stats.probplot(residual.to_numpy(), dist="norm")
    right.scatter(theoretical, ordered, s=10, color=palette[0])
    if residual.std() > 0:
        slope, intercept = np.polyfit(theoretical, ordered, 1)
        right.plot(theoretical, slope * np.asarray(theoretical) + intercept, color=palette[-1], linewidth=1)
    right.set_xlabel("Theoretical normal quantiles")
    right.set_ylabel("Ordered residuals")


def _error_boxplot(fig: Any, rows: pd.DataFrame, palette: Any) -> None:
    ax = fig.add_subplot(1, 1, 1)
    sns.boxplot(x=rows["target_quantile_bin"].astype(int), y=rows["abs_error"].astype(float), ax=ax, color=palette[0])
    ax.set_xlabel("Target quantile bin (Train+Val edges)")
    ax.set_ylabel("Absolute error")


_DIAGNOSTIC = {
    "actual-vs-predicted": _actual_vs_predicted,
    "residuals-vs-predicted": _residuals_vs_predicted,
    "residual-distribution-qq": _residual_distribution,
    "error-boxplot-by-target-decile": _error_boxplot,
}


def _save(draw: Any, layout: dict[str, Any]) -> bytes:
    fmt = layout.get("format", "png")
    size = (float(layout.get("width_inches", 10.0)), float(layout.get("height_inches", 6.0)))
    palette = sns.color_palette(layout.get("color_palette", "viridis"))
    with plt.rc_context({"svg.hashsalt": "ml_cycle", "figure.max_open_warning": 0}), \
            sns.axes_style(layout.get("style", "whitegrid")), sns.color_palette(palette):
        fig = plt.figure(figsize=size, dpi=float(layout.get("dpi", 300)))
        try:
            draw(fig, palette)
            fig.set_size_inches(*size)
            fig.tight_layout()
            buffer = io.BytesIO()
            fig.savefig(buffer, format=fmt, dpi=float(layout.get("dpi", 300)), metadata=NO_DATES.get(fmt))
            return buffer.getvalue()
        finally:
            plt.close(fig)


def _grid(fig: Any, n: int) -> list[Any]:
    return [fig.add_subplot(1, n, i + 1) for i in range(n)]


def _hist(fig: Any, plan: ChartPlan, frame: pd.DataFrame, palette: Any, _: str, box: bool = False) -> None:
    names = plan.roles["variables"]
    for i, name in enumerate(names):
        values = frame[name].dropna().astype(float)
        if box:
            top = fig.add_subplot(2, len(names), i + 1)
            bottom = fig.add_subplot(2, len(names), len(names) + i + 1, sharex=top)
            sns.boxplot(x=values, ax=bottom, color=palette[0])
        else:
            top = fig.add_subplot(1, len(names), i + 1)
        sns.histplot(values, kde=values.nunique() > 1, ax=top, color=palette[0])
        top.set_title(name)


def _bar_count(fig: Any, plan: ChartPlan, frame: pd.DataFrame, palette: Any, _: str) -> None:
    names = plan.roles["variables"]
    for ax, name in zip(_grid(fig, len(names)), names, strict=True):
        shown = capped_categories(frame[name])
        counts = cap(frame[name], shown).value_counts().reindex(shown, fill_value=0)
        ax.bar(range(len(shown)), counts.to_numpy(), color=palette[0])
        ax.set_xticks(range(len(shown)), shown, rotation=45, ha="right")
        ax.set_title(name)
        ax.set_ylabel("count")


def _subset(plan: ChartPlan, frame: pd.DataFrame) -> pd.DataFrame:
    return frame if plan.subsample is None else frame.iloc[plan.subsample]


@contextmanager
def _seeded(seed: int) -> Iterator[None]:
    """Seed NumPy's global generator, which seaborn's jitter draws from, and restore it afterwards."""
    state = np.random.get_state()
    np.random.seed(seed % 2**32)
    try:
        yield
    finally:
        np.random.set_state(state)


def _scatter_reg(fig: Any, plan: ChartPlan, frame: pd.DataFrame, palette: Any, _: str) -> None:
    x, y = plan.roles["x"][0], plan.roles["y"][0]
    ax = fig.add_subplot(1, 1, 1)
    data = frame[[x, y]].dropna().astype(float)
    if plan.rendering == "hexbin_regression":
        ax.hexbin(data[x], data[y], gridsize=50, cmap="viridis", mincnt=1)
        sample = _subset(plan, frame)[[x, y]].dropna().astype(float)
        slope, intercept = np.polyfit(sample[x], sample[y], 1)
        grid = np.linspace(data[x].min(), data[x].max(), 100)
        ax.plot(grid, slope * grid + intercept, color="black")
    else:
        sns.regplot(data=data, x=x, y=y, ax=ax, color=palette[0], scatter_kws={"s": 8, "alpha": 0.5},
                    seed=plan.seed)
    ax.set_xlabel(x)
    ax.set_ylabel(y)


def _boxplot_strip(fig: Any, plan: ChartPlan, frame: pd.DataFrame, palette: Any, _: str) -> None:
    x, y = plan.roles["x"][0], plan.roles["y"][0]
    order = plan.categories["x"]
    ax = fig.add_subplot(1, 1, 1)
    data = pd.DataFrame({x: cap(frame[x], order), y: frame[y].astype(float)}).dropna()
    sns.boxplot(data=data, x=x, y=y, order=order, ax=ax, color=palette[0], showfliers=False)
    strip = data if plan.subsample is None else data.loc[data.index.intersection(frame.index[plan.subsample])]
    with _seeded(plan.seed):
        sns.stripplot(data=strip, x=x, y=y, order=order, ax=ax, color="black", size=2, alpha=0.4)
    ax.tick_params(axis="x", labelrotation=45)


def _rolling_trend(fig: Any, plan: ChartPlan, frame: pd.DataFrame, palette: Any, _: str) -> None:
    x, y = plan.roles["x"][0], plan.roles["y"][0]
    ax = fig.add_subplot(1, 1, 1)
    data = frame[[x, y]].dropna().sort_values(x, kind="stable")
    window = max(1, len(data) // ROLLING_POINTS)
    ax.plot(data[x], data[y].astype(float).rolling(window, min_periods=1).mean(), color=palette[0])
    ax.set_xlabel(x)
    ax.set_ylabel(f"{y} (rolling mean, {window} rows)")


def _heatmap(fig: Any, plan: ChartPlan, frame: pd.DataFrame, palette: Any, method: str) -> None:
    names = plan.roles["variables"]
    ax = fig.add_subplot(1, 1, 1)
    corr = frame[names].astype(float).corr(method=method)
    sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="vlag", ax=ax, square=False)
    ax.set_title(f"{method} correlation")


def _faceted_scatter(fig: Any, plan: ChartPlan, frame: pd.DataFrame, palette: Any, _: str) -> None:
    x, y, hue = plan.roles["x"][0], plan.roles["y"][0], plan.roles["hue"][0]
    facets = plan.categories["hue"]
    groups = cap(frame[hue], facets)
    cols = min(4, len(facets))
    rows = int(np.ceil(len(facets) / cols))
    for i, facet in enumerate(facets):
        ax = fig.add_subplot(rows, cols, i + 1)
        part = frame.loc[groups == facet, [x, y]].dropna().astype(float)
        if plan.rendering == "hexbin_per_facet":
            ax.hexbin(part[x], part[y], gridsize=30, cmap="viridis", mincnt=1)
        else:
            ax.scatter(part[x], part[y], s=6, alpha=0.6, color=palette[i % len(palette)])
        ax.set_title(f"{hue} = {facet}", fontsize=8)
        ax.set_xlabel(x, fontsize=8)
        ax.set_ylabel(y, fontsize=8)


_DRAW = {
    "hist_kde": _hist,
    "hist_kde_box": lambda fig, plan, frame, palette, method: _hist(fig, plan, frame, palette, method, box=True),
    "bar_count": _bar_count,
    "scatter_reg": _scatter_reg,
    "boxplot_strip": _boxplot_strip,
    "rolling_trend": _rolling_trend,
    "correlation_heatmap": _heatmap,
    "faceted_scatter": _faceted_scatter,
}
