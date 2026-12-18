"""Charts are reproducible: the same rows and seed give the same bytes (FR-VIS-02, NFR-REPRO)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_cycle.adapters.outbound.charts import render
from ml_cycle.core.domain.charts import load_matrix, plan_charts
from ml_cycle.shared.config.loader import GENERATED

KINDS = {"x": "numerical", "y": "numerical", "region": "categorical"}
LAYOUT = {"format": "png", "dpi": 60, "width_inches": 4, "height_inches": 3, "style": "whitegrid",
          "color_palette": "viridis", "max_plot_rows": 1000}


def _chart(plot_type: str, x: str, seed: int, layout: dict[str, Any]) -> bytes:
    rng = np.random.default_rng(0)
    value = rng.normal(size=200)
    frame = pd.DataFrame({"x": value, "y": value + rng.normal(size=200), "region": rng.choice(list("ABC"), 200)})
    cfg = {"visual_eda": {"layout": layout, "combinations": {"bivariate": [{"plot_type": plot_type, "x": x, "y": "y"}]}}}
    (plan,) = plan_charts(frame, KINDS, cfg, load_matrix(GENERATED), seed)
    assert plan.skip_code is None, plan.skip_reason
    return render(plan, frame, layout, "pearson")


@pytest.mark.parametrize(("plot_type", "x"), [("scatter_reg", "x"), ("boxplot_strip", "region")])
def test_random_chart_layers_follow_the_seed(plot_type: str, x: str) -> None:
    first = _chart(plot_type, x, 42, LAYOUT)
    assert _chart(plot_type, x, 42, LAYOUT) == first
    assert _chart(plot_type, x, 7, LAYOUT) != first


def test_rendering_leaves_the_global_random_state_alone() -> None:
    np.random.seed(5)
    expected = np.random.random(3)
    np.random.seed(5)
    _chart("boxplot_strip", "region", 42, LAYOUT)
    assert np.random.random(3).tolist() == expected.tolist()
