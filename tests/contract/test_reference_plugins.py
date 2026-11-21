"""The reference plugins satisfy their contracts.

specs/data/contracts/feature-plugin.md and specs/data/contracts/custom-metric-plugin.md.
"""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path
from types import ModuleType

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[2]
PLUGINS = ROOT / "tests/fixtures/valid/plugins"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, PLUGINS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    train = pd.DataFrame({
        "sensor_temp_c": rng.normal(40, 15, 200),
        "service_tier": rng.choice(["basic", "standard", "premium", "enterprise"], 200),
    })
    other = pd.DataFrame({"sensor_temp_c": [10.0, 50.0, 70.0], "service_tier": ["basic", "platinum", "premium"]})
    return train, other


def test_group_deviation_follows_the_feature_plugin_contract(data) -> None:
    train, other = data
    plugin_cls = _load("feature_transformers").GroupDeviation
    plugin = plugin_cls(min_count=5)
    assert clone(plugin).get_params() == {"min_count": 5}

    before = train.copy()
    plugin.fit(train)
    pd.testing.assert_frame_equal(train, before)  # X is not mutated

    out = plugin.transform(other)
    assert list(out.columns) == ["deviation"] and len(out) == len(other)
    assert out["deviation"].dtype.kind == "f"
    basic_mean = train.loc[train["service_tier"] == "basic", "sensor_temp_c"].mean()
    assert out.iloc[0, 0] == pytest.approx(10.0 - basic_mean)  # learned from training rows
    assert out.iloc[1, 0] == pytest.approx(50.0 - train["sensor_temp_c"].mean())  # unseen group

    pd.testing.assert_frame_equal(plugin.transform(other), out)  # deterministic
    buffer = io.BytesIO()
    joblib.dump(plugin, buffer)
    buffer.seek(0)
    pd.testing.assert_frame_equal(joblib.load(buffer).transform(other), out)  # serializable


def test_custom_metric_matches_its_definition() -> None:
    metric = _load("custom_metrics").asymmetric_underprediction_penalty
    y_true = np.array([3.0, 0.0, 2.0, 7.0, 4.0])
    y_pred = np.array([2.5, 0.5, 2.0, 8.0, 3.0])
    # residuals 0.5 (under), -0.5 (over), 0, -1 (over), 1 (under) -> (2.5*0.5 + 0.5 + 0 + 1 + 2.5*1) / 5
    assert metric(y_true, y_pred, under_weight=2.5, over_weight=1.0) == pytest.approx(1.05)
    assert isinstance(metric(y_true, y_pred), float)
