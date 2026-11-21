"""The synthetic generator follows specs/data/contracts/synthetic-dataset.md."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/fixtures/generators"))
from synthetic import make_inference_frame, make_synthetic_regression  # noqa: E402

COLUMNS = ["record_id", "event_timestamp", "entity_group_id", "sensor_temp_c", "near_event_pressure",
           "service_tier", "region_code", "post_inspection_notes", "target_yield"]


def test_columns_and_determinism() -> None:
    a, b = make_synthetic_regression(), make_synthetic_regression()
    assert list(a.columns) == COLUMNS and len(a) == 1000
    pd.testing.assert_frame_equal(a, b)
    assert not make_synthetic_regression(random_state=7).equals(a)


def test_contract_shapes() -> None:
    frame = make_synthetic_regression(n_rows=500, n_groups=10)
    assert frame["record_id"].is_unique
    assert frame["entity_group_id"].nunique() == 10
    assert pd.to_datetime(frame["event_timestamp"]).is_monotonic_increasing
    assert set(frame["service_tier"]) <= {"basic", "standard", "premium", "enterprise"}
    temps = frame["sensor_temp_c"].astype(float)
    assert temps.between(-50, 150).all() and abs(temps.mean() - 40) < 3
    y = frame["target_yield"].astype(float)
    assert y.between(0, 10000).all()
    # the ground truth carries real signal: temperature alone explains a clear share of the variance
    assert np.corrcoef(temps, y)[0, 1] > 0.5


def test_defect_switches() -> None:
    frame = make_synthetic_regression(defects={
        "missing": {"sensor_temp_c": 5}, "sentinels": {"region_code": ("N/A", 3)},
        "exact_duplicates": 2, "leak_copy": "leaky_copy", "extra_column": "extra_col",
    })
    assert (frame["sensor_temp_c"] == "").sum() == 50
    assert (frame["region_code"] == "N/A").sum() == 3
    assert len(frame) == 1002 and frame.duplicated().sum() == 2
    assert (frame["leaky_copy"] == frame["target_yield"]).all()
    assert (frame["extra_col"] == "constant").all()


def test_inference_drift() -> None:
    base, drifted = make_inference_frame(), make_inference_frame(drift={"sensor_temp_c": 2.0})
    assert "target_yield" not in base.columns
    assert drifted["sensor_temp_c"].mean() - base["sensor_temp_c"].mean() > 20
