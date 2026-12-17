"""The synthetic generator follows specs/data/contracts/synthetic-dataset.md."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from synthetic import (
    classification_probabilities,
    make_inference_frame,
    make_synthetic_classification,
    make_synthetic_regression,
)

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


def test_classification_frame_is_deterministic_and_shares_the_features() -> None:
    frame = make_synthetic_classification()
    pd.testing.assert_frame_equal(frame, make_synthetic_classification())
    assert list(frame.columns) == [*COLUMNS[:-1], "inspection_result", "quality_grade"]
    regression = make_synthetic_regression()
    for column in COLUMNS[:-1]:
        assert (frame[column] == regression[column]).all()


def test_classification_labels_follow_the_ground_truth() -> None:
    for seed in (42, 7, 1):
        frame = make_synthetic_classification(random_state=seed)
        fail, grades = classification_probabilities(
            make_synthetic_regression(random_state=seed)["target_yield"].to_numpy(dtype=float))
        np.testing.assert_allclose(grades.sum(axis=1), 1.0)
        assert set(frame["inspection_result"]) == {"pass", "fail"}
        assert 0.18 < (frame["inspection_result"] == "fail").mean() < 0.32
        shares = frame["quality_grade"].value_counts(normalize=True)
        assert set(shares.index) == {"A", "B", "C"} and shares.min() > 0.15
        # strong but imperfect signal: a score of 1.0 in a later test means leakage, not skill
        assert 0.85 < roc_auc_score(frame["inspection_result"] == "fail", fail) < 0.96
