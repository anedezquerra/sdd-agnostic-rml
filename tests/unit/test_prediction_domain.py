"""Unit tests for inference drift and row handling (FR-PRD-02…04), with a stub bundle pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_cycle.core.domain.profiles import population_stability, training_profile
from ml_cycle.core.use_cases import predict
from ml_cycle.shared.errors import Notices, PipelineError


def test_psi_is_near_zero_for_the_training_distribution_and_large_after_a_shift() -> None:
    rng = np.random.default_rng(0)
    training = pd.Series(rng.normal(40, 15, 5000))
    profile = training_profile(training, "numerical")
    assert population_stability(pd.Series(rng.normal(40, 15, 5000)), profile) < 0.02
    assert population_stability(pd.Series(rng.normal(70, 15, 5000)), profile) > 1.0


def test_categorical_psi_has_a_bin_for_unseen_values() -> None:
    profile = training_profile(pd.Series(["a"] * 50 + ["b"] * 50), "categorical")
    assert population_stability(pd.Series(["a"] * 50 + ["b"] * 50), profile) == pytest.approx(0.0)
    assert population_stability(pd.Series(["a"] * 50 + ["z"] * 50), profile) > 1.0
    assert population_stability(pd.Series([None, None], dtype=object), profile) is None


def test_versions_differ_on_major_or_minor_only() -> None:
    bundle = {"scikit-learn": "1.5.2", "lightgbm": "4.3.0"}
    assert predict.compare_versions(bundle, {"scikit-learn": "1.5.9", "lightgbm": "4.3.1"}) == []
    assert predict.compare_versions(bundle, {"scikit-learn": "1.6.0", "lightgbm": None}) == ["scikit-learn", "lightgbm"]


class _Sum:
    """Stub pipeline: a prediction is the sum of the numerical inputs (NaN counts as 0)."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[["x"]].fillna(0).sum(axis=1).to_numpy() + 100.0


def _bundle(action: str = "drop_row") -> dict:
    cfg = {
        "ingestion": {"missing_sentinels": [-999, "NA"], "timezone": "UTC"},
        "variables": [
            {"name": "id", "type": "id", "dependency": "metadata", "acquisition_time": "long_before_target"},
            {"name": "x", "type": "numerical", "dependency": "independent", "acquisition_time": "near_target",
             "min_value": 0.0, "max_value": 10.0, "out_of_range_action": action},
            {"name": "c", "type": "categorical", "dependency": "independent", "acquisition_time": "long_before_target"},
            {"name": "y", "type": "numerical", "dependency": "dependent", "acquisition_time": "after_target"},
        ],
    }
    schema = [
        {"name": "x", "declared_type": "numerical", "min_value": 0.0, "max_value": 10.0, "out_of_range_action": action,
         "categories": None, "acquisition_time": "near_target",
         "training_profile": training_profile(pd.Series(np.linspace(0, 10, 100)), "numerical")},
        {"name": "c", "declared_type": "categorical", "min_value": None, "max_value": None, "out_of_range_action": None,
         "categories": ["a", "b"], "acquisition_time": "long_before_target",
         "training_profile": training_profile(pd.Series(["a", "b"] * 50), "categorical")},
    ]
    meta = {"run_id": "2026-01-01-000000", "model_name": "stub", "target": "y", "config_snapshot": cfg,
            "target_range": {"min": 100.0, "max": 110.0}, "library_versions": {"scikit-learn": "1.5.0"}}
    return {"pipeline": _Sum(), "input_schema": schema, "metadata": meta}


def _raw(**columns: list) -> pd.DataFrame:
    base = {"id": ["r1", "r2", "r3", "r4"], "x": ["1", "-999", "50", "2"], "c": ["a", "b", "z", "a"]}
    base.update(columns)
    return pd.DataFrame({k: v for k, v in base.items() if v is not None})


def test_rows_are_kept_and_audited() -> None:
    notices = Notices()
    result = predict.Predictor(_bundle(), {}, notices).run(_raw(), {"scikit-learn": "1.5.3"})
    frame, audit = result.predictions, result.audit
    assert frame["row_index"].tolist() == [0, 1, 2, 3] and frame["id"].tolist() == ["r1", "r2", "r3", "r4"]
    assert frame["prediction"].tolist() == [101.0, 100.0, 100.0, 102.0]  # drop_row acts as coerce_to_nan
    assert frame["had_out_of_range"].tolist() == [False, False, True, False]
    assert audit["out_of_range"] == {"x": {"count": 1, "action": "coerce_to_nan"}}
    assert audit["missing_values"] == {"x": 1} and audit["unseen_categories"] == {"c": 1}
    assert audit["rows_in"] == audit["rows_scored"] == 4 and audit["extrapolation_share"] == 0.0
    assert audit["leakage_audit"] == [{"variable": "x", "acquisition_time": "near_target", "code": "W-LEAK-001"}]
    assert {"W-PRD-003", "W-PRD-005"} <= set(notices.codes()) and "W-PRD-006" not in notices.codes()


def test_clip_to_bounds_and_extrapolation() -> None:
    notices = Notices()
    result = predict.Predictor(_bundle("clip_to_bounds"), {}, notices).run(_raw(), {"scikit-learn": "1.6.0"})
    assert result.predictions["prediction"].tolist()[2] == 110.0
    assert {"W-PRD-006"} <= set(notices.codes())
    assert result.audit["versions"] == {"bundle": {"scikit-learn": "1.5.0"}, "runtime": {"scikit-learn": "1.6.0"}}


@pytest.mark.parametrize("raw, policy, code", [
    (_raw(x=None), "ignore", "E-PRD-002"),
    (_raw(extra=["1", "2", "3", "4"]), "fail", "E-PRD-003"),
    (_raw().iloc[:0], "ignore", "E-PRD-005"),
])
def test_column_and_row_errors(raw: pd.DataFrame, policy: str, code: str) -> None:
    with pytest.raises(PipelineError) as raised:
        predict.Predictor(_bundle(), {"unknown_columns": policy}, Notices()).run(raw, {})
    assert raised.value.code == code


def test_target_and_unknown_columns_are_ignored_with_warnings() -> None:
    notices = Notices()
    result = predict.Predictor(_bundle(), {}, notices).run(_raw(y=["1"] * 4, extra=["e"] * 4), {})
    assert result.audit["ignored_columns"] == ["extra", "y"]
    assert {"W-PRD-001", "W-PRD-002"} <= set(notices.codes())


def test_non_finite_predictions_name_their_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(predict, "score_rows", lambda pipeline, X: np.array([1.0, np.inf, 2.0, np.nan]))
    with pytest.raises(PipelineError) as raised:
        predict.Predictor(_bundle(), {}, Notices()).run(_raw(), {})
    assert raised.value.code == "E-PRD-004" and "row_index [1, 3]" in raised.value.findings[0].message
