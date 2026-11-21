"""Pure train-stage rules: promotion (rubric worked examples), ranking, derived operations, outlier bounds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_cycle.core.domain.features import DerivedFeatures, outlier_bounds
from ml_cycle.core.domain.selection import Ranked, promote, rank


@pytest.mark.parametrize(("greater", "base", "cand", "lift", "promoted"), [
    (False, 10.00, 9.70, 3.00, True),
    (False, 10.00, 9.80, 2.00, True),  # inclusive threshold despite float rounding
    (False, 10.00, 9.90, 1.00, False),
    (False, 10.00, 10.50, -5.00, False),
    (True, 0.50, 0.52, 4.00, True),
    (True, 0.50, 0.505, 1.00, False),
    (True, -0.20, -0.19, 5.00, True),
    (True, 0.00, 0.01, None, True),  # undefined lift: strictly better wins
])
def test_rubric_worked_examples(greater: bool, base: float, cand: float, lift: float | None, promoted: bool) -> None:
    decision = promote(base, cand, greater, 2.0)
    assert decision.promoted is promoted
    assert decision.lift_pct is None if lift is None else decision.lift_pct == pytest.approx(lift)


def test_ties_use_tie_breaker_then_declaration_order() -> None:
    a, b = Ranked("a", 9.5, 7.0, 0), Ranked("b", 9.5000001, 6.5, 1)
    assert [r.name for r in rank([a, b], False, False)] == ["b", "a"]
    assert [r.name for r in rank([b, Ranked("a", 9.5, 6.5, 0)], False, False)] == ["a", "b"]


def _derive(spec: dict, train: pd.DataFrame) -> DerivedFeatures:
    return DerivedFeatures([spec]).fit(train)


def test_stateless_operations_and_invalid_counts() -> None:
    frame = pd.DataFrame({"x": [2.0, 2.0, -1.0, np.nan], "z": [3.0, 0.0, 1.0, 1.0]})
    ratio = _derive({"name": "r", "operation": "ratio", "inputs": ["x", "z"]}, frame).compute(frame)
    assert ratio.frame["r"].tolist()[0] == pytest.approx(2 / 3) and np.isnan(ratio.frame["r"].iloc[1])
    assert ratio.invalid == {"r": 1}
    logged = _derive({"name": "l", "operation": "log1p", "inputs": ["x"]}, frame).compute(frame)
    assert logged.invalid == {"l": 1} and np.isnan(logged.frame["l"].iloc[2])
    product = _derive({"name": "p", "operation": "product", "inputs": ["x", "z"]}, frame).compute(frame)
    assert product.frame["p"].iloc[0] == 6.0 and np.isnan(product.frame["p"].iloc[3])


def test_stateful_operations_learn_from_fit_rows_only() -> None:
    train = pd.DataFrame({"v": [1.0, 2.0, 3.0, 10.0], "g": ["a", "a", "b", "b"]})
    other = pd.DataFrame({"v": [100.0, 100.0], "g": ["a", "unseen"]})
    means = _derive({"name": "m", "operation": "group_mean", "inputs": ["v", "g"], "params": {}}, train)
    assert means.compute(other).frame["m"].tolist() == [1.5, 4.0]  # unseen group -> overall training mean
    counts = _derive({"name": "c", "operation": "group_count", "inputs": ["g"]}, train)
    assert counts.compute(other).frame["c"].tolist() == [2.0, 0.0]
    binned = _derive({"name": "b", "operation": "bin", "inputs": ["v"], "params": {"n_bins": 2}}, train)
    assert binned.compute(other).frame["b"].tolist() == [1.0, 1.0]  # beyond the learned range -> last bin


def test_outlier_bounds_follow_the_composite_score() -> None:
    x = np.concatenate([np.linspace(-1, 1, 99), [50.0]])
    cfg = {"combined_score_cutoff": 0.6, "methods": {
        "modified_z_score": {"enabled": True, "threshold": 3.5, "weight": 0.4},
        "mean_std_z_score": {"enabled": True, "std_multiplier": 3.0, "weight": 0.25},
        "tail_percentile": {"enabled": True, "lower_percentile": 1.5, "upper_percentile": 97.0, "weight": 0.35}}}
    lower, upper = outlier_bounds(x, cfg)
    assert lower < -1 and upper < 50.0  # the extreme value is flagged, the bulk is not
    cfg["combined_score_cutoff"] = 1.01
    assert outlier_bounds(x, cfg) == (float("-inf"), float("inf"))
