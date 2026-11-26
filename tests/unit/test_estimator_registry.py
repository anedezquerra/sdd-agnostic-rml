"""Registry estimators CatBoostRegressor and NGBRegressor (FR-CFG-05): candidate, seed, determinism, stacking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone, is_regressor
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from ml_cycle.core.domain.estimators import ModelFactory, load_registry, make_estimator
from ml_cycle.shared.config.loader import GENERATED, estimator_parameters

ROOT = Path(__file__).resolve().parents[2]
ADDED = ("CatBoostRegressor", "NGBRegressor")
FAST = {"CatBoostRegressor": {"iterations": 60, "depth": 4}, "NGBRegressor": {"n_estimators": 60}}


@pytest.fixture(scope="module")
def registry() -> dict[str, dict[str, str]]:
    return load_registry(ROOT)


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 5))
    y = 2.0 * X[:, 0] + np.sin(X[:, 1]) + 0.5 * X[:, 2] * X[:, 3] + rng.normal(scale=0.3, size=240)
    X[::11, 4] = np.nan  # both estimators handle missing values natively
    return X, y, rng.uniform(0.5, 1.5, size=240)


def test_generated_registry_matches_the_spec() -> None:
    spec = (ROOT / "specs/behavior/matrices/estimator-registry.csv").read_bytes()
    assert (GENERATED / "specs/behavior/matrices/estimator-registry.csv").read_bytes() == spec


@pytest.mark.parametrize("name", ADDED)
def test_registry_entries(registry: dict[str, dict[str, str]], name: str) -> None:
    entry = registry[name]
    assert entry["allowed_roles"].split("|") == ["candidate"]
    assert entry["sample_weight"] == "true" and entry["native_missing"] == "true"
    assert entry["seed_param"] == {"CatBoostRegressor": "random_seed", "NGBRegressor": "random_state"}[name]


@pytest.mark.parametrize("name", ADDED)
def test_seed_and_determinism_settings_are_injected(registry: dict[str, dict[str, str]], name: str) -> None:
    est = make_estimator(registry, name, FAST[name], 42)
    params = est.get_params()
    assert is_regressor(est)
    assert params[registry[name]["seed_param"]] == 42
    if name == "CatBoostRegressor":
        assert params["task_type"] == "CPU" and params["thread_count"] == 1
        assert params["verbose"] == 0 and params["allow_writing_files"] is False
    else:
        assert params["verbose"] is False


def test_catboost_settings_can_be_overridden_by_params(registry: dict[str, dict[str, str]]) -> None:
    assert make_estimator(registry, "CatBoostRegressor", {"thread_count": 4}, 42).get_params()["thread_count"] == 4


@pytest.mark.parametrize("name", ADDED)
def test_trains_as_a_candidate_and_is_reproducible(registry: dict[str, dict[str, str]], data: tuple, name: str,
                                                   tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    X, y, w = data
    monkeypatch.chdir(tmp_path)

    def fitted(seed: int) -> np.ndarray:
        return make_estimator(registry, name, FAST[name], seed).fit(X, y, sample_weight=w).predict(X)

    first, again, other = fitted(42), fitted(42), fitted(7)
    assert first.shape == (len(y),) and np.isfinite(first).all()  # point predictions, not distributions
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    folds = KFold(5, shuffle=True, random_state=42)
    oof = [cross_val_predict(make_estimator(registry, name, FAST[name], 42), X, y, cv=folds) for _ in range(2)]
    assert np.array_equal(*oof)
    assert not any(tmp_path.iterdir()), list(tmp_path.iterdir())  # no catboost_info/ in the working directory


@pytest.mark.parametrize("name", ADDED)
def test_works_inside_stacking_and_voting_ensembles(registry: dict[str, dict[str, str]], data: tuple,
                                                    name: str) -> None:
    X, y, _ = data
    X = np.nan_to_num(X)  # Ridge, the other base estimator, needs complete rows
    cfg = {"modeling": {
        "baseline": {"name": "baseline_ridge", "estimator": "Ridge", "params": {}},
        "candidates": [
            {"name": "ridge", "type": "single", "estimator": "Ridge", "params": {"alpha": 1.0}},
            {"name": "added", "type": "single", "estimator": name, "params": FAST[name]},
            {"name": "stack", "type": "stacking", "base_estimators": ["ridge", "added"],
             "meta_estimator": {"estimator": "RidgeCV", "params": {}}},
            {"name": "vote", "type": "voting", "base_estimators": ["ridge", "added"]},
        ]}}
    factory = ModelFactory(cfg, registry, 42)
    stack = factory.build("stack")
    assert isinstance(stack, StackingRegressor) and isinstance(factory.build("vote"), VotingRegressor)
    first = stack.fit(X, y).predict(X)
    assert np.array_equal(first, clone(factory.build("stack")).fit(X, y).predict(X))
    assert np.isfinite(factory.build("vote").fit(X, y).predict(X)).all()
    assert factory.libraries("stack") == sorted({"scikit-learn", registry[name]["library"]})


@pytest.mark.parametrize(("name", "param"), [("CatBoostRegressor", "depth"), ("CatBoostRegressor", "l2_leaf_reg"),
                                             ("NGBRegressor", "learning_rate"), ("NGBRegressor", "minibatch_frac")])
def test_tunable_parameters_are_known_to_the_param_check(registry: dict[str, dict[str, str]], name: str,
                                                         param: str) -> None:
    """E-CFG-013 accepts real constructor parameters: CatBoost's get_params() only lists parameters that were set."""
    import importlib

    module, _, cls = registry[name]["import_path"].rpartition(".")
    valid = estimator_parameters(getattr(importlib.import_module(module), cls))
    assert param in valid and "not_a_parameter" not in valid
