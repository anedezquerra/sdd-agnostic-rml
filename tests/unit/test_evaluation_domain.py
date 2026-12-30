"""Unit tests for the evaluation arithmetic and safe bundle loading (FR-EVL-01, FR-EVL-03, SEC-01, SEC-10)."""

from __future__ import annotations

import hashlib
import io
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from ml_cycle.adapters.outbound import bundles
from ml_cycle.adapters.outbound.plugins import register_source
from ml_cycle.core.domain import evaluation as ev
from ml_cycle.core.domain.metrics import Score, builtin_score
from ml_cycle.shared.errors import PipelineError


def _score(metric: str, y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None) -> Score:
    return builtin_score(metric, y, yhat, w, n_features=2)


def test_bootstrap_is_seeded_and_brackets_the_point_estimate() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(10, 2, 200)
    yhat = y + rng.normal(0, 1, 200)
    first = ev.bootstrap_intervals(["rmse", "mae", "r2"], y, yhat, None, _score, 500, 0.95, 42)
    again = ev.bootstrap_intervals(["rmse", "mae", "r2"], y, yhat, None, _score, 500, 0.95, 42)
    assert first == again
    for metric, interval in first.items():
        assert interval is not None and interval.lower <= _score(metric, y, yhat, None).value <= interval.upper
        assert interval.resamples == 500 and interval.skipped == 0


def test_bootstrap_skips_resamples_where_the_metric_is_undefined() -> None:
    y = np.array([1.0] * 5 + [2.0])
    found = ev.bootstrap_intervals(["r2"], y, y + 0.1, None, _score, 200, 0.9, 0)["r2"]
    assert found is not None and found.skipped > 0 and found.resamples + found.skipped == 200


@pytest.mark.parametrize("test, selection, greater, expected", [
    (13.0, 10.0, False, 30.0), (7.0, 10.0, False, -30.0), (0.7, 0.8, True, 12.5), (1.0, 0.0, False, None),
    (float("nan"), 1.0, False, None)])
def test_degradation_is_relative_to_the_selection_score(test: float, selection: float, greater: bool,
                                                       expected: float | None) -> None:
    found = ev.degradation_pct(test, selection, greater)
    assert found == pytest.approx(expected) if expected is not None else found is None


def test_bins_use_train_val_edges_and_clip_outside_values() -> None:
    edges = ev.target_bin_edges(np.arange(1, 101, dtype=float), 10)
    bins = ev.assign_bins(np.array([-5.0, 1.0, 50.0, 100.0, 500.0]), edges)
    assert bins.dtype == np.int16 and bins.tolist() == [1, 1, 5, 10, 10]


def test_residual_columns_follow_the_contract() -> None:
    y, yhat = np.array([2.0, 0.0, -4.0]), np.array([1.0, 1.0, -2.0])
    cols = ev.residual_columns(y, yhat)
    assert cols["residual"].tolist() == [1.0, -1.0, -2.0] and cols["abs_error"].tolist() == [1.0, 1.0, 2.0]
    assert cols["pct_error"][0] == 50.0 and np.isnan(cols["pct_error"][1]) and cols["pct_error"][2] == 50.0
    assert ev.outside_range(np.array([0.5, 1.0, 3.0]), {"min": 1.0, "max": 2.0}).tolist() == [True, False, True]


def test_permutation_importance_ranks_the_column_the_model_uses() -> None:
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"used": rng.normal(size=300), "ignored": rng.normal(size=300)})
    y = 3 * X["used"].to_numpy()

    def predict(frame: pd.DataFrame) -> np.ndarray:
        return 3 * frame["used"].to_numpy()

    def rmse(yt: np.ndarray, yp: np.ndarray, w: np.ndarray | None) -> Score:
        return builtin_score("rmse", yt, yp, w)

    ranked = ev.permutation_importance(predict, X, y, None, rmse, False, 0)
    assert [i.column for i in ranked] == ["used", "ignored"]
    assert ranked[0].mean > 1.0 and ranked[1].mean == 0.0
    assert ranked == ev.permutation_importance(predict, X, y, None, rmse, False, 0)


# ---------------------------------------------------------------- bundle loading
PLUGIN = "class Doubler:\n    def __init__(self):\n        self.factor = 2\n"


def _write(tmp_path, bundle, *, sidecar: str | None = None):
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    data = buffer.getvalue()
    path = tmp_path / "run-model.pkl"
    path.write_bytes(data)
    path.with_name(path.name + ".sha256").write_text((sidecar or hashlib.sha256(data).hexdigest()) + "\n")
    return path


def _plugin_bundle(source: str = PLUGIN) -> dict:
    sha = hashlib.sha256(PLUGIN.encode()).hexdigest()
    name = register_source(PLUGIN, "plugins.py")
    instance = sys.modules[name].Doubler()
    return {"schema_version": "1.1", "pipeline": instance, "input_schema": [], "metadata": {},
            "plugins": [{"module_name": name, "filename": "plugins.py", "sha256": sha, "source": source}]}


def test_a_tampered_bundle_is_never_unpickled(tmp_path, monkeypatch) -> None:
    path = _write(tmp_path, {"schema_version": "1.1"}, sidecar="0" * 64)
    calls = []
    monkeypatch.setattr(bundles, "unpickle", lambda *a, **k: calls.append(1))
    with pytest.raises(PipelineError) as raised:
        bundles.load_bundle(path)
    assert raised.value.code == "E-SEC-002" and calls == []


def test_a_missing_sidecar_is_fatal(tmp_path) -> None:
    path = _write(tmp_path, {"schema_version": "1.1"})
    path.with_name(path.name + ".sha256").unlink()
    with pytest.raises(PipelineError) as raised:
        bundles.load_bundle(path)
    assert raised.value.code == "E-PRD-001"


@pytest.mark.parametrize("version, ok", [("1.0", True), ("1.1", True), ("1.2", True), ("1.3", False), ("2.0", False), ("x", False)])
def test_bundle_versions_follow_adr_008(tmp_path, version: str, ok: bool) -> None:
    path = _write(tmp_path, {"schema_version": version, "plugins": []})
    if ok:
        assert bundles.load_bundle(path)[0]["schema_version"] == version
    else:
        with pytest.raises(PipelineError) as raised:
            bundles.load_bundle(path)
        assert raised.value.code == "E-PRD-006"


def test_embedded_plugins_resolve_without_the_project_module(tmp_path) -> None:
    bundle = _plugin_bundle()
    path = _write(tmp_path, bundle)
    del sys.modules[bundle["plugins"][0]["module_name"]]  # a fresh process: the plugin was never imported
    loaded, _ = bundles.load_bundle(path)
    assert loaded["pipeline"].factor == 2 and type(loaded["pipeline"]).__module__ == bundle["plugins"][0]["module_name"]


def test_edited_embedded_plugin_code_is_never_executed(tmp_path) -> None:
    bundle = _plugin_bundle(PLUGIN + "raise SystemExit('executed')\n")
    path = _write(tmp_path, bundle)
    del sys.modules[bundle["plugins"][0]["module_name"]]
    with pytest.raises(PipelineError) as raised:
        bundles.load_bundle(path)
    assert raised.value.code == "E-SEC-002"
