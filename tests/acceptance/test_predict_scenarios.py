"""Scenarios that exercise the predict stage: batch inference with a persisted bundle (spec §8.3)."""

from __future__ import annotations

import re
from pathlib import Path

from pytest_bdd import scenario

FEATURES = Path(__file__).resolve().parents[2] / "specs/behavior/features"

PREDICT_SCENARIOS: dict[str, list[str]] = {
    "prediction.feature": [
        "Every input row receives one prediction in order",
        "Predictions match the training pipeline",
        "Inference uses the training-time sentinel rules",
        "A target column in the inference data is ignored",
        "Missing required columns are fatal",
        "Unknown columns follow prediction.unknown_columns",
        "Out-of-range values never drop inference rows",
        "A missing bundle or sidecar is fatal",
        "A tampered bundle is never unpickled",
        "Inference runs have their own manifest",
        "Drifted features are flagged with their PSI",
        "Unseen categories are counted, not fatal",
        "Extrapolated predictions are reported",
        "Non-finite predictions are fatal",
        "Empty inference input is fatal",
        "Library version differences are reported",
        "Bundles from an incompatible schema version are refused",
    ],
    "feature-engineering.feature": [
        "Unseen groups fall back to the overall training mean",
        "Bundles carry their plugin code",
        "Derived features appear in EDA, reports, HITL and drift checks",
    ],
    "security.feature": [
        "SEC-01 tampered bundles are never unpickled",
        "SEC-10 edited embedded plugin code is never executed",
    ],
}


def _bind(feature: str, name: str) -> None:
    def test() -> None:
        pass

    slug = re.sub(r"\W+", "_", f"{feature.removesuffix('.feature')}__{name}").strip("_").lower()
    test.__name__ = f"test_{slug}"
    globals()[test.__name__] = scenario(str(FEATURES / feature), name)(test)


for _feature, _names in PREDICT_SCENARIOS.items():
    for _name in _names:
        _bind(_feature, _name)
