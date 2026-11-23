"""Scenarios that exercise the eda stage (engine 0.3), and those that continue an eda run with train.

Scenarios that also need evaluate or predict (stage "all") are bound when those land.
"""

from __future__ import annotations

import re
from pathlib import Path

from pytest_bdd import scenario

FEATURES = Path(__file__).resolve().parents[2] / "specs/behavior/features"

EDA_SCENARIOS: dict[str, list[str]] = {
    "eda-analysis.feature": [
        "Missingness triage at and around the thresholds",
        "Composite outlier score combines enabled methods by weight",
        "Constant features never produce outliers",
        "Winsorization bounds are learned from training rows only",
        "Target diagnostics recommend a transform for skewed targets",
        "No transform recommendation when a transform is configured",
        "Zero inflation and sparse target bins are reported",
        "Normality test depends on sample size",
        "Highly correlated pairs and high VIF are flagged",
        "VIF is omitted when disabled",
        "EDA outputs follow their contracts",
    ],
    "visual-eda.feature": [
        "Only declared charts are rendered",
        "Incompatible chart types are skipped with a warning",
        "Charts without enough data are skipped with a warning",
        "Large datasets switch to the declared fallback",
        "Fallback subsamples are deterministic",
        "The layout contract is enforced",
        "Chart filenames are sanitized",
        "Category axes are capped at the 12 most frequent values",
    ],
    "hitl-overrides.feature": [
        "Overrides written after EDA are applied at training",
        "Applied overrides are audited",
        "Keys outside the allow-list are rejected",
        "Unknown names are rejected",
        "A missing overrides file is fatal",
        "The merged configuration is re-validated",
        "Disabled candidates remain usable inside ensembles",
        "Disabling every candidate leaves the baseline as champion",
        "Overrides that leave no feature are rejected after merging",
    ],
    "run-lifecycle.feature": [
        "Continuing a run reuses its run_id and artifacts",
        "The base configuration cannot change within a run",
        "Training-time changes go through HITL overrides",
    ],
    "cli-execution.feature": [
        "Running the EDA stage independently",
    ],
    "leakage-prevention.feature": [
        "Stripped after_target variables remain available to EDA",
        "EDA does not see the Test partition by default",
        "Including Test rows in EDA is audited",
    ],
    "security.feature": [
        "SEC-04 dataset column names cannot escape artifact directories",
    ],
}


def _bind(feature: str, name: str) -> None:
    def test() -> None:
        pass

    slug = re.sub(r"\W+", "_", f"{feature.removesuffix('.feature')}__{name}").strip("_").lower()
    test.__name__ = f"test_{slug}"
    globals()[test.__name__] = scenario(str(FEATURES / feature), name)(test)


for _feature, _names in EDA_SCENARIOS.items():
    for _name in _names:
        _bind(_feature, _name)
