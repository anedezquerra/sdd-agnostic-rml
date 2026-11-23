"""Scenarios that exercise the evaluate stage (engine 0.4), and those that run the full pipeline (stage "all").

Scenarios that also need predict are bound when it lands.
"""

from __future__ import annotations

import re
from pathlib import Path

from pytest_bdd import scenario

FEATURES = Path(__file__).resolve().parents[2] / "specs/behavior/features"

EVALUATE_SCENARIOS: dict[str, list[str]] = {
    "evaluation.feature": [
        "Metrics are reported for every partition and both models",
        "Bootstrap confidence intervals are seeded and reproducible",
        "Bootstrap can be disabled",
        "Custom metrics receive their configured kwargs",
        "A failing report-only custom metric degrades to NaN",
        "MAPE excludes zero targets",
        "Residuals follow their contract",
        "Mandatory diagnostic plots are produced and linked",
        "Worst errors are listed with identifiers",
        "Explainability follows the configuration",
        "Evaluating a tampered bundle is refused",
        "The evaluation report carries the leakage audit",
        "Train+Val metrics come from the refitted model",
        "Test degradation is flagged",
        "Confidence intervals need enough Test rows",
        "Adjusted R2 is undefined for tiny Test sets",
        "Extrapolation is reported",
        "Permutation importance is reported per raw input column",
        "Metrics match the worked example in metric-definitions.md",
        "Undefined report-only metrics are NaN with a reason",
        "An unreadable bundle version is refused",
    ],
    "run-lifecycle.feature": [
        "Evaluating a trained run",
    ],
    "cli-execution.feature": [
        "Each mode executes its stages for a new run",
        "Warnings do not change the exit code",
    ],
    "model-training.feature": [
        "Target transforms are inverted before scoring",
    ],
    "eda-analysis.feature": [
        "drop_from_train removes outliers from training rows only",
    ],
    "leakage-prevention.feature": [
        "A perfectly correlated after_target feature never inflates R2",
        "Opted-in near_target variables are included and audited in every report",
    ],
    "feature-engineering.feature": [
        "An opted-in near_target derived feature is audited",
    ],
    "artifact-output.feature": [
        "Artifacts follow the naming table",
        "The run_id has the required format",
        "Every manifest artifact hash matches the file",
        "Intermediate datasets use Parquet with Snappy compression",
        "Reports follow the report structure contract",
        "Report numbers match the run's artifacts",
    ],
    "reproducibility.feature": [
        "Two identical runs give identical results",
        "The run manifest records what is needed to reproduce the run",
        "Bundles freeze the configuration they were trained with",
        "Reports are valid and their image links resolve",
        "Bundles are loadable and reproduce the evaluated predictions",
        "Environment variables are never captured",
    ],
    "security.feature": [
        "SEC-05 environment secrets never reach artifacts",
        "SEC-08 data-derived text is escaped in reports",
    ],
}


def _bind(feature: str, name: str) -> None:
    def test() -> None:
        pass

    slug = re.sub(r"\W+", "_", f"{feature.removesuffix('.feature')}__{name}").strip("_").lower()
    test.__name__ = f"test_{slug}"
    globals()[test.__name__] = scenario(str(FEATURES / feature), name)(test)


for _feature, _names in EVALUATE_SCENARIOS.items():
    for _name in _names:
        _bind(_feature, _name)
