"""Scenarios that exercise the train stage, bound to the shared step definitions.

Scenarios that start from an eda run are in test_eda_scenarios.py; those that need evaluate or predict are in
test_evaluate_scenarios.py and test_predict_scenarios.py.

Each train run on the reference configuration fits five models on five folds, so this module is slow.
"""

from __future__ import annotations

import re
from pathlib import Path

from pytest_bdd import scenario

FEATURES = Path(__file__).resolve().parents[2] / "specs/behavior/features"

TRAIN_SCENARIOS: dict[str, list[str]] = {
    "binary-classification.feature": [
        "A binary configuration trains classifiers and records the classes",
        "Balanced class weights find more positive rows and are reported",
    ],
    "config-validation.feature": [
        "Omitted options take the documented defaults",
        "Registry determinism settings are applied",
    ],
    "model-training.feature": [
        "The baseline is trained before any candidate",
        "All models are scored on identical folds",
        "Disabled candidates are not trained",
        "Missing-value indicators are learned from training rows",
        "Non-feature variables never enter X",
        "Tuning runs one seeded study per candidate with a search space",
        "Tuning stops at the timeout",
        "A failing candidate is excluded, not fatal",
        "A failing baseline is fatal",
        "Champion promotion follows the lift rule",
        "Ties on the primary metric are broken by the tie-breaker, then by order",
        "Remaining ties go to the candidate declared first",
        "Selection never uses the Test partition",
        "A failing custom selection metric stops training",
        "Persisted bundles depend on save_all_candidates and the decision",
        "The training report documents the governance decision",
        "Persisted models are refitted on all Train+Val rows",
        "The naive reference is always scored",
        "A champion that does not beat the naive reference is flagged",
        "A promotion within CV noise is flagged but kept",
        "Constant training features are dropped and reported",
        "Non-finite predictions disqualify a candidate",
        "Ensembles reuse the tuned parameters of their base candidates",
        "CatBoost and NGBoost train as candidates and inside a stacking ensemble, reproducibly",
        "Selection fails when the primary metric is undefined on a fold",
        "Without an overrides path the base configuration is used",
    ],
    "feature-engineering.feature": [
        "The reference derived features are computed and used",
        "Stateless operations follow their definitions",
        "Invalid derived values are counted",
        "Stateful operations learn from training rows only",
        "Under CV, stateful features are refitted inside every fold",
        "Plugins see training rows in fit and never the target in transform",
        "Target-aware plugins receive the training target in fit only",
        "Plugin contract violations found in train",
        "Derived features are deterministic",
    ],
    "partitioning.feature": [
        "Partitions are disjoint and complete for every split strategy",
        "Too few rows for the requested folds fails clearly",
        "Group split keeps every group in a single partition",
        "Temporal split never trains on the future",
        "Stratified binned split preserves the target distribution",
        "With CV enabled, folds replace the validation partition",
        "Group k-fold keeps every group in a single fold",
        "The Test partition is not read before evaluation",
        "Preprocessing is fitted on training rows only",
        "Under CV, preprocessing is refitted inside every fold",
        "Partition files follow the naming contract",
        "Partition assignment is reproducible and seed-dependent",
    ],
    "leakage-prevention.feature": [
        "HITL overrides cannot relax leakage governance",
        "Blocking after_target variables from training",
        "near_target metadata needs no opt-in",
    ],
    "artifact-output.feature": [
        "Artifacts are written atomically",
        "Bundles have the required structure",
        "Every bundle has a matching integrity sidecar",
    ],
    "run-lifecycle.feature": [
        "The manifest is never left in a running state",
        "Interruptions are recorded and exit with code 130",
        "Completed stages are immutable",
        "Failed stages can be retried",
        "Stale locks from dead processes are reclaimed",
        "Unexpected exceptions are internal errors",
    ],
}


def _bind(feature: str, name: str) -> None:
    def test() -> None:
        pass

    slug = re.sub(r"\W+", "_", f"{feature.removesuffix('.feature')}__{name}").strip("_").lower()
    test.__name__ = f"test_{slug}"
    globals()[test.__name__] = scenario(str(FEATURES / feature), name)(test)


for _feature, _names in TRAIN_SCENARIOS.items():
    for _name in _names:
        _bind(_feature, _name)
