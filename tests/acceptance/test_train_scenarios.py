"""Scenarios that exercise the train stage (engine 0.2): bound to the shared step definitions.

Scenarios that also need eda, evaluate, predict or HITL overrides are bound when those land.

Not bound pending a specification fix:
* feature-engineering "Stateless operations follow their definitions" (product/difference/ratio examples) and
  "Invalid derived values are counted": their derived features use near_event_pressure (near_target) without
  allow_near_target_in_training, so validate correctly fails with E-LEAK-001 (FR-FE-03).
* partitioning "Too few rows for the requested folds fails clearly": 8 rows leave 6 Train+Val rows, enough for
  5 non-empty folds, so FR-MOD-01's E-PRT-001 rule (empty partition or fold) does not apply.

Each
train run on the reference configuration fits five models on five folds, so this module is slow.
"""

from __future__ import annotations

import re
from pathlib import Path

from pytest_bdd import scenario

FEATURES = Path(__file__).resolve().parents[2] / "specs/behavior/features"

TRAIN_SCENARIOS: dict[str, list[str]] = {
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
        "Selection fails when the primary metric is undefined on a fold",
        "Without an overrides path the base configuration is used",
    ],
    "feature-engineering.feature": [
        "The reference derived features are computed and used",
        "Stateful operations learn from training rows only",
        "Under CV, stateful features are refitted inside every fold",
        "Plugins see training rows in fit and never the target in transform",
        "Target-aware plugins receive the training target in fit only",
        "Plugin contract violations found in train",
        "Derived features are deterministic",
    ],
    "partitioning.feature": [
        "Partitions are disjoint and complete for every split strategy",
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
        "Blocking after_target variables from training",
        "near_target metadata needs no opt-in",
    ],
    "artifact-output.feature": [
        "Bundles have the required structure",
        "Every bundle has a matching integrity sidecar",
    ],
    "run-lifecycle.feature": [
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
