"""Acceptance scenarios that need only the validate stage.

Each entry binds one scenario of specs/behavior/features/ to the step definitions in
conftest.py. Scenarios needing later stages are bound in the other test_*_scenarios.py modules.
"""

from __future__ import annotations

import re
from pathlib import Path

from pytest_bdd import scenario

FEATURES = Path(__file__).resolve().parents[2] / "specs/behavior/features"

VALIDATE_SCENARIOS: dict[str, list[str]] = {
    "binary-classification.feature": [
        "Settings of another task are rejected",
        "A class has no target transform",
        "The positive class must be declared",
        "Accuracy as primary metric raises a warning",
        "An undeclared label stops the run instead of becoming missing",
        "A third class is not a binary problem",
        "Rows without a label are dropped and counted",
        "Every partition and fold keeps the class shares",
        "A class missing from Test or from training rows stops the run",
    ],
    "config-validation.feature": [
        "Deprecated keys keep working with a warning",
        "The reference configuration passes validation",
        "Malformed YAML fails fast",
        "Python-specific YAML tags are rejected",
        "Structural violations name the offending key",
        "Missing required keys are reported",
        "Misspelled keys are rejected instead of silently ignored",
        "All violations are reported in a single run",
        "Enabled outlier weights must sum to 1.0",
        "Disabled outlier methods are excluded from the weight sum",
        "Inconsistent thresholds are rejected",
        "Exactly one dependent variable is required",
        "Duplicate variable names are rejected",
        "References must point to declared variables and candidates",
        "Incompatible split and CV strategies are rejected",
        "A selection metric must reference a declared custom metric",
        "Estimators resolve only through the allow-listed registry",
        "Duplicate YAML keys are rejected instead of silently overwritten",
        "Unsupported configuration versions are rejected",
        "Older minor contract versions are accepted",
        "Options a variable type does not support are rejected",
        "Estimator parameters must exist",
        "Invalid search spaces are rejected",
        "At least one feature must remain",
        "At most one sample weight variable",
        "Generated feature names must not collide with declared variables",
        "A tie-breaker equal to the primary metric is flagged",
        "Relative paths resolve against the configuration file directory",
        "Unwritable output directories fail before any work",
        "The seed is always taken from project.random_state",
        "Estimators must be used in roles and settings the registry allows",
    ],
    "data-ingestion.feature": [
        "Missing sentinels become missing values",
        "Sentinels are normalized before range checks",
        "Out-of-range values follow out_of_range_action",
        "Out-of-range targets with drop_row are removed",
        "Rows with a missing target are dropped and counted",
        "Exact duplicates are removed before primary-key checks",
        "Kept exact duplicates are caught by the primary-key check",
        "Duplicate primary keys fail when strict_pk is true",
        "Null primary keys fail when strict_pk is true",
        "Duplicate primary keys are tolerated when strict_pk is false",
        "Primary-key checks are skipped without id variables",
        "Dataset and declaration mismatches",
        "Undeclared columns are dropped when strict_schema is false",
        "Unparseable values are coerced to missing and counted",
        "No rows left after cleaning is a hard error",
        "Every supported file format yields the same snapshot",
        "The validated snapshot uses declared dtypes",
        "Infinite numerical values become missing and are counted",
        "Boolean tokens are parsed case-insensitively",
        "Values outside declared categories become missing",
        "Datetimes are normalized to the configured timezone",
        "A variable's datetime_format overrides the global one",
        "Header whitespace is trimmed before matching",
        "Structural file defects are fatal",
        "Targets unusable for regression are rejected",
        "Nearly discrete targets are flagged",
        "Invalid sample weights are fatal",
        "Split keys must be complete",
        "High-cardinality onehot variables are rejected before training",
    ],
    "leakage-prevention.feature": [
        "Requiring explicit opt-in for near_target variables",
        "The invalid leakage fixture fails on the leakage rule, not the schema",
    ],
    "partitioning.feature": [
        "Partitions are created by the validate stage",
        "Stratification falls back to random when bins cannot be formed",
        "Small datasets keep a stratified split",
        "Declared but unused groups are flagged",
        "Group k-fold after a random split is allowed with a warning",
        "Tampered partitions are detected before use",
    ],
    "cli-execution.feature": [
        "The CLI module contract",
        "--stage overrides execution_mode with a warning",
        "execution_mode is used when --stage is absent",
        "Usage errors exit with code 2",
        "A hard error stops the run with exit code 1",
    ],
    "security.feature": [
        "SEC-09 hostile spreadsheets are rejected safely",
        "SEC-02 plugins must live inside the project root",
        "SEC-03 unsafe or ambiguous YAML is rejected",
        "SEC-03 YAML 1.2 number and boolean semantics apply",
        "SEC-06 remote paths are rejected",
        "SEC-07 estimators cannot name arbitrary callables",
    ],
    "evaluation.feature": [
        "Invalid plugins fail in the validate stage",
    ],
    "feature-engineering.feature": [
        "Derived features inherit leakage rules",
        "Leakage is inherited through chains of derived features",
        "Derived feature declarations are validated",
        "Plugin problems found in validate",
    ],
    "run-lifecycle.feature": [
        "Run IDs use UTC",
        "Simultaneous runs get distinct run IDs",
        # Run continuation (--run-id): scenarios decided while resolving the run, before a later stage does work.
        "Continuation requires an existing run and its prerequisite",
        "Downstream stages never guess the latest run",
        "A run cannot be driven by two invocations at once",
        "Runs created by an incompatible engine cannot be continued",
    ],
    "artifact-output.feature": [
        "The daily log appends across runs",
        "The daily log is JSON Lines with the required fields",
    ],
}


def _bind(feature: str, name: str) -> None:
    def test() -> None:
        pass

    slug = re.sub(r"\W+", "_", f"{feature.removesuffix('.feature')}__{name}").strip("_").lower()
    test.__name__ = f"test_{slug}"
    globals()[test.__name__] = scenario(str(FEATURES / feature), name)(test)


for _feature, _names in VALIDATE_SCENARIOS.items():
    for _name in _names:
        _bind(_feature, _name)
