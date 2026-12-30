# Model Serialization Contract

## Format
Models are serialized with `joblib` into `.pkl` files. Pickle executes code on load: bundles are trusted artifacts and are only loaded after the integrity check in SEC-01 (`specs/security/threat-models/model-bundle-and-plugin-loading.md`).

## Naming Convention
* Bundle: `<run_id>-<model_name>.pkl` (e.g. `2026-11-13-183500-random_forest.pkl`)
* Integrity sidecar: `<run_id>-<model_name>.pkl.sha256`, containing only the lowercase hex SHA-256 of the `.pkl` bytes and a trailing newline.

## Dictionary Schema (`schema_version` "1.2")
The saved `.pkl` file MUST deserialize into a dictionary with exactly these keys:

1. `schema_version`: `"1.2"` (1.1 added `plugins`; 1.2 added the classification entries of `metadata`; versioning rules in ADR-008).
2. `pipeline`: The complete scikit-learn `Pipeline`, refitted on all Train+Val rows (FR-MOD-06) (preprocessing + feature engineering + estimator, wrapped in `TransformedTargetRegressor` when a target transform is configured). `pipeline.predict(raw_frame)` returns predictions on the original target scale. For a binary task `pipeline.predict_proba(raw_frame)[:, 1]` is the probability of the positive class.
3. `input_schema`: A list with one entry per raw input column the pipeline requires (inputs of derived features included, derived features themselves excluded), in pipeline order:
   * `name` (str), `declared_type` (variable `type`), `dtype` (pandas dtype string)
   * `min_value`, `max_value` (float or null), `out_of_range_action` (str or null)
   * `categories` (list or null): declared order for ordinal variables, observed training categories for categorical ones
   * `acquisition_time` (str): lets inference audits repeat the Leakage Audit Warning
   * `training_profile` (dict), computed on Train+Val rows: `missing_share`; for numerical and datetime-derived inputs `quantile_edges` (11 edges of the training deciles) and `bin_shares`; for categorical, ordinal and boolean inputs `category_shares`. Used for PSI drift checks (FR-PRD-04).
4. `metadata`:
   * `run_id` (str), `model_name` (str), `role` (`baseline` | `champion` | `candidate` | `baseline_champion`)
   * `timestamp` (ISO 8601 string)
   * `config_snapshot` (dict): the resolved configuration **after** HITL overrides were merged
   * `hitl_overrides_sha256` (str or null)
   * `dataset_sha256` (str): SHA-256 of the raw input file
   * `target` (str): target column name
   * `target_range` (dict): `{"min": float, "max": float}` of the Train+Val target, for extrapolation reporting (regression only)
   * classification only: `task_type` (`"binary"`), `classes` (list of label strings in class order), `positive_class` (str) and `class_counts` (dict of label to Train+Val rows). A bundle without `task_type` is a regression bundle.
   * `engine_version` (str): installed `ml_cycle` version
   * `library_versions` (dict): at least `python`, `scikit-learn`, `numpy`, `pandas`, `joblib`, plus the estimator's library (`lightgbm`, `xgboost`, `catboost`, `ngboost`) when used
   * `metrics` (dict): `{"cv": {metric: {"mean": float, "std": float}} | null, "validation": {metric: float} | null}`, the selection-time scores. Test metrics are produced later by `evaluate` and live in the evaluation report and test-residuals artifact, never in the bundle, because bundles are immutable once hashed.

5. `plugins` (list, empty when no feature plugin module is configured): one entry `{"module_name": str, "filename": str, "sha256": str, "source": str}` for `feature_engineering.plugins_module`. Before unpickling (and after the SEC-01 check), the engine registers `source` as module `module_name` so the pipeline's plugin classes resolve from the bundle itself (FR-FE-06, SEC-10).

## Invariants
* Loading a bundle and predicting on `<run_id>-test.parquet` reproduces the `y_pred` column of `<run_id>-test-residuals.parquet` for that model exactly.
* Bundles are never modified after their sidecar is written.
