---
name: add-estimator
description: Register a new regressor in ml_cycle's estimator registry - the registry row, the dependency and lock file, an adapter when the library is not fully scikit-learn compatible, SHAP handling in evaluate, the contract bump, and the training scenario. Use when a user wants a new model type (a new library or a scikit-learn estimator not yet registered) available as a baseline, candidate or stacking meta-estimator.
---

# Add an estimator

Estimators exist only through `specs/behavior/matrices/estimator-registry.csv`; the engine reads it from `ml_cycle/generated/`, so no Python list names estimators. The CatBoost and NGBoost addition (contract 2.6, commit "Add CatBoostRegressor and NGBRegressor to the estimator registry") is the worked example: `git show e0a19a9 --stat`. Follow the `spec-change` order. Where `make` is missing, run the Makefile recipe directly (see CLAUDE.md).

## 1. Check the library first
In a scratch venv, install it and confirm: it installs on Python 3.11–3.13 on Windows and Linux; it has a scikit-learn style `fit`/`predict`/`get_params`; it is deterministic on CPU with a fixed seed (find the seed parameter and any thread, GPU or file-writing options that break determinism); it accepts `sample_weight` and missing values or not. A library that cannot be made deterministic does not go in (NFR-REPRO).

## 2. Add the registry row
Append to `specs/behavior/matrices/estimator-registry.csv` (header: `name,library,import_path,min_version,allowed_roles,tree_based,native_missing,sample_weight,seed_param,deterministic_settings,tasks,notes`):
- `name`: the class name users write in `modeling.candidates[].estimator`.
- `library`: the pip distribution name. It feeds the run manifest's tracked packages and the predict stage's library-version check (`W-PRD-006`) automatically.
- `import_path`: `module.Class`; point it at an adapter in `ml_cycle.adapters.outbound` when one is needed (step 4).
- `min_version`: the lowest version you tested; keep it equal to the bound in `pyproject.toml`.
- `allowed_roles`: `baseline`, `candidate`, `meta` joined with `|`. `E-CFG-018` rejects other roles.
- `tree_based`, `native_missing`, `sample_weight`: `true`/`false`, as the library behaves.
- `seed_param`: the constructor argument that receives `project.random_state` (users may not set it: `E-CFG-017`). Empty if the estimator has no randomness.
- `deterministic_settings`: parameters the engine always forces, `key=value; key=value` (for example `thread_count=1; verbose=0; allow_writing_files=False`).
- `tasks`: `regression` or `binary` (the task type it can be used for; `E-CFG-021` otherwise). A classifier must provide `predict_proba`.
- `notes`: why the settings are needed. Quote fields that contain commas.

## 3. Dependency, contract and docs
- `pyproject.toml` → `dependencies`: `"<library>>=<min_version>"`. Then `make lock` and commit `constraints.txt` (a contract test fails otherwise).
- A new registry row only allows more, so it is additive: minor bump of `project.config_version` in `tests/fixtures/valid/pipeline_config.yaml`, the specification header, and the engine version in `pyproject.toml` and `src/ml_cycle/__init__.py`. Then regenerate the invalid fixtures, which copy the version: `python tools/generators/make_invalid_fixtures.py`. Run `python tools/generators/make_intake_template.py --check` and regenerate the workbook if it fails.
- Find every human-written list of estimators and add the new one: `grep -rn "NGBRegressor" specs README.md FILES.md` (the specification's estimator text, `model-bundle-schema.md`, the README).

## 4. Adapter, only when needed
Add `src/ml_cycle/adapters/outbound/<library>_regressor.py` when the class is not a well-behaved scikit-learn regressor, for example missing the regressor tag (`StackingRegressor` rejects it) or a `score` that is not R². Subclass and fix only that; see `ngboost_regressor.py`. Parameter checking (`E-CFG-013`) already handles estimators whose `get_params()` omits unset arguments (`estimator_parameters` in `src/ml_cycle/shared/config/loader.py`).

## 5. Evaluate: SHAP
`compute_shap` uses SHAP's TreeExplainer only for the registry's tree-based scikit-learn estimators. For another library, add a branch in `src/ml_cycle/core/use_cases/evaluate.py` next to `CatBoostRegressor` (its own SHAP values) or `NGBRegressor` (a stated reason why there are none). Never let SHAP silently fall back.

## 6. Tests
- **Scenario:** add an `Examples:` row to the outline "CatBoost and NGBoost train as candidates and inside a stacking ensemble, reproducibly" in `specs/behavior/features/model-training.feature`. It trains the estimator alone and inside `stacked_ensemble`, twice, and checks equal CV metrics, the seed, and no stray files. If the library writes files or directories, add a step for that (steps.md first).
- **Unit:** `tests/unit/test_estimator_registry.py` covers the registry rows; extend it if the new row needs a new kind of check.
- Run `python tools/generators/codegen.py`, `python tools/validators/validate_specs.py`, `python tools/validators/spec_diff.py --base origin/main`, `make coverage`, and the new scenario: `python -m pytest tests/acceptance -q -n auto -k "<estimator name>"`. A quick real run with the `run-pipeline` skill, with the new estimator as a candidate, catches import and determinism problems early.

## 7. Record it
`CHANGELOG.md` → `[Unreleased]`: the estimator, its library and version bound, the deterministic settings and why, the contract bump. `FILES.md` for any new adapter file. Then the `spec-change` hand-over.
