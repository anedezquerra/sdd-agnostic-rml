# Non-Functional Requirement: Reproducibility

## Specification
The pipeline must guarantee deterministic outputs given the same inputs.

## Requirements
1.  **Global Seed:** A single `random_state` defined in the YAML config must be propagated to all data splits (Train/Val/Test), cross-validation folds, model initialization, hyperparameter tuning samplers (e.g., Optuna), mutual-information estimation, bootstrap resampling, permutation importance, and plots (subsampling, strip jitter and regression confidence bands).
2.  **Environment Snapshot:** Every run must record the exact installed package versions and Python version in its run manifest (`environment`), and the bundle's `library_versions`. Environment variables are never captured (SEC-05).
3.  **Data Checksum:** Calculate and record the SHA-256 hash of the input dataset bytes before any processing (`dataset_sha256` in the manifest and bundle metadata).
4.  **Configuration Freeze:** Record the SHA-256 of the base configuration and of the HITL overrides file, and freeze the merged configuration in every bundle (`config_snapshot`).
5.  **Time Base:** `run_id`s, manifest timestamps and the daily log use UTC, so runs are ordered unambiguously across daylight-saving changes and machines.
6.  **Determinism Tolerance:** Two runs with identical configuration, dataset, `random_state`, and environment must produce identical partition assignments, identical champion selection, and Test metrics equal to 6 decimal places. Estimators with multithreaded nondeterminism must be configured deterministically (e.g., fixed `n_jobs` or deterministic histogram construction) when they are candidates.

Executable scenarios: `specs/behavior/features/reproducibility.feature`.
