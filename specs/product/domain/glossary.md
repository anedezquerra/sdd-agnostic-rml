# Glossary

Terms used across the specifications, features and reports. When a term here conflicts with general usage, this definition applies.

| Term | Definition |
| :--- | :--- |
| **Acquisition time** | When a variable's value becomes known relative to the target event: `long_before_target`, `near_target` or `after_target`. Drives the leakage firewall. |
| **Artifact** | Any file a run writes (snapshot, partition, report, figure, bundle, manifest). Always prefixed with the `run_id`. |
| **Baseline** | The simple model in `modeling.baseline`, trained first. A candidate must beat it by `min_baseline_lift_pct` to become champion. |
| **Breaking change** | A contract change that can make a previously valid configuration, manifest or bundle invalid or change its meaning; requires a major version bump (ADR-008). |
| **Bundle** | A self-contained `.pkl` holding a refitted pipeline, its input schema and metadata, plus a `.sha256` sidecar. |
| **Candidate** | A model in `modeling.candidates` competing to become champion. |
| **Champion** | The model chosen by the promotion rule: the top candidate if its lift is sufficient, otherwise the baseline. |
| **Class** | One of the possible values of a classification target, in a fixed class order. Planned (ADR-010). |
| **Configuration contract version** | `project.config_version` (`major.minor`): the version of the configuration rules a file targets. |
| **Decision threshold** | The probability at or above which a binary model predicts the positive class; never chosen on Test. Planned (ADR-010). |
| **Derived feature** | A feature computed from other variables by a declared operation or a plugin, inside the model pipeline (ADR-009). |
| **Engine** | The `ml_cycle` package that executes configurations. |
| **Estimator registry** | The allow-list of supported estimators and their roles and settings (`estimator-registry.csv`). |
| **Feature / X** | A variable (or a column derived from it) that the model receives as input. Only `independent` variables allowed by the leakage rules become features. |
| **Feature plugin** | A project-provided scikit-learn transformer class used by a derived feature with `operation: plugin`. |
| **HITL overrides** | The reviewer's allow-listed changes applied at the start of `train` (ADR-006). |
| **Leakage** | Any path by which information unavailable at prediction time, or from the Test set, influences training or model choice. |
| **Leakage Audit Warning** | The report block listing every leakage-related notice of the run. |
| **Lift** | Relative improvement of the top candidate over the baseline on the primary metric, in percent. |
| **Naive reference** | The training mean (or median) used as a sanity floor; never persisted. |
| **Out-of-fold prediction** | A prediction for a Train+Val row by a model whose training folds did not contain it. Planned (ADR-010). |
| **Partition** | One of Train, Validation (only when CV is disabled) and Test. Created at the end of `validate`. |
| **Positive class** | The class of a binary target that the model is meant to detect. Planned (ADR-010). |
| **Project root** | The directory containing the configuration file; relative paths resolve against it. |
| **PSI** | Population Stability Index; measures how far an inference feature distribution moved from the training profile. |
| **Run** | One execution identity (`run_id`) spanning one or more CLI invocations, with one manifest. |
| **Run manifest** | The JSON record of a run's stages, artifacts, hashes, codes and decisions. |
| **Selection score** | A model's score used for ranking: CV mean within Train+Val, or the Validation score when CV is disabled. Never a Test score. |
| **Snapshot (validated)** | The dataset after ingestion, coercion, range handling and cleaning, before partitioning. |
| **Target** | The single `dependent` numerical variable. |
| **Task type** | The kind of prediction: regression, binary or multi-class classification. Only regression is supported today. Planned (ADR-010). |
| **Test (isolated holdout)** | The partition reserved for the final unbiased estimate; not read between `validate` and `evaluate`, and hidden from EDA by default. |
| **Train+Val** | All non-Test rows; the pool for CV folds or the Train/Validation split, and for the final refit. |
| **Training profile** | Per-feature distribution summary stored in the bundle for drift detection. |
