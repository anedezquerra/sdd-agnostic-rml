# Software Requirements & Architecture Specification: Dataset-Agnostic Regression ML Lifecycle

**Document Version:** 2.7 (adds binary classification: `project.task_type`, ADR-010)  
**Configuration Contract Version:** `2.7` (`project.config_version`; compatibility rules in §2.6)  
**Target Domain:** Tabular Supervised Regression and Binary Classification (Dataset- & Algorithm-Agnostic)  
**Primary Paradigm:** Configuration-Driven, Contract-First, Leakage-Safe ML Pipeline  

Terms used throughout (run, Train+Val, selection score, champion, lift, leakage audit, …) are defined in `specs/product/domain/glossary.md`.

---

## 1. System Overview & Architectural Principles

### 1.1 Purpose
This specification defines a dataset-agnostic, end-to-end machine learning pipeline for **supervised regression** and, when a configuration declares it, **binary classification** (§3.1). All dataset schemas, statistical thresholds, visual EDA combinations, preprocessing strategies, model candidates, hyperparameter search spaces, and output styling are governed externally via a single declarative YAML contract (`pipeline_config.yaml`).

### 1.2 Core Architectural Principles
1. **Strict Separation of Schema and Execution:** Core Python modules contain zero hardcoded column names, dataset paths, or algorithm assumptions. Project-specific logic enters only through configuration and the two plugin modules (custom metrics, feature transformers), never through edits to the engine.
2. **Leakage Prevention by Construction:** Temporal acquisition metadata blocks post-target variables from modeling; the Test partition is fixed before any analysis and hidden from EDA (ADR-007); all stateful transformations (imputation, scaling, encoding, outlier treatment, target transforms) fit exclusively on training rows inside encapsulated pipelines.
3. **Human-in-the-Loop (HITL) Checkpoints:** The pipeline supports staged execution so analytical EDA recommendations can be reviewed and overridden in a separate, allow-listed overrides YAML prior to model training (§2.4).
4. **Deterministic Reproducibility:** Every run freezes its resolved YAML configuration, dataset checksum, random seeds, and environment metadata alongside its outputs.
5. **Fail Loudly, Never Silently:** Every deviation from the happy path has a stable error, warning or info code (§2.5). Data is never altered without being counted and reported.

### 1.3 Non-Goals
* Unstructured deep learning workloads (raw computer vision, raw audio, generative NLP) and free-text features (`string` variables are metadata only).
* Unsupervised clustering, multi-output regression, and online/incremental learning.
* Multi-class and multi-target classification, in this contract version. They are decided in ADR-010 and will arrive in later minor versions; until then a configuration cannot request them.
* Real-time streaming inference servers (batch inference via serialized `.pkl` bundles is in scope).
* Distributed execution: one process on one machine.
* Order-dependent features (lags, rolling windows, cumulative statistics) in this version (ADR-009 §6).

### 1.4 Assumptions & Operating Envelope
* The dataset fits in memory. The supported envelope, performance targets and operational guarantees are defined in `specs/architecture/nfr/performance-and-operations.md`.
* Rows are exchangeable unless the configuration says otherwise: dependence between rows must be declared via a `group` variable with `split_strategy: group`, or time order via `split_strategy: temporal`. Undeclared dependence (e.g. repeated entities under a random split) cannot be detected reliably; a declared but unused `group` variable raises `W-PRT-003`.
* Exactly one target: numerical for regression, two classes for binary classification.

---

## 2. Pipeline Execution Lifecycle & CLI Contract

### 2.1 Execution Stages
The system shall expose a CLI entry point supporting the execution modes below (package layout per ADR-004):

```
python -m ml_cycle.cli --config path/to/pipeline_config.yaml
                       [--stage <STAGE>] [--run-id <RUN_ID>]
                       [--model path/to/bundle.pkl] [--input path/to/new_data]
```

| Stage | Description | Primary Inputs | Primary Outputs |
| :--- | :--- | :--- | :--- |
| `validate` | Validates the configuration (syntax, schema, semantic and leakage rules, plugins, writable outputs), ingests and validates the data, and **creates the Train/Validation/Test partitions** (ADR-007). | Raw dataset, `pipeline_config.yaml` | Validated snapshot and partition `.parquet` files, run manifest; fail-fast exit on critical errors. |
| `eda` | Runs missingness triage, weighted outlier detection, target diagnostics, association matrices, and YAML-defined plots on **Train+Val rows** (Test excluded by default). | Validated Train+Val partitions | `<run_id>-eda-report.md`, standardized figures, `<run_id>-eda-summary.parquet`. |
| `train` | Builds preprocessing pipelines, benchmarks naive reference, baseline & candidate models, runs optional Optuna tuning, selects the champion, and refits the persisted models on all Train+Val rows. | Train(+Val) partitions, `pipeline_config.yaml` (plus optional HITL overrides) | `<run_id>-<model>.pkl` + `.sha256`, `<run_id>-cv-metrics.parquet`, `<run_id>-training-report.md`. |
| `evaluate` | Evaluates baseline and champion models on the isolated holdout Test set, runs residual diagnostics, custom metrics, and explainability. | Saved `.pkl` bundle(s), isolated Test `.parquet` | `<run_id>-evaluation-report.md`, `<run_id>-test-residuals.parquet`, diagnostic figures. |
| `predict` | Scores unseen inference datasets (without target column) using a persisted self-contained `.pkl` bundle, with drift checks (§8.3). | Saved `.pkl` bundle (`--model` or `prediction.model_bundle`), new dataset (`--input` or `prediction.input_data`) | `<run_id>-predictions.parquet` + `<run_id>-inference-audit.json`. |
| `all` | Executes `validate` $\rightarrow$ `eda` $\rightarrow$ `train` $\rightarrow$ `evaluate` sequentially in a single run. | Raw dataset, `pipeline_config.yaml` | All reports, figures, `.parquet` intermediates, and `.pkl` artifacts. |

### 2.2 Stage Resolution & Precedence
* **FR-CLI-01 (Stage precedence):** `--stage` overrides `project.execution_mode`. When both are given and differ, the CLI stage is used and warning `W-CLI-001` records both values.
* **FR-CLI-02 (Stages executed per mode):** The stage graph is defined in `specs/behavior/state-machines/pipeline-lifecycle.md`:

| Mode | New run (no `--run-id`) | Continuing a run (`--run-id`) |
| :--- | :--- | :--- |
| `validate` | `validate` | not allowed (`E-CLI-001`) |
| `eda` | `validate` → `eda` | `eda` (requires `validate` completed) |
| `train` | `validate` → `train` (`eda` recorded as `skipped`) | `train` (requires `validate` completed) |
| `evaluate` | not allowed (`E-CLI-001`) | `evaluate` (requires `train` completed) |
| `predict` | `predict` (separate inference run) | not allowed (`E-CLI-001`) |
| `all` | `validate` → `eda` → `train` → `evaluate` | not allowed (`E-CLI-001`) |

* **FR-CLI-03 (Exit codes):** `0` = success (warnings allowed); `1` = any `E-*` error raised by a stage, including internal errors (`E-INT-001`); `2` = CLI usage error (`E-CLI-001`: unknown stage, missing `--config`, or a flag combination not allowed above); `130` = interrupted by SIGINT/SIGTERM (`E-RUN-005`).

### 2.3 Run Identity & Inter-Stage Artifact Resolution (ADR-005)
* **FR-RUN-01 (Run ID):** Every new run receives `run_id = yyyy-mm-dd-HHMMSS` in **UTC** (no daylight-saving ambiguity) at the moment its first stage starts. The run is created by exclusively creating its manifest file; if that `run_id` already exists, the timestamp is advanced by one second and creation retried, up to 60 times, before failing with `E-RUN-001`. **Every artifact of a run, from any stage, uses the `run_id` as its filename prefix**, even when stages execute in separate CLI invocations.
* **FR-RUN-02 (Run manifest):** Each run writes `<manifests_dir>/<run_id>-run-manifest.json` conforming to `specs/data/schemas/run_manifest.schema.json`. It records stage statuses, artifact paths with SHA-256 hashes, error/warning codes, the base config hash, dataset hash, custom-metric and feature plugin hashes, HITL overrides applied, the promotion decision, the engine version and the environment snapshot. Downstream stages locate upstream artifacts **only** through the manifest — never by globbing for the newest file — and verify each artifact's SHA-256 before use (`E-RUN-006` on mismatch).
* **FR-RUN-03 (Continuation rules):**
  * An unknown `--run-id`, or one whose prerequisite stage is not `completed`, is `E-RUN-002`.
  * Re-running a stage that is already `completed` in that run is `E-RUN-001` (completed stages are immutable; start a new run instead). A `failed` stage may be re-run; its partial artifacts are replaced.
  * The SHA-256 of the base `pipeline_config.yaml` must equal the manifest's `config_sha256`; otherwise `E-RUN-003`. Training-time changes go through HITL overrides (§2.4), which are hashed separately.
  * A manifest whose `schema_version` the engine cannot read is `E-RUN-007` (FR-VER-03).
* **FR-RUN-04 (Run lock):** An invocation holds `<manifests_dir>/<run_id>.lock` (created exclusively, containing host, process id and start time) for its whole duration. A lock held by a live process, or by any process on another host, is `E-RUN-004`. A lock left by a dead process on the same host is reclaimed with `W-RUN-001`.
* **FR-RUN-05 (Failure bookkeeping):** On any error, interruption (`E-RUN-005`, exit 130) or unexpected exception (`E-INT-001`, traceback written to the daily log), the current stage is marked `failed` with its codes, the lock is released, and no stage is left `running`.

### 2.4 Human-in-the-Loop Overrides (ADR-006)
* **FR-HITL-01 (Overrides file):** `paths.hitl_overrides` optionally points to a YAML file validated against `specs/data/schemas/hitl_overrides.schema.json`. The path is part of the base configuration and must therefore be set when the run is created (FR-RUN-03); the file itself is read **at the start of the `train` stage** (not earlier), so a reviewer can write or edit it after the `eda` stage of the same run.
* **FR-HITL-02 (Allow-list):** Only these keys may be overridden: per variable or derived feature (matched by name) `exclude_from_training`, `imputation`, `fill_value`, `scaler`, `encoding`, `rare_category_min_freq`, `target_transform`; `analytic_eda.outlier_detection.training_action`; per candidate `enabled`; `hyperparameter_tuning.enabled`. Any other key — in particular `acquisition_time`, `allow_near_target_in_training`, `dependency`, `type`, `partitioning.*` and `project.random_state` — is `E-HITL-002`. Leakage governance and partitions cannot be changed through overrides.
* **FR-HITL-03 (Merge & audit):** Variables and candidates are matched by `name` (unknown name: `E-HITL-003`); other keys are deep-merged. The merged configuration is re-validated with the full configuration rule set, including type/option compatibility and the requirement that at least one feature remains (`E-CFG-014`). Every applied override is recorded as a `key / before / after` row in the manifest and in an **HITL Overrides** table in the training report, and the merged configuration is the `config_snapshot` frozen in the model bundle. A missing or malformed overrides file is `E-HITL-001`.

### 2.5 Error-Handling & Fail-Fast Policies
Every error, warning and info notice has a stable code. The authoritative catalogue — condition, severity, the stage that detects it, and behavior — is `specs/behavior/matrices/error-policy.csv`. Codes are never renumbered or reused; retired codes leave gaps. Summary:
* **Hard Fail (`E-*`, exit code 1):** Malformed YAML or schema violations (all violations reported together), semantic config errors, unsupported `config_version`, unwritable output directories, data defects that make modeling invalid (missing target or declared columns, duplicate columns, constant target, transform-incompatible target, invalid weights, excessive categorical cardinality, missing split keys), primary-key violations when `strict_pk: true`, a `near_target` feature without opt-in, zero rows remaining after cleaning, run/lock/HITL rule violations, invalid custom-metric plugins, artifact or bundle integrity failures, interruptions and internal errors.
* **Soft Warn (`W-*`, log & continue) / Info (`I-*`):** Recoverable data issues that were corrected and counted (unparseable or infinite values, undeclared categories, unmapped columns when `strict_schema: false`), chart failures, a non-selection custom metric failing, a candidate failing to fit, model-quality signals (champion not beating the naive reference, lift within CV noise, Test degradation), drift at inference, and leakage audit notices.
* All configuration-level rules (including leakage, plugin and writable-path checks) are evaluated in the `validate` stage, so a run that passes `validate` cannot later fail for a configuration reason. The only exception is the HITL overrides file, which by design is read and validated at the start of `train` (§2.4).
* Every report lists the run's warnings and info notices in a **Run Notices** section, and the leakage subset in a **Leakage Audit Warning** block.

### 2.6 Versioning & Compatibility (ADR-008)
* **FR-VER-01 (Versioned contracts):** The configuration contract (`project.config_version`, `major.minor`), the run manifest and model bundle (`schema_version`, `major.minor`) and the engine (semantic versioning) are versioned. Engine major = configuration major. A configuration with another major version, or a higher minor version than the engine supports, is `E-CFG-015`.
* **FR-VER-02 (Deprecation):** A configuration key scheduled for removal keeps working for at least one further minor version and raises `W-CFG-002` naming its replacement; it is removed only in the next major version.
* **FR-VER-03 (Artifact compatibility):** The engine reads bundles and manifests with the same major version and a minor version not above its own; anything else is `E-PRD-006` (bundles) or `E-RUN-007` (manifests, including when continuing a run). Artifacts are never migrated in place.
* What counts as a breaking (major) or additive (minor) change is defined in ADR-008 and checked automatically for the JSON Schemas by `make spec-diff`.

---

## 3. Master YAML Configuration Contract (`pipeline_config.yaml`)

Every run requires a YAML configuration. Its structure is defined by `specs/data/schemas/pipeline_config.schema.json` (the source of truth, ADR-003; Pydantic v2 models are generated from it into `src/ml_cycle/generated/types/`); its cross-field rules by `specs/behavior/matrices/error-policy.csv`; and which per-variable options each variable type accepts, with defaults, by `specs/behavior/matrices/variable-option-compatibility.csv`. The reference configuration below is maintained verbatim at `tests/fixtures/valid/pipeline_config.yaml`; if they ever differ, the fixture wins and this block must be updated (a contract test enforces this).

* **FR-CFG-01 (Path resolution):** Every relative path in the configuration resolves against the directory containing the configuration file (the *project root*). Output directories are created when missing; an output directory that cannot be created or written is `E-IO-001` in `validate`.
* **FR-CFG-02 (YAML dialect):** Configuration and override files are parsed as YAML 1.2 with a safe loader. Duplicate keys and Python-specific tags are `E-CFG-001`. (YAML 1.2 parses `1e-8` as a number and does not treat `yes`/`no` as booleans.)
* **FR-CFG-03 (Contract version):** `project.config_version` must have the same major version as the engine's supported contract and a minor version not above it; otherwise `E-CFG-015`.
* **FR-CFG-04 (Option compatibility & defaults):** Options a variable type does not support (for example a `scaler` on a categorical variable, a `string` or `id` variable declared `independent`) are `E-CFG-012`. Omitted options take the defaults in the compatibility matrix (e.g. missing numerical values are median-imputed). At most one `sample_weight` variable may be declared (`E-CFG-016`). A `tie_breaker_metric` equal to the `primary_metric` raises `W-CFG-001`.
* **FR-CFG-05 (Estimator registry):** Estimator names resolve only through `specs/behavior/matrices/estimator-registry.csv` (`E-CFG-011`), which lists each supported estimator's library, minimum version, allowed roles (baseline, candidate, ensemble meta-estimator), sample-weight support, seed parameter and determinism settings. Every key in a candidate's `params` and `search_spaces` must be a parameter of that estimator (`E-CFG-013`). The seed parameter is always injected from `project.random_state` and may not be set in `params` (`E-CFG-017`); the registry's determinism settings are applied automatically. An estimator used in a role the registry does not allow, or one without sample-weight support while a `sample_weight` variable is declared, is `E-CFG-018`.

```yaml
project:
  config_version: "2.7" # Configuration contract version (E-CFG-015 if unsupported)
  name: "agnostic_regression_cycle"
  description: "End-to-end regression pipeline specification"
  random_state: 42
  execution_mode: "all" # Options: validate | eda | train | evaluate | predict | all (CLI --stage overrides)

paths:
  input_data: "data/raw/dataset.csv"
  output_root: "artifacts/"
  reports_dir: "artifacts/reports/"
  models_dir: "artifacts/models/"
  figures_dir: "artifacts/figures/"
  temp_parquet_dir: "artifacts/temp/"
  manifests_dir: "artifacts/manifests/"
  logs_dir: "logs/"
  custom_metrics_module: "plugins/custom_metrics.py" # Optional; must resolve inside the project root (tests/fixtures/valid/plugins/)
  # hitl_overrides: "config/hitl_overrides.yaml"     # Optional; read at the start of the train stage

ingestion:
  file_format: "csv" # Options: csv | parquet | xlsx
  csv_options:
    delimiter: ","
    encoding: "utf-8"
  missing_sentinels: ["", "NA", "N/A", "null", "None", -999, 9999]
  strict_schema: true # true = fail if dataset has columns absent from YAML; false = warn and ignore them
  strict_pk: true # true = fail on duplicate/null primary keys (all `id` variables); false = warn, keep first
  drop_exact_duplicates: true
  datetime_format: "%Y-%m-%d %H:%M:%S" # Default; a variable's own datetime_format wins
  timezone: "UTC" # Naive datetimes are read in this zone; aware ones are converted to it

variables:
  # type: numerical | categorical | ordinal | boolean | string | datetime | id | group | sample_weight
  # dependency: independent | dependent | metadata
  # acquisition_time: long_before_target | near_target | after_target
  # out_of_range_action: report_only | coerce_to_nan | clip_to_bounds | drop_row
  - name: "record_id"
    type: "id"
    dependency: "metadata"
    acquisition_time: "long_before_target"

  - name: "event_timestamp"
    type: "datetime"
    dependency: "independent"
    acquisition_time: "long_before_target"
    extract_features: ["year", "month", "dayofweek", "hour_sin", "hour_cos"]

  - name: "entity_group_id"
    type: "group"
    dependency: "metadata"
    acquisition_time: "long_before_target"

  - name: "sensor_temp_c"
    type: "numerical"
    dependency: "independent"
    acquisition_time: "long_before_target"
    min_value: -50.0
    max_value: 150.0
    out_of_range_action: "coerce_to_nan"
    imputation: "median" # mean | median | most_frequent | constant | knn | iterative | drop
    scaler: "robust" # standard | robust | minmax | power | none

  - name: "near_event_pressure"
    type: "numerical"
    dependency: "independent"
    acquisition_time: "near_target"
    allow_near_target_in_training: true # Must be explicitly true, otherwise E-LEAK-001 at validate
    min_value: 0.0
    max_value: 500.0
    out_of_range_action: "clip_to_bounds"
    imputation: "median"
    scaler: "standard"

  - name: "service_tier"
    type: "ordinal"
    dependency: "independent"
    acquisition_time: "long_before_target"
    categories: ["basic", "standard", "premium", "enterprise"] # Explicit rank order
    imputation: "most_frequent"

  - name: "region_code"
    type: "categorical"
    dependency: "independent"
    acquisition_time: "long_before_target"
    encoding: "onehot" # onehot | target | frequency
    rare_category_min_freq: 0.01
    max_onehot_categories: 50 # More Train+Val categories than this is E-ING-012
    imputation: "constant"
    fill_value: "MISSING"

  - name: "post_inspection_notes"
    type: "string"
    dependency: "metadata"
    acquisition_time: "after_target" # Never part of X

  - name: "target_yield"
    type: "numerical"
    dependency: "dependent"
    acquisition_time: "after_target"
    min_value: 0.0
    max_value: 10000.0
    out_of_range_action: "drop_row"
    target_transform: "yeo-johnson" # none | log1p | box-cox | yeo-johnson

feature_engineering: # Derived features, computed inside the model pipeline (ADR-009)
  plugins_module: "plugins/feature_transformers.py" # Must resolve inside the project root
  derived_features:
    # operation: sum | difference | product | ratio | log1p | sqrt | square | abs | clip | bin |
    #            date_diff | concat | group_mean | group_count | plugin
    - name: "temp_x_pressure"
      operation: "product"
      inputs: ["sensor_temp_c", "near_event_pressure"]
      allow_near_target_in_training: true # Inherits near_target from near_event_pressure
      scaler: "standard"
    - name: "temp_squared"
      operation: "square"
      inputs: ["sensor_temp_c"]
    - name: "temp_bin"
      operation: "bin" # Edges learned on training rows only
      inputs: ["sensor_temp_c"]
      params: {n_bins: 5, strategy: "quantile"}
    - name: "temp_by_region"
      operation: "group_mean" # Group means learned on training rows only
      inputs: ["sensor_temp_c", "region_code"]
      params: {min_count: 5}
    - name: "temp_vs_tier"
      operation: "plugin"
      plugin_class: "GroupDeviation" # tests/fixtures/valid/plugins/feature_transformers.py
      inputs: ["sensor_temp_c", "service_tier"]
      params: {min_count: 5}
      outputs: [{name: "deviation", type: "numerical"}]

analytic_eda:
  include_test_rows: false # false = EDA never sees the Test partition (ADR-007)
  missingness:
    keep_max_pct: 5.0     # <= 5%: keep_variable
    impute_max_pct: 40.0  # (5%, 40%]: analyze_imputation; > 40%: drop_variable
    add_missing_indicators: true
  outlier_detection:
    methods:              # weights of ENABLED methods must sum to 1.0 (E-CFG-005)
      modified_z_score:
        enabled: true
        threshold: 3.5
        weight: 0.40
      mean_std_z_score:
        enabled: true
        std_multiplier: 3.0
        weight: 0.25
      tail_percentile:
        enabled: true
        lower_percentile: 1.5
        upper_percentile: 97.0
        weight: 0.35
    combined_score_cutoff: 0.60
    training_action: "flag_only" # flag_only | winsorize | drop_from_train
  target_diagnostics:
    skewness_warning_threshold: 1.0
    kurtosis_warning_threshold: 3.0
    zero_inflation_warning_pct: 20.0
    quantile_bins: 10
    min_bin_share_pct: 3.0
  collinearity:
    correlation_method: "spearman"
    high_corr_threshold: 0.90
    compute_vif: true
    vif_threshold: 10.0

visual_eda:
  layout:
    format: "png"
    dpi: 300
    width_inches: 10.0
    height_inches: 6.0
    style: "whitegrid"
    color_palette: "viridis"
    max_plot_rows: 50000
  combinations:
    univariate:
      - variables: ["target_yield"]
        plot_type: "hist_kde_box"
      - variables: ["sensor_temp_c", "near_event_pressure"]
        plot_type: "hist_kde"
      - variables: ["region_code", "service_tier"]
        plot_type: "bar_count"
    bivariate:
      - x: "sensor_temp_c"
        y: "target_yield"
        plot_type: "scatter_reg"
      - x: "region_code"
        y: "target_yield"
        plot_type: "boxplot_strip"
      - x: "event_timestamp"
        y: "target_yield"
        plot_type: "rolling_trend"
    multivariate:
      - variables: ["sensor_temp_c", "near_event_pressure", "target_yield"]
        plot_type: "correlation_heatmap"
      - x: "sensor_temp_c"
        y: "target_yield"
        hue: "service_tier"
        plot_type: "faceted_scatter"

partitioning: # Partitions are created at the end of validate, before EDA (ADR-007)
  test_size: 0.20
  validation_size: 0.20 # Of Train+Val; ignored (W-PRT-002) when cv_strategy.enabled
  split_strategy: "stratified_binned" # random | stratified_binned | group | temporal
  stratify_bins: 10
  temporal_column: "event_timestamp"
  group_column: "entity_group_id"
  cv_strategy:
    enabled: true
    method: "stratified_binned_kfold" # kfold | stratified_binned_kfold | group_kfold | time_series_split
    n_splits: 5

modeling:
  primary_metric: "rmse" # Any builtin metric or custom:<name>
  tie_breaker_metric: "mae"
  min_baseline_lift_pct: 2.0
  save_all_candidates: false
  baseline:
    name: "baseline_ridge"
    estimator: "Ridge"
    params:
      alpha: 1.0
  candidates:
    - name: "random_forest"
      enabled: true
      type: "single"
      estimator: "RandomForestRegressor"
      params:
        n_estimators: 200
        max_depth: 12
        n_jobs: -1
    - name: "lightgbm_reg"
      enabled: true
      type: "single"
      estimator: "LGBMRegressor"
      params:
        n_estimators: 500
        learning_rate: 0.05
    - name: "xgboost_reg"
      enabled: true
      type: "single"
      estimator: "XGBRegressor"
      params:
        n_estimators: 500
        learning_rate: 0.05
    - name: "stacked_ensemble"
      enabled: true
      type: "stacking"
      base_estimators: ["random_forest", "lightgbm_reg", "xgboost_reg"]
      meta_estimator:
        estimator: "RidgeCV"
      passthrough: false

hyperparameter_tuning:
  enabled: true
  n_trials: 50
  timeout_seconds: 1800
  sampler: "TPESampler"
  pruner: "MedianPruner"
  n_jobs: 1
  search_spaces:
    lightgbm_reg:
      n_estimators: {type: "int", low: 100, high: 1000, step: 50}
      learning_rate: {type: "float", low: 0.005, high: 0.2, log: true}
      num_leaves: {type: "int", low: 15, high: 127}
      subsample: {type: "float", low: 0.6, high: 1.0}
      colsample_bytree: {type: "float", low: 0.6, high: 1.0}
    xgboost_reg:
      n_estimators: {type: "int", low: 100, high: 1000, step: 50}
      learning_rate: {type: "float", low: 0.005, high: 0.2, log: true}
      max_depth: {type: "int", low: 3, high: 10}
      reg_alpha: {type: "float", low: 1.0e-8, high: 10.0, log: true}

evaluation:
  builtin_metrics:
    - "rmse"
    - "mse"
    - "mae"
    - "median_ae"
    - "r2"
    - "adjusted_r2"
    - "mape"
    - "smape"
    - "explained_variance"
    - "max_error"
  custom_metrics:
    - name: "business_asymmetric_loss"
      function: "asymmetric_underprediction_penalty"
      greater_is_better: false
      kwargs:
        under_weight: 2.5
        over_weight: 1.0
  degradation_warning_pct: 20.0 # W-EVL-003 if Test is this much worse than the selection score
  huber_delta: 1.0 # Huber loss threshold in target units (specs/ai/evals/metric-definitions.md)
  bootstrap:
    enabled: true
    n_resamples: 1000
    confidence_level: 0.95
  residual_diagnostics:
    top_n_worst_errors: 25
    compute_permutation_importance: true
    compute_shap: false

prediction:
  # model_bundle: "artifacts/models/2026-11-13-183500-random_forest.pkl" # or --model
  # input_data: "data/inference/new_batch.csv"                          # or --input
  unknown_columns: "ignore" # ignore (W-PRD-001) | fail (E-PRD-003)
  drift_psi_warning: 0.25 # W-PRD-004 per feature whose PSI vs the training profile reaches this
```

### 3.1 Task Type (ADR-010)
What each task accepts is tabulated in `specs/behavior/matrices/task-compatibility.csv` (target types, split strategies, CV methods), `estimator-registry.csv` and `metric-direction.csv` (column `tasks`). Contract 2.7 is in development: `validate` and `train` support `binary`; the `eda`, `evaluate` and `predict` stages are specified for it before the version is released.

* **FR-TSK-01 (Declared task):** `project.task_type` is `regression` (default) or `binary`. It is never inferred from the data, and a configuration without the key behaves exactly as in contract 2.6. A split strategy, CV method, metric, estimator, `class_weight` or `positive_class` that does not fit the task is `E-CFG-021`. `accuracy` as the `primary_metric` raises `W-CFG-003`, because it looks good on imbalanced classes while the model finds no positive row; `pr_auc` is recommended.
* **FR-TSK-02 (Classification target):** A `binary` target is a `categorical` or `boolean` variable; another type, or a `target_transform`, is `E-CFG-012`. So is a target that is not `numerical` in a regression task.
  * A `categorical` target declares its `positive_class`; declared `categories` must be exactly two and contain it. For a `boolean` target the positive class is `true` and cannot be changed. Violations are `E-CFG-021`.
  * The class order is the declared `categories`, otherwise the observed labels sorted as text (`false`, `true` for a boolean). Inside the engine the positive class is 1 and the other is 0; metrics and plugins see these numbers.
  * A label outside the declared `categories`, or an unparseable value in a `boolean` target, is `E-ING-014`: setting it to missing would change the problem without saying so. Rows with a missing target are dropped and counted (`W-ING-004`). Anything other than exactly two observed classes including the positive one is `E-ING-015`; a single class is `E-ING-009`, as for any constant target.
* **FR-TSK-03 (Class presence):** `split_strategy: stratified` and the CV method `stratified_kfold` keep the class shares in every partition and fold. At the end of `validate` the training rows of every fold (or the Train partition) and the Test partition must contain both classes; otherwise the stage stops with `E-PRT-002`, naming the class and its row count. Classes are never merged or dropped.
* **FR-TSK-04 (Probabilities and class weights):** Classifiers are compared on the predicted probability of the positive class. Metrics that need a label use the threshold 0.5. Voting averages probabilities; stacking gives its meta-estimator probabilities from class-stratified inner folds; target encoding uses the encoder's binary mode.
  * `modeling.class_weight: balanced` multiplies each training row's weight by $n / (2 n_k)$, with $n$ the training rows and $n_k$ those of its class, computed on the training rows of each fold and of the final refit, on top of a declared `sample_weight`. An estimator without sample-weight support is `E-CFG-018`. Class weights never enter a metric. They shift the predicted probabilities, and the training report says so.

---

## 4. Data Ingestion & Variable Governance Requirements

* **FR-ING-01 (Sentinel Normalization):** Upon loading, all tokens listed in `ingestion.missing_sentinels` shall be coerced to canonical `np.nan` / `pd.NA` prior to type casting or range checks. Numeric sentinels also match their string form in text-based formats (e.g. `-999` matches the CSV tokens `"-999"` and `"-999.0"`). Header names are matched case-sensitively after trimming surrounding whitespace; duplicate column names in the file are `E-ING-008`. A file without data rows is `E-ING-007`.
* **FR-ING-02 (Temporal Leakage Firewall):** Governed by `specs/data/governance/temporal-leakage-policy.md`. Checked in the `validate` stage:
  * Any variable marked `acquisition_time: after_target` with `dependency != dependent` shall be **automatically stripped** from the modeling feature matrix $X$ (`I-LEAK-001`) and restricted solely to EDA diagnostics.
  * Any `independent` variable marked `acquisition_time: near_target` is a hard error (`E-LEAK-001`) unless `allow_near_target_in_training: true` is explicitly declared. When allowed, it is included in $X$ and raises `W-LEAK-001`.
  * Every `I-LEAK-*` / `W-LEAK-*` notice is listed in a dedicated **Leakage Audit Warning** block inside **all** Markdown reports (EDA, training, evaluation) and the inference audit.
  * Derived features inherit the latest acquisition time of their inputs and follow the same rules; a derived feature whose inputs include the target or an `after_target` variable is `E-LEAK-002` (FR-FE-03).
  * `exclude_from_training: true` on a variable or derived feature removes it from $X$; it is usually set through HITL overrides (FR-HITL-02) and has no effect on variables that are not features.
  * After stripping and exclusions, at least one feature (declared or derived) must remain in $X$ (`E-CFG-014`).
* **FR-ING-03 (Range Enforcement):** Variables with `min_value` and/or `max_value` defined shall be audited after sentinel normalization and before imputation. Out-of-range counts and percentages are logged per variable, and records are handled strictly according to `out_of_range_action` (`report_only`, `coerce_to_nan`, `clip_to_bounds`, or `drop_row`). Semantics per action: `specs/behavior/matrices/out-of-range-actions.csv`.
* **FR-ING-04 (Type Coercion):** Values are coerced to the declared type; anything that cannot be parsed becomes missing and is counted (`W-ING-003`):
  * `numerical`: `+inf`/`-inf` become missing and are counted separately (`W-ING-005`).
  * `boolean`: case-insensitive `true/false`, `t/f`, `yes/no`, `y/n`, `1/0` and native booleans.
  * `datetime`: parsed with the variable's `datetime_format`, else `ingestion.datetime_format`, else ISO 8601; naive values are interpreted in `ingestion.timezone`, aware values converted to it.
  * `ordinal`, and `categorical` with declared `categories`: values outside the declared categories become missing and are counted (`W-ING-006`).
* **FR-ING-05 (Primary-Key Integrity):** The primary key is the set of all variables of type `id` (composite when several). Exact-duplicate removal (`drop_exact_duplicates`) runs first. Then duplicate or null key values are `E-ING-005` when `ingestion.strict_pk: true`, or `W-ING-002` with the first occurrence kept when `false`. When no `id` variable is declared, the check is skipped (`I-ING-001`).
* **FR-ING-06 (Target Integrity):** Rows whose target is missing after sentinel normalization and range handling are dropped and counted (`W-ING-004`). If no rows remain after any cleaning step, the stage fails with `E-ING-007`. A constant target is `E-ING-009`. A target incompatible with its `target_transform` (`box-cox` with any value ≤ 0, `log1p` with any value ≤ −1) is `E-ING-011`. A target with fewer than 10 distinct values raises `W-ING-007` (regression may be inappropriate).
* **FR-ING-07 (Weights & Split Keys):** A `sample_weight` variable must be non-missing, finite and ≥ 0 with a positive sum (`E-ING-010`). When `split_strategy` is `group` or `temporal`, the `group_column` / `temporal_column` must have no missing values (`E-ING-013`).
* **FR-ING-08 (Categorical Cardinality):** For each `onehot`-encoded variable, the number of distinct Train+Val categories remaining after `rare_category_min_freq` grouping must not exceed `max_onehot_categories` (`E-ING-012`, suggesting rare grouping or `frequency`/`target` encoding).
* **FR-ING-09 (Validated Snapshot):** After ingestion, coercion and range handling, the validated dataset is persisted to `temp_parquet_dir` as `<run_id>-validated-data.parquet`, with dtypes derived from declared variable types. Ordinal variables become ordered categoricals in declared order.

---

## 5. Analytic & Visual EDA Requirements

### 5.0 Scope
EDA is descriptive and covers declared variables and derived features (FR-FE-05). **By default it analyses Train+Val rows only**, because partitions are fixed in `validate` (ADR-007): reviewers never see Test-set distributions before deciding on HITL overrides. `analytic_eda.include_test_rows: true` analyses all rows and raises `W-LEAK-002`. No statistic computed by the `eda` stage is ever consumed by training: every learned quantity used by a model is re-fitted on training rows only (FR-MOD-02).

### 5.1 Analytic EDA Rules
* **FR-EDA-01 (Missingness Triage):** Compute exact missing count and percentage per variable (after sentinel normalization and range handling) and classify each variable into one of three deterministic recommendations, exactly as tabulated in `specs/behavior/matrices/missingness-triage.csv`:
  * `keep_variable`: $\text{missing\_pct} \le \text{keep\_max\_pct}$
  * `analyze_imputation`: $\text{keep\_max\_pct} < \text{missing\_pct} \le \text{impute\_max\_pct}$
  * `drop_variable`: $\text{missing\_pct} > \text{impute\_max\_pct}$

  Recommendations are advisory; acting on them is a HITL decision (§2.4). `keep_max_pct` must not exceed `impute_max_pct` (`E-CFG-006`).
* **FR-EDA-02 (Composite Outlier Score):** For each numerical feature, compute binary outlier indicators $I_m(x_i) \in \{0, 1\}$ for each **enabled** method (`modified_z_score`: $|0.6745 (x_i - \text{median}) / \text{MAD}| > \text{threshold}$; `mean_std_z_score`: $|x_i - \mu| > \text{std\_multiplier} \cdot \sigma$; `tail_percentile`: $x_i < P_{\text{lower}}$ or $x_i > P_{\text{upper}}$) and combine them:
  $$S_i = \sum_{m \in M_{\text{enabled}}} w_m \cdot I_{m}(x_i), \quad \sum_{m \in M_{\text{enabled}}} w_m = 1.0 \pm 10^{-6}\ (\text{else } \texttt{E-CFG-005})$$
  Observations with $S_i \ge \text{combined\_score\_cutoff}$ are flagged as outliers. A feature with MAD = 0 or $\sigma$ = 0 contributes $I_m = 0$ for that method. `training_action` semantics:
  * `flag_only`: counts reported; no data changes.
  * `winsorize`: a pipeline step learns per-feature clip bounds (the outlier thresholds) **on the training rows of each fold only** and clips every partition with those learned bounds, so the same transformation is persisted in the bundle and applied at inference.
  * `drop_from_train`: rows flagged by thresholds learned on the training rows are removed from those training rows only; validation, test and inference rows are never dropped.
* **FR-EDA-03 (Continuous Target Diagnostics):** Evaluate the dependent variable for skewness, excess kurtosis, zero-inflation percentage, Shapiro-Wilk (n ≤ 5000) or D'Agostino-Pearson (n > 5000) normality p-values, and quantile-bin density over `quantile_bins` bins. Emit report warnings when a threshold is exceeded. If skewness exceeds `skewness_warning_threshold` and `target_transform` is `none`, emit an actionable recommendation naming a suitable transform (`log1p`/`box-cox` when the target is strictly positive, otherwise `yeo-johnson`).
* **FR-EDA-04 (Association & Multicollinearity):** Generate feature-to-target rankings (Pearson, Spearman, and Mutual Information seeded with `random_state`), feature-to-feature correlation (`correlation_method`) and, when `compute_vif: true`, VIF over numerical features, flagging pairs exceeding `high_corr_threshold` and features exceeding `vif_threshold`. Constant features are reported with null correlations instead of failing.
* **FR-EDA-05 (Outputs):** The `eda` stage writes `<run_id>-eda-report.md` and `<run_id>-eda-summary.parquet` (contract: `specs/data/contracts/eda-summary-schema.md`). The report states which partitions were analysed.

### 5.2 Visual EDA Rules
* **FR-VIS-01 (Controlled Combinations):** Only charts explicitly declared under `visual_eda.combinations` (`univariate`, `bivariate`, `multivariate`) shall be generated, preventing combinatorial explosion on wide datasets. Every referenced variable must be declared (`E-CFG-007`).
* **FR-VIS-02 (Type-Safety & Large-Scale Guardrails):** Validate variable types against the requested `plot_type` using `specs/behavior/matrices/plot-type-compatibility.csv`. An incompatible chart is skipped with `W-VIS-001`; a chart with fewer than 3 non-null points is skipped with `W-VIS-002`; neither stops the stage. When row count exceeds `max_plot_rows`, apply the chart's `large_data_fallback` from the matrix (`I-VIS-001`); subsamples, the jitter of strip layers and the confidence band of regression lines are drawn deterministically with `random_state`. Category axes and facets show at most the 12 most frequent categories, grouping the rest as `other`.
* **FR-VIS-03 (Uniform Layout Contract):** Every exported chart shall enforce `format`, `dpi`, `width_inches`, `height_inches`, `style`, and `color_palette` from `visual_eda.layout` and save as `<run_id>-<chart_slug>.<format>`. `chart_slug` is `<plot_type>-<variables joined by "-">`, lower-cased, with every character outside `[a-z0-9_-]` replaced by `_` and truncated to 100 characters (SEC-04); a numeric suffix `-2`, `-3`, … disambiguates collisions. Each chart is embedded in its report via a relative link with escaped alt text (SEC-08).

---

## 6. Partitioning, Preprocessing & Modeling Requirements

### 6.0 Feature Engineering (ADR-009)
* **FR-FE-01 (Declaration):** Derived features are declared in `feature_engineering.derived_features`, each with a unique `name`, an `operation`, ordered `inputs` and optional `params`, plus the per-feature preprocessing options of its output type (`imputation`, `scaler`, `encoding`, …, defaults from the variable-option matrix). Operations, arity, input and output types and parameters are defined in `specs/behavior/matrices/derived-feature-operations.csv`; violations are `E-CFG-019`. Inputs are declared variables or derived features defined **earlier** in the list (an input defined later, or a cycle, is `E-CFG-020`; an unknown input is `E-CFG-007`). Every derived feature is an `independent` feature of the model; its name must not collide with declared variables or other generated names (`E-CFG-007`).
* **FR-FE-02 (Computation inside the pipeline):** Derived features are computed by the first step of every model pipeline, before the `ColumnTransformer`. Stateful operations (`bin`, `group_mean`, `group_count`, plugins) are fitted on the training rows of each fold and on all Train+Val rows for the final refit, never on validation or Test rows. Invalid values (division by zero, logarithm of a value ≤ −1, square root of a negative value, non-finite plugin output) become missing and are counted (`W-FE-001`, over the rows the stage computes: Train+Val in `train`, Test in `evaluate`, the inference rows in `predict`), then imputed by the feature's imputer.
* **FR-FE-03 (Leakage inheritance):** A derived feature's acquisition time is the latest of its inputs' (`long_before_target` < `near_target` < `after_target`). An input that is the target or `after_target` is `E-LEAK-002`. A `near_target` result needs `allow_near_target_in_training: true` on the derived feature itself (`E-LEAK-001` / `W-LEAK-001`); an opt-in on an input does not carry over. `metadata` variables may be inputs (for example a grouping key) but are never features themselves.
* **FR-FE-04 (Plugin transformers):** `operation: plugin` uses a class from `feature_engineering.plugins_module` that follows `specs/data/contracts/feature-plugin.md`. In `validate`: module path inside the project root (`E-SEC-001`), module configured and importable (`E-PLG-005`), class present (`E-PLG-006`), scikit-learn interface and `params` binding (`E-PLG-007`). In `train`: output contract (`E-FE-001`), deterministic `transform` (`E-FE-002`) and serializability (`E-FE-003`). A plugin receives the training target in `fit` only when it declares `uses_target: true`, and never in `transform`. Each output becomes the feature `<name>__<output>`.
* **FR-FE-05 (Visibility):** Derived features appear in EDA (statistics computed by fitting the feature step on the analysed rows), may be referenced by charts, appear in the training report's Preprocessing section, can be excluded or re-configured through HITL overrides, have a training profile in the bundle for drift checks, and are listed in permutation importance under their own names.
* **FR-FE-06 (Self-contained bundles):** Bundles embed the plugin module's source and SHA-256 and register it from that copy before unpickling, so prediction never depends on the project's plugin file. Raw inputs are the only inference inputs; derived features are always recomputed.

### 6.1 Partitioning and Modeling
* **FR-MOD-01 (Isolated Partitioning, performed at the end of `validate`):**
  1. Split the validated dataset into **Train+Val** ($1 - \text{test\_size}$) and **Isolated Test** ($\text{test\_size}$) using `partitioning.split_strategy`:
     * `random`: uniform shuffle seeded by `random_state`.
     * `stratified_binned`: stratified on `stratify_bins` quantile bins of the target. Duplicate quantile edges are merged, and neighbouring bins are merged, from the lowest up, until each holds at least `2 × max(n_splits, 2)` rows and enough rows to appear on both sides of the split (at least `1 / min(fraction, 1 − fraction)`, where `fraction` is the share held out); a remainder joins the last bin. Only if fewer than 2 bins remain does the split fall back to `random` with `W-PRT-004`.
     * `stratified`: classification only; stratified on the class (FR-TSK-03).
     * `group`: `test_size` is the fraction of **groups** of `group_column` (type `group`); no group appears in more than one partition.
     * `temporal`: rows sorted by `temporal_column` (type `datetime`); the latest `test_size` fraction becomes Test; rows sharing a timestamp are never split across partitions.

     The Test partition is written once and **not read** again until the `evaluate` stage; EDA excludes it by default (§5.0).
  2. When `cv_strategy.enabled: false`, carve the **Validation** set (`validation_size` of Train+Val, same strategy) out of Train+Val. When `cv_strategy.enabled: true`, no separate validation set is created: folds are assigned within Train+Val (same bin-merging rule), recorded in a `_cv_fold` column of the train partition, and a non-zero `validation_size` raises `W-PRT-002`.
  3. Allowed split/CV combinations are defined in `specs/behavior/matrices/split-cv-compatibility.csv` (`E-CFG-008` / `W-PRT-001`). A partition or fold that would be empty, or fewer groups than required, is `E-PRT-001`. A declared `group` variable not used by the split or CV raises `W-PRT-003`.
  4. Persist `<run_id>-train.parquet`, `<run_id>-val.parquet` (only when CV is disabled), and `<run_id>-test.parquet` to `temp_parquet_dir`.
* **FR-MOD-02 (Leakage-Safe `ColumnTransformer` Pipeline):** Construct a scikit-learn `Pipeline` per model family whose first step computes derived features (FR-FE-02), followed by a `ColumnTransformer` where imputers, encoders (`OneHotEncoder(handle_unknown="ignore")`, `OrdinalEncoder` with the declared `categories` order and unknown values mapped to missing, `TargetEncoder` with internal cross-fitting, frequency encoding with unseen categories mapped to 0), rare-category grouping, datetime feature extractors, outlier winsorizers, and scalers fit strictly on training folds. Generated feature names follow `<variable>__<suffix>` (e.g. `event_timestamp__hour_sin`, `sensor_temp_c__missing`); a generated name colliding with a declared variable is `E-CFG-007`. Additional rules:
  * When `add_missing_indicators: true`, a binary `<variable>__missing` indicator is added for every feature with at least one missing value in the training rows.
  * Features with at most one distinct non-missing value in the training rows are dropped inside the pipeline and reported (`W-TRN-005`).
  * Variables with `imputation: drop` are excluded from $X$.
  * Wrap the estimator in `TransformedTargetRegressor` whenever `target_transform != "none"`; all reported predictions and metrics are on the original target scale.
  * `sample_weight` variables are passed to `fit` and to weighted metrics; `id`, `group`, `string` and `metadata` variables never enter $X$.
* **FR-MOD-03 (Baseline & Candidate Benchmarking):** Always train and evaluate `modeling.baseline` first. Train all enabled `single`, `voting`, and `stacking` candidates using identical CV folds or validation splits. A candidate that fails to fit on any fold, or produces a non-finite prediction, is excluded and reported (`W-TRN-001`); the same failure for the baseline is `E-TRN-001`. Stacking/voting ensembles reference other candidates by name (`E-CFG-007` if undeclared), use those candidates' tuned parameters when available, and fit their internal base estimators with inner CV on training data only. A candidate's `enabled` flag controls only whether it is trained and ranked on its own; an ensemble may still use a disabled candidate's definition as a base estimator.
* **FR-MOD-04 (Optuna Integration):** When `hyperparameter_tuning.enabled: true`, execute an Optuna study for every candidate listed in `search_spaces`, optimizing `primary_metric` across CV folds (or the validation set) using the configured `sampler` (seeded with `random_state`), `pruner` (fold scores reported as intermediate values), `n_trials`, and `timeout_seconds`; stopping by timeout before `n_trials` is `I-TRN-001`. Tuned parameters override the candidate's static `params`. When `false`, train candidates using their static `params` block. Because tuning and selection share the same folds, tuned candidates' selection scores are optimistically biased; this is documented in the rubric and mitigated by `min_baseline_lift_pct`.
* **FR-MOD-05 (Champion Promotion Rule):** Defined precisely in `specs/ai/evals/regression-metrics-rubric.md`:
  1. **Selection scores** are the mean across CV folds within Train+Val when CV is enabled, otherwise the validation-set score. **Test scores are never used for selection.**
  2. Metric direction comes from `specs/behavior/matrices/metric-direction.csv` (or `greater_is_better` for `custom:<name>` metrics).
  3. Rank enabled, successfully fitted candidates by `primary_metric`. Scores equal after rounding to 6 decimals are tied and broken by `tie_breaker_metric`; a remaining tie is broken by order of appearance in `modeling.candidates`.
  4. Compare only the top-ranked candidate with the baseline: $\text{lift\_pct} = 100 \cdot (M_{\text{base}} - M_{\text{cand}}) / |M_{\text{base}}|$ for lower-is-better metrics and $100 \cdot (M_{\text{cand}} - M_{\text{base}}) / |M_{\text{base}}|$ for higher-is-better metrics. Promote when $\text{lift\_pct} \ge \text{min\_baseline\_lift\_pct}$. If $|M_{\text{base}}| < 10^{-12}$, the lift is undefined and the candidate is promoted only if strictly better.
  5. Otherwise, or when no candidate fitted, the baseline is the champion. When a candidate is promoted with CV enabled and $|M_{\text{cand}} - M_{\text{base}}|$ is smaller than the standard deviation of the candidate's fold scores, `W-TRN-004` notes that the lift is within CV noise (the decision is unchanged). The decision and its inputs are recorded in the manifest (`promotion`) and the training report.
* **FR-MOD-06 (Final Refit):** After selection, the baseline, the champion and (with `save_all_candidates: true`) every other fitted candidate are **refitted on all Train+Val rows** with their final parameters, applying the same `training_action` and preprocessing rules. Only refitted pipelines are persisted: the baseline and champion bundles (a single bundle with role `baseline_champion` when they coincide) and, optionally, the other candidates. Per-fold scores go to `<run_id>-cv-metrics.parquet` (`specs/data/contracts/cv-metrics-schema.md`).
* **FR-MOD-07 (Naive Reference):** A naive predictor (the training mean, or the median when the primary metric is `mae`, `median_ae` or `mape`; for a classification task the weighted share of positive rows, used as every row's probability) is scored on the same folds as every model and reported. A champion whose selection score does not beat it raises `W-TRN-003`. The naive predictor is never persisted or promoted.

---

## 7. Evaluation, Custom Metrics & Diagnostics Requirements

* **FR-EVL-01 (Comprehensive Metrics Suite):** Compute all metrics listed in `evaluation.builtin_metrics` and `evaluation.custom_metrics` for both Baseline and Champion on: **Train+Val** (in-sample, from the refitted model), **CV/Validation** (selection scores from `train`), and **Isolated Test**. Rules:
  * When `evaluation.bootstrap.enabled: true`, report percentile bootstrap confidence intervals on the Test set at `confidence_level`, from `n_resamples` row resamples with replacement seeded by `random_state` (identical intervals across reruns). With fewer than 30 Test rows, intervals are omitted with `W-EVL-004`.
  * `mape` excludes rows where $y = 0$ and reports how many were excluded (`W-EVL-001`).
  * `adjusted_r2` uses the number of columns $p$ of the transformed feature matrix and is `NaN` with `W-EVL-005` when $n \le p + 1$.
  * When the champion's Test primary metric is worse than its selection score by more than `evaluation.degradation_warning_pct` percent (relative to $|$selection score$|$), raise `W-EVL-003` (possible overfitting or distribution shift).
  * Report the share of Test predictions outside the training target range (extrapolation).
* **FR-EVL-04 (Metric Definitions):** Every built-in metric is computed exactly as defined in `specs/ai/evals/metric-definitions.md` (regression) or `specs/ai/evals/classification-metric-definitions.md` (classification), including sample weighting (all metrics except `max_error` use the declared `sample_weight`), the `huber` threshold `evaluation.huber_delta`, and the cases where a metric is undefined. An undefined metric is reported as `NaN` with `W-EVL-006`; if it is the `primary_metric` or `tie_breaker_metric` on any fold or the validation set, selection fails with `E-TRN-002`.
* **FR-EVL-02 (Custom Metric Plugin Contract):** Any function referenced in `evaluation.custom_metrics` shall be dynamically imported from `paths.custom_metrics_module` and must adhere to the contract in `specs/data/contracts/custom-metric-plugin.md`:
  ```python
  def custom_metric(y_true: np.ndarray, y_pred: np.ndarray, **kwargs) -> float:
      ...
  ```
  Failure policy:
  * Checked in `validate` (hard fail): module path outside the project root (`E-SEC-001`), module missing or failing to import (`E-PLG-001`), function missing (`E-PLG-002`), signature unable to bind `(y_true, y_pred, **kwargs)` with the configured kwargs (`E-PLG-003`), or `custom:<name>` referencing an undeclared metric (`E-CFG-009`).
  * At compute time: an exception, non-scalar or non-finite result is `W-PLG-001` and the metric is reported as `NaN` — **unless** the metric is the `primary_metric` or `tie_breaker_metric`, in which case model selection cannot proceed and the stage fails with `E-PLG-004`.
* **FR-EVL-03 (Residual Diagnostics & Error Forensics):**
  * Persist full test-set predictions, raw residuals ($y - \hat{y}$), absolute errors, percentage errors, and target-quantile bin assignments for baseline and champion to `<run_id>-test-residuals.parquet` (`specs/data/contracts/test-residuals-schema.md`).
  * Generate mandatory diagnostic plots for the champion: **Actual vs. Predicted**, **Residuals vs. Predicted**, **Residual Distribution & Q-Q Plot**, and **Error Boxplot by Target Decile**.
  * Output a table of the `top_n_worst_errors` by absolute error (with `id` columns and the values of the 5 most important features) inside the Markdown evaluation report, with all values escaped (SEC-08).
  * When `compute_permutation_importance: true`, compute permutation importance on the Test set by permuting **raw input columns** through the full pipeline (seeded); when `compute_shap: true`, compute SHAP values for tree-based champions that have a SHAP explainer (LightGBM, XGBoost and CatBoost natively; scikit-learn trees through the optional `shap` package) and skip with `W-EVL-002` otherwise (including `NGBRegressor`, whose trees model distribution parameters).

---

## 8. Output Contract, Serialization & Inference Bundle

### 8.1 Naming & Directory Standards
All run artifacts shall use the run's `run_id` (`yyyy-mm-dd-HHMMSS`, UTC, §2.3) as filename prefix, regardless of which CLI invocation produced them. Every artifact is written atomically (temporary file in the same directory, then rename), so a crash never leaves a partially written file under a final name.

| Artifact Type | Target Directory | Filename Convention | Format |
| :--- | :--- | :--- | :--- |
| Run Manifest | `manifests_dir` | `<run_id>-run-manifest.json` | JSON (`run_manifest.schema.json`) |
| Run Lock | `manifests_dir` | `<run_id>.lock` (exists only while an invocation runs) | JSON |
| Daily Operational Log | `logs_dir` | `yyyy-mm-dd.log` (UTC date; appends per day) | JSON Lines (`performance-and-operations.md`) |
| Inference Audit Log | `logs_dir` | `<run_id>-inference-audit.json` | JSON (`predictions-schema.md`) |
| EDA Report | `reports_dir` | `<run_id>-eda-report.md` | GitHub-Flavored Markdown |
| Training Report | `reports_dir` | `<run_id>-training-report.md` | GitHub-Flavored Markdown |
| Evaluation Report | `reports_dir` | `<run_id>-evaluation-report.md` | GitHub-Flavored Markdown |
| Visual EDA & Diagnostic Plots | `figures_dir` | `<run_id>-<chart_slug>.<ext>` | Configurable (`png`/`svg`/`pdf`) |
| Validated Data, Partitions, EDA Summary, CV Metrics, Residuals, Predictions | `temp_parquet_dir` | `<run_id>-<dataset_name>.parquet` | Apache Parquet (Snappy) |
| Persisted Model Bundles | `models_dir` | `<run_id>-<model_name>.pkl` | Joblib self-contained bundle |
| Bundle Integrity Sidecar | `models_dir` | `<run_id>-<model_name>.pkl.sha256` | Hex SHA-256 of the `.pkl` bytes |

### 8.2 Self-Contained `.pkl` Model Bundle Contract
Each `.pkl` file saved to `models_dir` shall serialize the dictionary defined in `specs/data/contracts/model-bundle-schema.md`, containing:
1. `pipeline`: The complete fitted (refitted, FR-MOD-06) scikit-learn `Pipeline` (preprocessing + feature engineering + estimator + target inverse-transformer).
2. `input_schema`: Expected raw input columns (never derived features) with declared type, dtype, valid range, categories, `out_of_range_action` and a **training profile** (quantile edges and shares, category frequencies, missing share) used for inference validation and drift detection.
3. `metadata`: `run_id`, role, creation timestamp, frozen (merged) YAML config, dataset SHA-256 hash, training target range, engine and library versions, and selection-time scores.
4. `plugins`: the embedded source and SHA-256 of the feature plugin module, when one is configured (FR-FE-06).

A `.sha256` sidecar is written with every bundle and its hash is recorded in the manifest (SEC-01).

### 8.4 Report Contract
* **FR-RPT-01 (Report structure):** The EDA, training and evaluation reports follow `specs/data/contracts/report-structure.md`: a fixed title and header table, numbered sections with exact headings in a fixed order, fixed table columns, number formatting rules, and the closing **Leakage Audit Warning** and **Run Notices** sections. Every number in a report is derived from an artifact listed in the run manifest.

### 8.3 Inference Contract (`predict` stage)
* **FR-PRD-01 (Bundle integrity & compatibility):** Before unpickling, the bundle's SHA-256 must match its sidecar (missing bundle or sidecar: `E-PRD-001`; mismatch: `E-SEC-002`). A bundle `schema_version` the engine cannot read is `E-PRD-006` (FR-VER-03). Bundles are trusted code and must only be loaded from trusted storage (`specs/security/threat-models/model-bundle-and-plugin-loading.md`). A difference in the major or minor version of scikit-learn, or of the estimator's library, between bundle and runtime raises `W-PRD-006`.
* **FR-PRD-02 (Input validation):** The inference dataset is ingested with the training-time sentinel, coercion and timezone rules. An input without rows is `E-PRD-005`. Every column in `input_schema` must be present (`E-PRD-002`). A target column, if present, is ignored (`W-PRD-002`). Other columns not in `input_schema` follow `prediction.unknown_columns`: `ignore` (`W-PRD-001`) or `fail` (`E-PRD-003`). Categories unseen in training are counted per variable (`W-PRD-005`) and handled by the fitted encoders (FR-MOD-02).
* **FR-PRD-03 (Row preservation):** Every input row receives exactly one prediction, in input order. Out-of-range values follow the variable's `out_of_range_action`, except that `drop_row` is applied as `coerce_to_nan` at inference; affected counts are reported (`W-PRD-003`). A non-finite prediction is `E-PRD-004`.
* **FR-PRD-04 (Drift & extrapolation):** For every feature, the Population Stability Index between the inference data and the bundle's training profile is computed (numerical: training decile bins; categorical: training categories plus one bin for unseen values; a share of 0 is floored at $10^{-4}$). Features with PSI ≥ `prediction.drift_psi_warning` raise `W-PRD-004`. The share of predictions outside the training target range is reported (`I-PRD-001`).
* **FR-PRD-05 (Outputs):** `<run_id>-predictions.parquet` and `<run_id>-inference-audit.json` per `specs/data/contracts/predictions-schema.md`. Predictions are on the original target scale and equal what the training run's pipeline produces for the same rows.

---

## 9. Non-Functional Requirements & SDD Acceptance Criteria

### 9.1 Code Quality & Documentation Standards
* **NFR-CODE-01:** Every module, class, and function shall include full Python type annotations (`typing`), Google-style docstrings (Args, Returns, Raises), and structured module-level logging (zero `print()` statements). `mypy --strict` and `ruff` pass on `src/`.
* **NFR-CODE-02:** All configuration parsing shall be backed by strict Pydantic v2 models, generated from the JSON Schema (ADR-003) and extended with semantic validators, that report **all** violations at once with clear, human-readable messages naming the exact YAML key path and the error code.
* **NFR-REPRO:** See `specs/architecture/nfr/reproducibility-and-determinism.md`.
* **NFR-OPS / NFR-PERF:** See `specs/architecture/nfr/performance-and-operations.md` (atomic writes, locking, logging format, supported data envelope, time budgets).

### 9.2 Automated SDD Verification Suite
Before marking implementation complete, the codebase must pass an automated `pytest` suite verifying (each item is specified as executable scenarios in `specs/behavior/features/`):
1. **Schema Validation Test** (`config-validation.feature`): Invalid YAML types, negative DPI, or outlier weights not summing to `1.0` fail fast during `validate`.
2. **Temporal Leakage Test** (`leakage-prevention.feature`): Synthetic dataset containing an `after_target` variable perfectly correlated with $y$ ($r = 1.0$) confirms the variable is stripped from $X$ and never inflates model $R^2$.
3. **Partition Isolation Test** (`partitioning.feature`): Asserts zero index/ID overlap between Train, Validation, and Test `.parquet` files, and confirms imputers/scalers fit solely on Train.
4. **End-to-End Smoke & Determinism Test** (`reproducibility.feature`): Running `--stage all` twice with identical `random_state` on a synthetic dataset produces identical Test metrics to 6 decimal places, valid Markdown reports with non-broken relative image links, `.parquet` residuals, and loadable `.pkl` inference bundles.

All scenarios run against the deterministic synthetic dataset defined in `specs/data/contracts/synthetic-dataset.md`. Every step matches exactly one pattern of the step catalogue `specs/behavior/features/steps.md`; tag and setup-order conventions are defined in `specs/behavior/features/README.md`.

**Specification self-checks.** Independently of the implementation, `make spec-lint`, `make spec-diff` and `make test-contract` (`tools/validators/`, `tests/contract/`) verify breaking changes against the base branch (ADR-008) and that schemas are valid, fixtures pass or fail as intended, the reference configuration in §3 equals its fixture, every feature file parses, every decision table is well-formed, every error code is defined exactly once and used, every referenced spec path exists, and every requirement ID in this document is tagged on at least one scenario (requirement tags are allowed on scenarios only), every error code is positively asserted by a scenario, every step matches exactly one step-catalogue pattern, every configuration-only error code has an invalid fixture that fails for exactly that code (checked by the data-free rule oracle `tools/validators/config_semantics.py`), the configuration contract version stated here matches the reference configuration, the metric lists in the schema, `metric-direction.csv` and `metric-definitions.md` agree, and every estimator in the reference configuration is in the registry with an allowed role.

### 9.3 Security Requirements
Requirements `SEC-01` … `SEC-10` (bundle integrity, plugin path confinement, safe YAML loading, filename sanitization, secret-free artifacts, local-only paths, estimator allow-list, report escaping, safe spreadsheet parsing, embedded plugin code) are defined in `specs/security/threat-models/model-bundle-and-plugin-loading.md` and verified by `tests/security/`.

### 9.4 Specification Index

| Concern | Specification |
| :--- | :--- |
| Vocabulary | `specs/product/domain/glossary.md` |
| Config structure | `specs/data/schemas/pipeline_config.schema.json`; reference config `tests/fixtures/valid/pipeline_config.yaml` |
| Variable options & defaults | `specs/behavior/matrices/variable-option-compatibility.csv` |
| Supported estimators | `specs/behavior/matrices/estimator-registry.csv` |
| Feature engineering | ADR-009, `specs/behavior/matrices/derived-feature-operations.csv`, `specs/data/contracts/feature-plugin.md` |
| Metric formulas | `specs/ai/evals/metric-definitions.md` |
| Classification (decided, not implemented) | ADR-010, `specs/ai/evals/classification-metric-definitions.md` |
| Report layout | `specs/data/contracts/report-structure.md` |
| Versioning & compatibility | ADR-008, `make spec-diff` |
| HITL overrides | `specs/data/schemas/hitl_overrides.schema.json`, ADR-006 |
| Run manifest | `specs/data/schemas/run_manifest.schema.json`, ADR-005 |
| Errors & warnings | `specs/behavior/matrices/error-policy.csv` |
| Decision tables | `specs/behavior/matrices/` (missingness, out-of-range actions, plot compatibility, split/CV compatibility, metric direction, variable options, estimator registry, derived-feature operations) |
| Stage lifecycle | `specs/behavior/state-machines/pipeline-lifecycle.md` |
| Artifact contracts | `specs/data/contracts/` (model bundle, EDA summary, CV metrics, test residuals, predictions, custom-metric plugin, feature plugin, synthetic dataset, report structure) |
| Leakage governance | `specs/data/governance/temporal-leakage-policy.md`, ADR-001, ADR-007 |
| Promotion rule | `specs/ai/evals/regression-metrics-rubric.md` |
| Architecture decisions | `specs/architecture/adr/` (ADR-001 … ADR-010) |
| Non-functional requirements | `specs/architecture/nfr/` (reproducibility, performance and operations) |
| Security | `specs/security/threat-models/model-bundle-and-plugin-loading.md` |
| Executable behavior | `specs/behavior/features/*.feature`, conventions in `specs/behavior/features/README.md` |
