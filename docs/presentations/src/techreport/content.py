"""Phase diagrams, YAML excerpts (verbatim from the reference configuration) and commands."""

CLI = "python -m ml_cycle.cli --config pipeline_config.yaml"

R, O, G, MO, S, B, GR, CY = "ternred", "ternorange", "terngray", "midorange", "steel", "darkblue", "tgreen", "tcyan"


def blocks(yaml_block, shell_block, code_block, flow):
    b = {}

    # ---------------------------------------------------------------- flows
    b["FLOW_LIFECYCLE"] = flow([
        ("1 · Validate", ["configuration rules", "ingest \\& clean", "snapshot", "fix partitions"], R),
        ("2 · EDA", ["Train+Val rows only", "data quality", "statistics", "declared charts"], R),
        ("3 · Review", ["human decisions", "allow-listed", "overrides file"], MO),
        ("4 · Train", ["leakage-safe pipelines", "benchmark \\& tune", "promote champion", "refit \\& persist"], R),
        ("5 · Evaluate", ["first read of Test", "metrics \\& intervals", "residuals", "explainability"], R),
        ("6 · Predict", ["verified bundle", "every row scored", "drift \\& audit"], O),
    ])
    b["FLOW_INTAKE"] = flow([
        ("Intake workbook", ["generated from the", "configuration schema"], G),
        ("Data owner fills it", ["dataset profile, one", "row per column, every", "key with defaults"], O),
        ("Convert", ["\\texttt{intake\\_to\\_config.py}", "writes the YAML"], MO),
        ("Rule check", ["every configuration", "rule is applied", "to the result"], R),
        ("pipeline\\_config.yaml", ["ready for", "\\texttt{--stage validate}"], S),
    ])
    b["FLOW_VALIDATE"] = flow([
        ("Load config", ["YAML 1.2 safe loader", "duplicate keys", "rejected"], S),
        ("Check rules", ["schema, semantics,", "leakage, plugins,", "writable outputs"], R),
        ("Ingest", ["csv / parquet / xlsx", "sentinels to missing", "type coercion"], R),
        ("Clean \\& check", ["ranges, primary key,", "target integrity,", "weights, cardinality"], R),
        ("Snapshot", ["validated data", "Parquet, typed", "dataset SHA-256"], MO),
        ("Partition", ["Train / Val or folds", "and sealed Test", "written once"], O),
    ])
    b["FLOW_EDA"] = flow([
        ("Load Train+Val", ["hash verified", "Test excluded", "by default"], S),
        ("Missingness", ["triage per variable", "keep / analyse /", "drop"], R),
        ("Outliers", ["three methods", "weighted composite", "score"], R),
        ("Target", ["skew, kurtosis,", "zero inflation,", "normality"], R),
        ("Association", ["Pearson, Spearman,", "mutual information,", "correlation, VIF"], MO),
        ("Charts \\& report", ["declared charts only", "summary Parquet", "8-section report"], O),
    ])
    b["FLOW_REVIEW"] = flow([
        ("Read EDA report", ["findings and", "recommendations"], S),
        ("Decide", ["exclusions, imputation,", "outlier action,", "candidates"], MO),
        ("Write overrides", ["separate YAML file", "allow-listed keys", "only"], O),
        ("train starts", ["reads the file", "matches names", "merges"], R),
        ("Re-validate", ["full rule set on", "merged configuration"], R),
        ("Audit trail", ["key / before / after", "manifest + report", "frozen in bundle"], G),
    ])
    b["FLOW_FE"] = flow([
        ("Declare", ["name, operation,", "ordered inputs,", "params"], S),
        ("Validate", ["catalogue rules", "order, no cycles", "leakage inheritance"], R),
        ("Fit", ["on training rows", "of each fold only"], R),
        ("Transform", ["any partition or", "inference batch"], MO),
        ("Embed", ["plugin source + hash", "inside every bundle"], O),
    ])
    b["FLOW_TRAIN"] = flow([
        ("Prepare", ["overrides merged", "partitions / folds", "hash-verified"], S),
        ("Preprocess", ["fit per fold on", "training rows only", "shared by models"], R),
        ("Benchmark", ["naive, baseline and", "candidates on", "identical folds"], R),
        ("Tune", ["Optuna study per", "search space", "seeded, time-boxed"], MO),
        ("Promote", ["rank by primary", "metric; lift vs", "baseline threshold"], O),
        ("Refit \\& persist", ["all Train+Val rows", "bundles + SHA-256", "CV metrics, report"], R),
    ], loop=(3, 2, "tuned params re-benchmarked"))
    b["FLOW_EVAL"] = flow([
        ("Verify", ["bundle SHA-256", "schema version", "plugin hash"], S),
        ("Score", ["Train+Val, CV and", "Test for baseline", "and champion"], R),
        ("Intervals", ["seeded percentile", "bootstrap on Test"], R),
        ("Residuals", ["four diagnostic plots", "worst errors table"], MO),
        ("Explain", ["permutation", "importance; SHAP", "for tree models"], O),
        ("Report", ["residuals Parquet", "evaluation report"], G),
    ])
    b["FLOW_PREDICT"] = flow([
        ("Verify bundle", ["sidecar SHA-256", "schema version", "library versions"], S),
        ("Ingest", ["training-time rules", "frozen in bundle"], R),
        ("Check inputs", ["required columns", "target ignored", "unknown columns"], R),
        ("Score", ["every row once", "in input order"], MO),
        ("Audit", ["PSI drift, unseen", "categories,", "extrapolation"], O),
        ("Outputs", ["predictions Parquet", "inference audit", "JSON"], G),
    ])
    b["FLOW_NEXT"] = flow([
        ("1 · Pilot dataset", ["first real use case;", "data owner fills the", "intake workbook"], R),
        ("2 · Review cycle", ["agree who reviews", "EDA and signs off", "overrides"], R),
        ("3 · Measure", ["time validate, eda,", "predict on target", "hardware"], MO),
        ("4 · Operate", ["trusted storage and", "promotion process", "for bundles"], O),
        ("5 · Template", ["reuse pilot config", "and review notes", "for next datasets"], G),
    ])

    # --------------------------------------------------------- YAML excerpts
    b["Y_PROJECT"] = yaml_block('''
project:
  config_version: "2.6" # Configuration contract version (E-CFG-015 if unsupported)
  name: "agnostic_regression_cycle"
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
''')
    b["Y_INGEST"] = yaml_block('''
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
''')
    b["Y_VARIABLES"] = yaml_block('''
variables:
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

  - name: "post_inspection_notes"
    type: "string"
    dependency: "metadata"
    acquisition_time: "after_target" # Never part of X

  - name: "target_yield"
    type: "numerical"
    dependency: "dependent"
    acquisition_time: "after_target"
    out_of_range_action: "drop_row"
    target_transform: "yeo-johnson" # none | log1p | box-cox | yeo-johnson
''', "pipeline_config.yaml — variables (excerpt)")
    b["Y_PARTITION"] = yaml_block('''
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
''')
    b["Y_EDA"] = yaml_block('''
analytic_eda:
  include_test_rows: false # false = EDA never sees the Test partition (ADR-007)
  missingness:
    keep_max_pct: 5.0     # <= 5%: keep_variable
    impute_max_pct: 40.0  # (5%, 40%]: analyze_imputation; > 40%: drop_variable
    add_missing_indicators: true
  outlier_detection:
    methods:              # weights of ENABLED methods must sum to 1.0 (E-CFG-005)
      modified_z_score: {enabled: true, threshold: 3.5, weight: 0.40}
      mean_std_z_score: {enabled: true, std_multiplier: 3.0, weight: 0.25}
      tail_percentile: {enabled: true, lower_percentile: 1.5, upper_percentile: 97.0, weight: 0.35}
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
''', "pipeline_config.yaml — analytic EDA (method blocks shown in flow style)")
    b["Y_VISUAL"] = yaml_block('''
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
    bivariate:
      - x: "sensor_temp_c"
        y: "target_yield"
        plot_type: "scatter_reg"
    multivariate:
      - x: "sensor_temp_c"
        y: "target_yield"
        hue: "service_tier"
        plot_type: "faceted_scatter"
''', "pipeline_config.yaml — visual EDA (excerpt)")
    b["Y_HITLPATH"] = yaml_block('''
paths:
  # hitl_overrides: "config/hitl_overrides.yaml"     # Optional; read at the start of the train stage
''')
    b["Y_FE"] = yaml_block('''
feature_engineering: # Derived features, computed inside the model pipeline (ADR-009)
  plugins_module: "plugins/feature_transformers.py" # Must resolve inside the project root
  derived_features:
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
      plugin_class: "GroupDeviation"
      inputs: ["sensor_temp_c", "service_tier"]
      params: {min_count: 5}
      outputs: [{name: "deviation", type: "numerical"}]
''')
    b["Y_MODELING"] = yaml_block('''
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
    - name: "stacked_ensemble"
      enabled: true
      type: "stacking"
      base_estimators: ["random_forest", "lightgbm_reg", "xgboost_reg"]
      meta_estimator:
        estimator: "RidgeCV"
      passthrough: false
''', "pipeline_config.yaml — modeling (excerpt)")
    b["Y_TUNING"] = yaml_block('''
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
''', "pipeline_config.yaml — hyperparameter tuning (excerpt)")
    b["Y_EVAL"] = yaml_block('''
evaluation:
  builtin_metrics: ["rmse", "mse", "mae", "median_ae", "r2", "adjusted_r2",
                    "mape", "smape", "explained_variance", "max_error"]
  custom_metrics:
    - name: "business_asymmetric_loss"
      function: "asymmetric_underprediction_penalty"
      greater_is_better: false
      kwargs:
        under_weight: 2.5
        over_weight: 1.0
  degradation_warning_pct: 20.0 # W-EVL-003 if Test is this much worse than the selection score
  huber_delta: 1.0 # Huber loss threshold in target units
  bootstrap:
    enabled: true
    n_resamples: 1000
    confidence_level: 0.95
  residual_diagnostics:
    top_n_worst_errors: 25
    compute_permutation_importance: true
    compute_shap: false
''', "pipeline_config.yaml — evaluation (metric list shown in flow style)")
    b["Y_PREDICT"] = yaml_block('''
prediction:
  # model_bundle: "artifacts/models/2026-11-13-183500-random_forest.pkl" # or --model
  # input_data: "data/inference/new_batch.csv"                          # or --input
  unknown_columns: "ignore" # ignore (W-PRD-001) | fail (E-PRD-003)
  drift_psi_warning: 0.25 # W-PRD-004 per feature whose PSI vs the training profile reaches this
''')

    # -------------------------------------------------------------- commands
    b["C_INSTALL"] = shell_block([
        "# Install the engine at the versions pinned in constraints.txt",
        'pip install -c constraints.txt -e ".[dev]"',
        "# Show the command-line help (exit code 0)",
        "python -m ml_cycle.cli --help",
    ], "Installation")
    b["C_INTAKE"] = shell_block([
        "# Workbook -> configuration (checked against every configuration rule)",
        "python tools/scripts/intake_to_config.py filled.xlsx -o pipeline_config.yaml",
        "# Configuration -> pre-filled workbook (the other direction)",
        "python tools/scripts/intake_to_config.py --prefill pipeline_config.yaml -o filled.xlsx",
    ], "Configuration intake")
    b["C_ALL"] = shell_block([
        "# Whole lifecycle in one run: validate -> eda -> train -> evaluate",
        f"{CLI} --stage all",
        "# Staged run with a human review between eda and train",
        f"{CLI} --stage eda",
        f"{CLI} --stage train --run-id <RUN_ID>",
        f"{CLI} --stage evaluate --run-id <RUN_ID>",
        "# Score new data with a persisted bundle (separate inference run)",
        f"{CLI} --stage predict \\",
        "  --model artifacts/models/<RUN_ID>-<model>.pkl --input data/inference/new_batch.csv",
    ], "Command lines per stage")
    b["C_VALIDATE"] = shell_block([
        "# New run: configuration checks, ingestion, snapshot and partitions",
        f"{CLI} --stage validate",
        "# Exit code 0 = passed (warnings allowed), 1 = E-* error, 2 = usage error",
    ], "Phase 1 — validate")
    b["C_EDA"] = shell_block([
        "# New run (validate -> eda)",
        f"{CLI} --stage eda",
        "# Or continue a run whose validate stage completed",
        f"{CLI} --stage eda --run-id <RUN_ID>",
    ], "Phase 2 — eda")
    b["C_REVIEW"] = shell_block([
        "# 1. Run validate + eda; note the run_id printed and used as file prefix",
        f"{CLI} --stage eda",
        "# 2. Reviewer reads artifacts/reports/<RUN_ID>-eda-report.md",
        "#    and writes the file named in paths.hitl_overrides",
        "# 3. Continue the same run; the overrides file is read now",
        f"{CLI} --stage train --run-id <RUN_ID>",
    ], "Phase 3 — human review")
    b["C_TRAIN"] = shell_block([
        "# Continue a run (validate completed; eda completed or skipped)",
        f"{CLI} --stage train --run-id <RUN_ID>",
        "# Or a new run: validate -> train, eda recorded as skipped",
        f"{CLI} --stage train",
    ], "Phase 4 — train")
    b["C_EVAL"] = shell_block([
        "# Requires --run-id: evaluate always continues a run whose train completed",
        f"{CLI} --stage evaluate --run-id <RUN_ID>",
    ], "Phase 5 — evaluate")
    b["C_PREDICT"] = shell_block([
        "# Bundle and data from the command line ...",
        f"{CLI} --stage predict \\",
        "  --model artifacts/models/<RUN_ID>-<model>.pkl \\",
        "  --input data/inference/new_batch.csv",
        "# ... or from prediction.model_bundle / prediction.input_data",
        f"{CLI} --stage predict",
    ], "Phase 6 — predict")

    # ------------------------------------------------------------- code
    b["CODE_PLUGIN"] = code_block('''
class GroupDeviation(BaseEstimator, TransformerMixin):
    """Value minus the training mean of its group."""

    def __init__(self, min_count: int = 1) -> None:
        self.min_count = min_count

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "GroupDeviation":
        value, group = X.columns
        stats = X.groupby(group, observed=True)[value].agg(["mean", "count"])
        self.overall_mean_ = float(X[value].mean())
        self.group_means_ = stats.loc[stats["count"] >= self.min_count, "mean"].to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        value, group = X.columns
        means = X[group].map(self.group_means_).astype(float).fillna(self.overall_mean_)
        return pd.DataFrame({"deviation": X[value] - means}, index=X.index)
''', "plugins/feature_transformers.py — feature plugin contract example")
    b["CODE_METRIC"] = code_block('''
def asymmetric_underprediction_penalty(
    y_true: np.ndarray, y_pred: np.ndarray, *, under_weight: float = 2.0, over_weight: float = 1.0
) -> float:
    """Mean absolute error with under-predictions weighted more heavily."""
    residual = y_true - y_pred
    weights = np.where(residual > 0, under_weight, over_weight)
    return float(np.mean(weights * np.abs(residual)))
''', "plugins/custom_metrics.py — custom metric contract example")
    b["CODE_AUDIT"] = code_block('''
{
  "run_id": "2026-11-20-091500",
  "created_at": "2026-11-20T09:15:03+00:00",
  "model_bundle": "artifacts/models/2026-11-13-183500-random_forest.pkl",
  "model_bundle_sha256": "<64 hex>",
  "source_run_id": "2026-11-13-183500",
  "input_data": "data/inference/new_batch.csv",
  "input_sha256": "<64 hex>",
  "rows_in": 1200,
  "rows_scored": 1200,
  "ignored_columns": ["post_inspection_notes", "target_yield"],
  "missing_values": {"sensor_temp_c": 14},
  "out_of_range": {"sensor_temp_c": {"count": 3, "action": "coerce_to_nan"},
                   "near_event_pressure": {"count": 1, "action": "clip_to_bounds"}},
  "leakage_audit": [{"variable": "near_event_pressure", "acquisition_time": "near_target",
                     "code": "W-LEAK-001"}],
  "unseen_categories": {"region_code": 5},
  "drift": {"sensor_temp_c": {"psi": 0.31, "warning": true},
            "region_code": {"psi": 0.02, "warning": false}},
  "extrapolation_share": 0.004,
  "versions": {"bundle": {"scikit-learn": "1.5.2"}, "runtime": {"scikit-learn": "1.5.2"}},
  "warnings": ["W-PRD-001", "W-PRD-002", "W-PRD-003", "W-PRD-004", "W-PRD-005"],
  "notices": ["I-PRD-001"]
}
''', "<run_id>-inference-audit.json — contract example (values illustrative, from the contract)")
    b["CODE_LOG"] = code_block('''
{"ts": "2026-11-19T14:03:22.418Z", "level": "WARNING", "run_id": "2026-11-19-140301",
 "stage": "validate", "code": "W-ING-003",
 "message": "2 values of sensor_temp_c could not be parsed and were set to missing",
 "context": {"variable": "sensor_temp_c", "count": 2}}
''', "logs/yyyy-mm-dd.log — one JSON Lines event (contract example, wrapped for print)")
    b["CODE_TREE"] = code_block('''
artifacts/
├── manifests/  <run_id>-run-manifest.json     <run_id>.lock (only while running)
├── temp/       <run_id>-validated-data.parquet
│               <run_id>-train.parquet  <run_id>-val.parquet (CV off)  <run_id>-test.parquet
│               <run_id>-eda-summary.parquet   <run_id>-cv-metrics.parquet
│               <run_id>-test-residuals.parquet   <run_id>-predictions.parquet
├── reports/    <run_id>-eda-report.md  <run_id>-training-report.md  <run_id>-evaluation-report.md
├── figures/    <run_id>-<chart_slug>.png   (declared charts + 4 diagnostic plots)
└── models/     <run_id>-<model>.pkl  +  <run_id>-<model>.pkl.sha256
logs/           yyyy-mm-dd.log (JSON Lines, UTC)   <run_id>-inference-audit.json
''', "Artifact layout of one run (paths from the reference configuration)")
    return b
