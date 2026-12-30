"""Generate the configuration intake workbook (assets/pipeline_config_intake_template.xlsx).

The workbook is a questionnaire that a data owner fills in once a dataset exists. It collects
everything needed to write ``pipeline_config.yaml`` (spec §3): one sheet per top-level section
of the configuration with one row per key, a column dictionary for ``variables``, tables for the
repeated entries (derived features, charts, candidates, search spaces, custom metrics) and a
dataset profile with the business context.

Every row is derived from ``specs/data/schemas/pipeline_config.schema.json`` (the source of truth,
ADR-003): types, required keys, defaults, allowed values and bounds come from the schema, the
estimator list from ``specs/behavior/matrices/estimator-registry.csv``; only the explanatory text
below is written by hand. Regenerate after any schema change:

    python tools/generators/make_intake_template.py           # write the workbook
    python tools/generators/make_intake_template.py --check   # verify it covers the schema

``--check`` (also run by tests/contract/test_intake_template.py) fails when a schema key has no
row or column in the workbook, when a key has no description here, or when the workbook was
generated from a different schema.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Protection, Side
from openpyxl.utils import get_column_letter, quote_sheetname
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.worksheet.worksheet import Worksheet

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "specs/data/schemas/pipeline_config.schema.json"
REGISTRY = ROOT / "specs/behavior/matrices/estimator-registry.csv"
SPEC = ROOT / "specs/agnostic_regression_ml_lifecycle_specification.md"
OUTPUT = ROOT / "assets/pipeline_config_intake_template.xlsx"

# --------------------------------------------------------------------------------------------
# Hand-written text. Keys are YAML paths: `a.b` for mappings, `[]` for list items, `<candidate>`
# and `<param>` for user-chosen mapping keys. Every schema path needs a description (--check).
# --------------------------------------------------------------------------------------------

DESCRIPTIONS: dict[str, str] = {
    # project
    "project": "Run identity and global settings.",
    "project.config_version": "Configuration contract version this file targets (major.minor). Use the version printed on the Instructions sheet.",
    "project.name": "Short project name; it becomes part of artifact file names.",
    "project.description": "Free-text description of the project, shown in the reports.",
    "project.task_type": "Kind of prediction: regression (a number) or binary (one of two classes). Never guessed from the data.",
    "project.random_state": "Seed for every random step (splits, CV folds, estimators, tuning, bootstrap). Keep it fixed for reproducible runs.",
    "project.execution_mode": "Stage(s) to run when the CLI is called without --stage. 'all' runs validate, eda, train and evaluate.",
    # paths
    "paths": "File locations. Relative paths resolve against the folder that contains the YAML file (FR-CFG-01); URLs are rejected (SEC-06).",
    "paths.input_data": "Training dataset file (csv, parquet or xlsx).",
    "paths.output_root": "Root folder for every artifact of the run.",
    "paths.reports_dir": "Folder for the Markdown reports (EDA, training, evaluation).",
    "paths.models_dir": "Folder for the model bundles (.pkl plus integrity sidecar).",
    "paths.figures_dir": "Folder for the EDA and evaluation charts.",
    "paths.temp_parquet_dir": "Folder for the validated snapshot and the Train/Val/Test partitions (Parquet).",
    "paths.manifests_dir": "Folder for the run manifests (one JSON per run).",
    "paths.logs_dir": "Folder for the daily JSON Lines logs.",
    "paths.custom_metrics_module": "Python file that defines the functions named in evaluation.custom_metrics.",
    "paths.hitl_overrides": "Human-in-the-loop overrides YAML, read at the start of the train stage (spec §2.4, ADR-006).",
    # ingestion
    "ingestion": "How the dataset file is read and cleaned.",
    "ingestion.file_format": "Format of paths.input_data.",
    "ingestion.csv_options": "Options for CSV files.",
    "ingestion.csv_options.delimiter": "Single-character field separator.",
    "ingestion.csv_options.encoding": "Text encoding of the file (for example utf-8, latin-1, cp1252).",
    "ingestion.csv_options.decimal": "Single-character decimal separator (use ',' for European number formats).",
    "ingestion.xlsx_options": "Options for Excel files.",
    "ingestion.xlsx_options.sheet_name": "Sheet to read: its name, or its 0-based position.",
    "ingestion.missing_sentinels": "Values that mean 'missing' in the file (for example NA, N/A, -999). They become missing before type coercion and range checks (FR-ING-01).",
    "ingestion.strict_schema": "true: a dataset column that is not declared under variables is an error. false: it is ignored with a warning.",
    "ingestion.strict_pk": "true: duplicate or null primary keys (the set of id variables) are error E-ING-005. false: warning W-ING-002 and the first occurrence is kept.",
    "ingestion.drop_exact_duplicates": "Remove rows that are exact duplicates before the primary-key check.",
    "ingestion.datetime_format": "Default strptime format for datetime columns, e.g. %Y-%m-%d %H:%M:%S. Blank = ISO 8601. A variable's own datetime_format wins.",
    "ingestion.timezone": "IANA time zone (e.g. UTC, Europe/Madrid). Naive datetimes are read in this zone; aware ones are converted to it.",
    # variables
    "variables": "One entry per dataset column used by the pipeline (at least 2: the target and one feature). Fill the Column_Dictionary sheet.",
    "variables[].name": "Column name exactly as in the file (case-sensitive).",
    "variables[].description": "Business meaning of the column.",
    "variables[].type": "Semantic type. Decides which options apply (variable-option-compatibility.csv). id = primary key, group = grouping key for group splits, sample_weight = row weight.",
    "variables[].dependency": "dependent = the target (exactly one; numerical for regression, categorical or boolean for a binary task). independent = candidate feature. metadata = kept for reference, never a feature.",
    "variables[].acquisition_time": "When the value becomes known relative to the target: long_before_target (safe), near_target (leakage risk, needs opt-in), after_target (never a feature).",
    "variables[].allow_near_target_in_training": "Explicit opt-in to use a near_target feature in training (W-LEAK-001). Without it, a near_target independent variable is E-LEAK-001.",
    "variables[].exclude_from_training": "true removes this feature from the model inputs (FR-ING-02). Usually set later through HITL overrides.",
    "variables[].extract_features": "Calendar features generated from a datetime column (comma-separated).",
    "variables[].min_value": "Lowest valid value (numerical only).",
    "variables[].max_value": "Highest valid value (numerical only).",
    "variables[].out_of_range_action": "What to do with values outside min_value/max_value (out-of-range-actions.csv).",
    "variables[].imputation": "How missing values are filled, learned on training rows only. Blank = default for the type (numerical/datetime: median; others: most_frequent). drop = exclude the variable.",
    "variables[].fill_value": "Value used when imputation is constant.",
    "variables[].scaler": "Scaling applied to the feature (numerical, ordinal and datetime-derived only).",
    "variables[].categories": "Allowed category values (comma-separated). Required for ordinal, in rank order (lowest first). Optional for categorical; other values become missing.",
    "variables[].encoding": "Encoding of a categorical feature.",
    "variables[].rare_category_min_freq": "Categories with a training share below this fraction (0-1) are grouped into one 'rare' category.",
    "variables[].max_onehot_categories": "Upper bound on distinct Train+Val categories for onehot encoding; above it is E-ING-012.",
    "variables[].datetime_format": "strptime format for this column; overrides ingestion.datetime_format.",
    "variables[].target_transform": "Transform of the target during training; predictions and metrics stay on the original scale. box-cox needs a strictly positive target.",
    "variables[].positive_class": "The class the model looks for (for example 'fail'), one of the two categories of a categorical target.",
    # feature engineering
    "feature_engineering": "Project-specific derived features computed inside the model pipeline (ADR-009). Fill the Derived_Features sheet.",
    "feature_engineering.plugins_module": "Python file with plugin transformer classes (feature-plugin.md).",
    "feature_engineering.derived_features": "Ordered list of derived features; inputs must be declared variables or features defined earlier in the list.",
    "feature_engineering.derived_features[].name": "Name of the new feature (letters, digits, '_' and '-').",
    "feature_engineering.derived_features[].description": "What the feature represents.",
    "feature_engineering.derived_features[].operation": "Operation (derived-feature-operations.csv lists arity, input types and parameters).",
    "feature_engineering.derived_features[].inputs": "Input columns in order (comma-separated).",
    "feature_engineering.derived_features[].params": "Operation parameters as a YAML mapping, e.g. {n_bins: 5, strategy: quantile}.",
    "feature_engineering.derived_features[].allow_near_target_in_training": "Opt-in when an input is near_target; an opt-in on an input does not carry over (FR-FE-03).",
    "feature_engineering.derived_features[].exclude_from_training": "true removes this derived feature from the model inputs.",
    "feature_engineering.derived_features[].imputation": "Imputation of the feature's output (default from its output type).",
    "feature_engineering.derived_features[].fill_value": "Value used when imputation is constant.",
    "feature_engineering.derived_features[].scaler": "Scaler of the feature's output.",
    "feature_engineering.derived_features[].encoding": "Encoding of a categorical output.",
    "feature_engineering.derived_features[].rare_category_min_freq": "Rare-category grouping threshold (0-1) for a categorical output.",
    "feature_engineering.derived_features[].max_onehot_categories": "Onehot cardinality bound for a categorical output.",
    "feature_engineering.derived_features[].plugin_class": "Class name in plugins_module (operation plugin only).",
    "feature_engineering.derived_features[].outputs": "Plugin outputs, written as name:type pairs separated by ';' (e.g. dev:numerical; band:categorical). Each becomes the feature <name>__<output>.",
    "feature_engineering.derived_features[].outputs[].name": "Output name.",
    "feature_engineering.derived_features[].outputs[].type": "Output type.",
    "feature_engineering.derived_features[].uses_target": "The plugin receives the training target in fit (never in transform).",
    # analytic eda
    "analytic_eda": "Statistical EDA settings (spec §5.1).",
    "analytic_eda.include_test_rows": "false keeps the Test set unseen by reviewers too (ADR-007). true analyses all rows and raises W-LEAK-002.",
    "analytic_eda.missingness": "Missingness triage thresholds (missingness-triage.csv).",
    "analytic_eda.missingness.keep_max_pct": "At or below this % missing a variable is kept as is.",
    "analytic_eda.missingness.impute_max_pct": "Up to this % missing the variable is imputed; above it, it is recommended for exclusion. Must be >= keep_max_pct.",
    "analytic_eda.missingness.add_missing_indicators": "Add a <variable>__missing indicator for every feature with missing training values.",
    "analytic_eda.outlier_detection": "Composite outlier score from up to three detectors.",
    "analytic_eda.outlier_detection.methods": "Detectors; the weights of the enabled ones must sum to 1.0 (E-CFG-005).",
    "analytic_eda.outlier_detection.methods.modified_z_score": "Median/MAD based detector (robust).",
    "analytic_eda.outlier_detection.methods.modified_z_score.enabled": "Use this detector.",
    "analytic_eda.outlier_detection.methods.modified_z_score.threshold": "Modified z-score above which a value is an outlier.",
    "analytic_eda.outlier_detection.methods.modified_z_score.weight": "Weight in the combined score (0-1).",
    "analytic_eda.outlier_detection.methods.mean_std_z_score": "Mean/standard-deviation detector.",
    "analytic_eda.outlier_detection.methods.mean_std_z_score.enabled": "Use this detector.",
    "analytic_eda.outlier_detection.methods.mean_std_z_score.std_multiplier": "Number of standard deviations from the mean that marks an outlier.",
    "analytic_eda.outlier_detection.methods.mean_std_z_score.weight": "Weight in the combined score (0-1).",
    "analytic_eda.outlier_detection.methods.tail_percentile": "Percentile-tail detector.",
    "analytic_eda.outlier_detection.methods.tail_percentile.enabled": "Use this detector.",
    "analytic_eda.outlier_detection.methods.tail_percentile.lower_percentile": "Values below this percentile are outliers (0-50).",
    "analytic_eda.outlier_detection.methods.tail_percentile.upper_percentile": "Values above this percentile are outliers (50-100).",
    "analytic_eda.outlier_detection.methods.tail_percentile.weight": "Weight in the combined score (0-1).",
    "analytic_eda.outlier_detection.combined_score_cutoff": "Combined score (0-1] at or above which a row is flagged as an outlier.",
    "analytic_eda.outlier_detection.training_action": "What training does with flagged rows: only flag them, winsorize the values, or drop the rows from training.",
    "analytic_eda.target_diagnostics": "Target distribution checks.",
    "analytic_eda.target_diagnostics.skewness_warning_threshold": "Absolute skewness above which the report suggests a target transform.",
    "analytic_eda.target_diagnostics.kurtosis_warning_threshold": "Excess kurtosis above which the report warns about heavy tails.",
    "analytic_eda.target_diagnostics.zero_inflation_warning_pct": "Share of zero targets (%) above which zero inflation is reported.",
    "analytic_eda.target_diagnostics.quantile_bins": "Number of target quantile bins in the diagnostics.",
    "analytic_eda.target_diagnostics.min_bin_share_pct": "Bins with a smaller share (%) are reported as sparse.",
    "analytic_eda.collinearity": "Association and collinearity analysis.",
    "analytic_eda.collinearity.correlation_method": "Correlation coefficient used for the feature matrix.",
    "analytic_eda.collinearity.high_corr_threshold": "Absolute correlation above which a feature pair is reported.",
    "analytic_eda.collinearity.compute_vif": "Compute variance inflation factors for numerical features.",
    "analytic_eda.collinearity.vif_threshold": "VIF above which a feature is reported as collinear.",
    # visual eda
    "visual_eda": "Charts rendered by the eda stage (spec §5.2).",
    "visual_eda.layout": "Figure format and style shared by every chart.",
    "visual_eda.layout.format": "Image file format.",
    "visual_eda.layout.dpi": "Resolution in dots per inch.",
    "visual_eda.layout.width_inches": "Figure width in inches.",
    "visual_eda.layout.height_inches": "Figure height in inches.",
    "visual_eda.layout.style": "Seaborn style.",
    "visual_eda.layout.color_palette": "Matplotlib/seaborn palette name (e.g. viridis, deep, Set2).",
    "visual_eda.layout.max_plot_rows": "Charts sample at most this many rows.",
    "visual_eda.combinations": "Charts to draw. Fill the EDA_Charts sheet.",
    "visual_eda.combinations.univariate": "One chart per listed variable.",
    "visual_eda.combinations.univariate[].variables": "Variables to plot (comma-separated).",
    "visual_eda.combinations.univariate[].plot_type": "hist_kde / hist_kde_box for numerical, bar_count for categorical-like (plot-type-compatibility.csv).",
    "visual_eda.combinations.bivariate": "Charts of one variable against another.",
    "visual_eda.combinations.bivariate[].x": "Variable on the x axis.",
    "visual_eda.combinations.bivariate[].y": "Variable on the y axis (usually the target).",
    "visual_eda.combinations.bivariate[].plot_type": "scatter_reg (numerical x), boxplot_strip (categorical x), rolling_trend (datetime x).",
    "visual_eda.combinations.multivariate": "Charts of several variables.",
    "visual_eda.combinations.multivariate[].plot_type": "correlation_heatmap (uses variables) or faceted_scatter (uses x, y, hue).",
    "visual_eda.combinations.multivariate[].variables": "At least two variables for correlation_heatmap (comma-separated).",
    "visual_eda.combinations.multivariate[].x": "x variable of faceted_scatter.",
    "visual_eda.combinations.multivariate[].y": "y variable of faceted_scatter.",
    "visual_eda.combinations.multivariate[].hue": "Colour/facet variable of faceted_scatter.",
    # partitioning
    "partitioning": "Train/Validation/Test split and cross-validation, created at the end of validate (FR-MOD-01).",
    "partitioning.test_size": "Fraction of rows (or groups, for group splits) held out as the isolated Test set.",
    "partitioning.validation_size": "Fraction of Train+Val used for validation when CV is disabled; ignored with W-PRT-002 when CV is enabled.",
    "partitioning.split_strategy": "random, stratified_binned (on target quantiles, regression), stratified (on the class, binary), group (no group in two partitions) or temporal (latest rows become Test).",
    "partitioning.stratify_bins": "Number of target quantile bins for stratified_binned.",
    "partitioning.temporal_column": "datetime variable that orders the rows for a temporal split.",
    "partitioning.group_column": "group variable for a group split or group_kfold.",
    "partitioning.cv_strategy": "Cross-validation inside Train+Val.",
    "partitioning.cv_strategy.enabled": "true: select models on CV folds. false: select on the validation set.",
    "partitioning.cv_strategy.method": "CV method; must be compatible with split_strategy (split-cv-compatibility.csv).",
    "partitioning.cv_strategy.n_splits": "Number of folds.",
    # modeling
    "modeling": "Baseline, candidates and the champion promotion rule (FR-MOD-03/05).",
    "modeling.class_weight": "balanced gives both classes the same total weight in training; it shifts the predicted probabilities.",
    "modeling.primary_metric": "Metric that ranks the models: a builtin metric or custom:<name> of a declared custom metric.",
    "modeling.tie_breaker_metric": "Metric that breaks ties on the primary metric.",
    "modeling.min_baseline_lift_pct": "Minimum improvement (%) of the best candidate over the baseline for it to be promoted.",
    "modeling.save_all_candidates": "Also refit and save every other fitted candidate, not only the baseline and champion.",
    "modeling.baseline": "Reference model that the candidates must beat.",
    "modeling.baseline.name": "Name of the baseline model.",
    "modeling.baseline.estimator": "Estimator from the registry (estimator-registry.csv) allowed as a baseline.",
    "modeling.baseline.params": "Estimator parameters as a YAML mapping, e.g. {alpha: 1.0}. Never a seed: random_state comes from project.random_state (E-CFG-017).",
    "modeling.candidates": "Models competing with the baseline. Fill the Candidates sheet.",
    "modeling.candidates[].name": "Unique candidate name; ensembles and search_spaces refer to it.",
    "modeling.candidates[].enabled": "false keeps the definition (usable as an ensemble member) but does not train or rank it.",
    "modeling.candidates[].type": "single estimator, voting ensemble or stacking ensemble.",
    "modeling.candidates[].estimator": "Registry estimator (type single).",
    "modeling.candidates[].params": "Estimator parameters as a YAML mapping (type single).",
    "modeling.candidates[].base_estimators": "Names of at least two other candidates (voting and stacking, comma-separated).",
    "modeling.candidates[].weights": "Voting weights, one per base estimator (comma-separated).",
    "modeling.candidates[].meta_estimator": "Final estimator of a stacking ensemble.",
    "modeling.candidates[].meta_estimator.estimator": "Registry estimator allowed as a meta estimator.",
    "modeling.candidates[].meta_estimator.params": "Meta estimator parameters as a YAML mapping.",
    "modeling.candidates[].passthrough": "Stacking: also pass the original features to the meta estimator.",
    # tuning
    "hyperparameter_tuning": "Optuna tuning of the candidates listed in search_spaces (FR-MOD-04).",
    "hyperparameter_tuning.enabled": "Run the tuning study. false trains with the static params.",
    "hyperparameter_tuning.n_trials": "Trials per candidate.",
    "hyperparameter_tuning.timeout_seconds": "Time limit per study in seconds; blank or null = no limit.",
    "hyperparameter_tuning.sampler": "Optuna sampler (seeded with project.random_state).",
    "hyperparameter_tuning.pruner": "Optuna pruner (fold scores are intermediate values).",
    "hyperparameter_tuning.n_jobs": "Parallel trials.",
    "hyperparameter_tuning.search_spaces": "Search space per candidate. Fill the Search_Spaces sheet.",
    "hyperparameter_tuning.search_spaces.<candidate>": "Candidate name (a declared candidate).",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>": "Estimator parameter to tune.",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.type": "int, float or categorical.",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.low": "Lower bound (int and float).",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.high": "Upper bound (int and float).",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.step": "Step between values (int and float).",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.log": "Sample on a log scale (int and float).",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.choices": "Values to try (categorical, comma-separated).",
    # evaluation
    "evaluation": "Metrics and diagnostics of the evaluate stage (spec §7).",
    "evaluation.builtin_metrics": "Metrics to report (comma-separated, at least one). Definitions: specs/ai/evals/metric-definitions.md (regression) and classification-metric-definitions.md (binary).",
    "evaluation.custom_metrics": "Project metrics implemented in paths.custom_metrics_module. Fill the Custom_Metrics sheet.",
    "evaluation.custom_metrics[].name": "Metric name; refer to it as custom:<name>.",
    "evaluation.custom_metrics[].function": "Function name in the module, called as f(y_true, y_pred, **kwargs).",
    "evaluation.custom_metrics[].greater_is_better": "Direction of the metric.",
    "evaluation.custom_metrics[].kwargs": "Extra keyword arguments as a YAML mapping.",
    "evaluation.huber_delta": "Threshold of the huber metric, in target units.",
    "evaluation.degradation_warning_pct": "W-EVL-003 when the champion's Test score is worse than its selection score by more than this %.",
    "evaluation.bootstrap": "Bootstrap confidence intervals of the Test metrics.",
    "evaluation.bootstrap.enabled": "Compute bootstrap intervals.",
    "evaluation.bootstrap.n_resamples": "Number of bootstrap resamples.",
    "evaluation.bootstrap.confidence_level": "Confidence level of the intervals (0.5-1, exclusive).",
    "evaluation.residual_diagnostics": "Residual analysis and feature importance.",
    "evaluation.residual_diagnostics.top_n_worst_errors": "Number of largest errors listed in the report.",
    "evaluation.residual_diagnostics.compute_permutation_importance": "Compute permutation importance on Test.",
    "evaluation.residual_diagnostics.compute_shap": "Compute SHAP values (slower; needs the shap package).",
    # prediction
    "prediction": "Inputs of the predict stage. CLI flags --model and --input override model_bundle and input_data.",
    "prediction.model_bundle": "Model bundle (.pkl) to score with.",
    "prediction.input_data": "New data to score; same format and columns as training (target not needed).",
    "prediction.unknown_columns": "Columns not seen in training: ignore (W-PRD-001) or fail (E-PRD-003).",
    "prediction.drift_psi_warning": "W-PRD-004 for every feature whose Population Stability Index against the training profile reaches this value.",
}

# When a key is needed or used only in some situations.
CONDITIONS: dict[str, str] = {
    "paths.custom_metrics_module": "Required when evaluation.custom_metrics is not empty (E-CFG-009 / E-PLG-001).",
    "ingestion.csv_options": "Used when file_format = csv.",
    "ingestion.xlsx_options": "Used when file_format = xlsx.",
    "variables[].categories": "Required when type = ordinal; optional for categorical; not allowed otherwise.",
    "variables[].fill_value": "Required when imputation = constant.",
    "variables[].extract_features": "Only for type = datetime.",
    "variables[].target_transform": "Only on the dependent variable of a regression.",
    "variables[].positive_class": "Required for a categorical target of a binary task; not allowed otherwise.",
    "variables[].allow_near_target_in_training": "Needed when an independent variable is near_target.",
    "variables[].min_value": "Numerical variables only.",
    "variables[].max_value": "Numerical variables only.",
    "variables[].encoding": "Categorical variables only.",
    "variables[].rare_category_min_freq": "Categorical variables only.",
    "variables[].max_onehot_categories": "Categorical variables with onehot encoding.",
    "variables[].datetime_format": "Datetime variables only.",
    "feature_engineering.plugins_module": "Required when any derived feature uses operation plugin (E-PLG-005).",
    "feature_engineering.derived_features[].plugin_class": "Required when operation = plugin; not allowed otherwise.",
    "feature_engineering.derived_features[].outputs": "Required when operation = plugin; not allowed otherwise.",
    "feature_engineering.derived_features[].uses_target": "Only when operation = plugin.",
    "feature_engineering.derived_features[].fill_value": "Required when imputation = constant.",
    "visual_eda.combinations.multivariate[].variables": "Required for correlation_heatmap.",
    "visual_eda.combinations.multivariate[].x": "Required for faceted_scatter.",
    "visual_eda.combinations.multivariate[].y": "Required for faceted_scatter.",
    "visual_eda.combinations.multivariate[].hue": "Required for faceted_scatter.",
    "partitioning.stratify_bins": "Used when split_strategy = stratified_binned or method = stratified_binned_kfold.",
    "partitioning.temporal_column": "Required when split_strategy = temporal.",
    "partitioning.group_column": "Required when split_strategy = group (and for group_kfold).",
    "modeling.class_weight": "Binary tasks only.",
    "modeling.candidates[].estimator": "Required when type = single.",
    "modeling.candidates[].params": "type = single only.",
    "modeling.candidates[].base_estimators": "Required when type = voting or stacking.",
    "modeling.candidates[].weights": "type = voting only.",
    "modeling.candidates[].meta_estimator": "Required when type = stacking.",
    "modeling.candidates[].meta_estimator.estimator": "Required when type = stacking.",
    "modeling.candidates[].meta_estimator.params": "type = stacking only.",
    "modeling.candidates[].passthrough": "type = stacking only.",
    "hyperparameter_tuning.search_spaces": "Used when enabled = true.",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.low": "Required for int and float.",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.high": "Required for int and float.",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.step": "int and float only.",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.log": "int and float only.",
    "hyperparameter_tuning.search_spaces.<candidate>.<param>.choices": "Required for categorical.",
}

# Cross-field rules worth knowing while filling a key (from error-policy.csv and the spec).
NOTES: dict[str, str] = {
    "project.config_version": "Another major version, or a higher minor version than the engine supports, is E-CFG-015.",
    "project.execution_mode": "The CLI --stage flag overrides it (W-CLI-001).",
    "paths.input_data": "Also asked on the Dataset_Profile sheet.",
    "paths.output_root": "Output folders are created when missing; an unwritable one is E-IO-001.",
    "paths.custom_metrics_module": "Must resolve inside the project root (SEC-02, E-SEC-001).",
    "paths.hitl_overrides": "Must be set when the run is created; the file itself can be written after the eda stage.",
    "ingestion.missing_sentinels": "Numeric sentinels also match their text form (-999 matches \"-999\" and \"-999.0\").",
    "variables": "Exactly one dependent variable (E-CFG-003); names unique (E-CFG-004); at least one feature must remain (E-CFG-014); at most one sample_weight (E-CFG-016).",
    "variables[].acquisition_time": "after_target variables are stripped from X (I-LEAK-001). Governed by temporal-leakage-policy.md.",
    "variables[].scaler": "A scaler on a categorical, boolean or string variable is E-CFG-012.",
    "feature_engineering.derived_features[].inputs": "Input defined later or a cycle: E-CFG-020. Unknown input: E-CFG-007. Target or after_target input: E-LEAK-002.",
    "feature_engineering.derived_features[].operation": "Wrong arity, input types or params: E-CFG-019.",
    "analytic_eda.outlier_detection.methods": "Enabled weights must sum to 1.0 (E-CFG-005).",
    "analytic_eda.missingness.impute_max_pct": "keep_max_pct > impute_max_pct is E-CFG-006.",
    "visual_eda.combinations": "Every referenced variable must be declared (E-CFG-007); plot type must suit the variable type (plot-type-compatibility.csv).",
    "partitioning.cv_strategy.method": "Incompatible combination: E-CFG-008 or W-PRT-001.",
    "modeling.primary_metric": "custom:<name> must be a declared custom metric (E-CFG-009).",
    "modeling.baseline.estimator": "Unknown estimator: E-CFG-011; unknown parameter: E-CFG-013; role not allowed: E-CFG-018.",
    "modeling.candidates[].estimator": "Unknown estimator: E-CFG-011; unknown parameter: E-CFG-013; role not allowed: E-CFG-018.",
    "hyperparameter_tuning.search_spaces.<candidate>": "Must name a declared candidate (E-CFG-007); parameters must exist on its estimator (E-CFG-013).",
    "evaluation.custom_metrics[].function": "Missing function: E-PLG-002; wrong signature: E-PLG-003.",
}

# Dataset profile: (group, question, guidance, YAML key it feeds or "", answer-list name or "").
PROFILE: list[tuple[str, str, str, str, str]] = [
    ("Identification", "Dataset name", "Short name; a slug version can become project.name.", "project.name", ""),
    ("Identification", "Business owner", "Person or team accountable for the use case.", "", ""),
    ("Identification", "Data steward / technical contact", "Who can answer questions about the columns.", "", ""),
    ("Identification", "Source system(s)", "Database, warehouse, API export, manual file...", "", ""),
    ("Identification", "Extraction method / query", "How the file was produced (query name, notebook, job).", "", ""),
    ("Identification", "Extraction date", "Date the file was produced (YYYY-MM-DD).", "", ""),
    ("Identification", "Refresh frequency", "How often a new version of the data arrives.", "", ""),
    ("File", "File path (relative to the YAML file)", "Local path only; no URLs.", "paths.input_data", ""),
    ("File", "File format", "csv, parquet or xlsx.", "ingestion.file_format", "ingestion.file_format"),
    ("File", "Excel sheet name or index", "Only for xlsx files.", "ingestion.xlsx_options.sheet_name", ""),
    ("File", "Field delimiter", "Only for csv files.", "ingestion.csv_options.delimiter", ""),
    ("File", "Text encoding", "Only for csv files (utf-8, latin-1, cp1252...).", "ingestion.csv_options.encoding", ""),
    ("File", "Decimal separator", "Only for csv files ('.' or ',').", "ingestion.csv_options.decimal", ""),
    ("File", "Tokens that mean 'missing'", "Comma-separated, e.g. NA, N/A, -999.", "ingestion.missing_sentinels", ""),
    ("File", "Number of rows (approx.)", "", "", ""),
    ("File", "Number of columns", "", "", ""),
    ("File", "File size (MB)", "The engine targets up to 1 GB / ~5 million rows (NFR performance envelope).", "", ""),
    ("File", "Exact duplicate rows expected?", "Yes/No; if yes, should they be removed?", "ingestion.drop_exact_duplicates", "yes_no"),
    ("File", "Datetime format used in the file", "strptime pattern, e.g. %d/%m/%Y %H:%M.", "ingestion.datetime_format", ""),
    ("File", "Time zone of the timestamps", "IANA name, e.g. UTC, Europe/Madrid.", "ingestion.timezone", ""),
    ("Business context", "Problem statement", "What decision will the predictions support?", "project.description", ""),
    ("Business context", "One row represents...", "Unit of observation (a transaction, a customer-month, a sensor reading...).", "", ""),
    ("Business context", "Target column", "The value to predict: a number, or one of two classes.", "variables[].name (dependency = dependent)", ""),
    ("Business context", "Target unit and valid range", "e.g. EUR, 0 to 1,000,000.", "variables[].min_value / max_value", ""),
    ("Business context", "When is the target measured?", "Relative to the moment a prediction would be made.", "variables[].acquisition_time", ""),
    ("Business context", "Prediction moment / horizon", "What is known at prediction time? Anything learned later is leakage.", "variables[].acquisition_time", ""),
    ("Business context", "Primary-key column(s)", "Columns that identify a row (type id).", "variables[].type = id", ""),
    ("Business context", "Grouping entity", "Entity whose rows must not be split across Train and Test (customer, store, machine).", "partitioning.group_column", ""),
    ("Business context", "Time column", "Main timestamp that orders the rows.", "partitioning.temporal_column", ""),
    ("Business context", "Time coverage: first date", "", "", ""),
    ("Business context", "Time coverage: last date", "", "", ""),
    ("Business context", "Seasonality, trends or regime changes?", "Suggests a temporal split.", "partitioning.split_strategy", ""),
    ("Business context", "Row weights column", "Column of importance weights, if any (type sample_weight).", "variables[].type = sample_weight", ""),
    ("Business context", "Metric that matters to the business", "e.g. RMSE, MAE, MAPE, or an asymmetric cost.", "modeling.primary_metric", "metric"),
    ("Business context", "Are under- and over-predictions equally costly?", "If not, describe the cost; it becomes a custom metric.", "evaluation.custom_metrics", "yes_no"),
    ("Business context", "Minimum improvement over the baseline (%)", "Lift needed to justify a more complex model.", "modeling.min_baseline_lift_pct", ""),
    ("Business context", "Explainability requirement", "Do stakeholders need per-prediction explanations (SHAP)?", "evaluation.residual_diagnostics.compute_shap", "yes_no"),
    ("Business context", "Current approach / benchmark", "Existing rule or model the new one replaces; informs the baseline.", "modeling.baseline", ""),
    ("Inference", "How will predictions be used?", "Batch scoring, report, downstream system...", "", ""),
    ("Inference", "Scoring frequency", "", "", ""),
    ("Inference", "Inference data path", "File to score; can also be given with --input.", "prediction.input_data", ""),
    ("Inference", "Can new data contain extra columns?", "Ignore them or fail.", "prediction.unknown_columns", "prediction.unknown_columns"),
    ("Governance", "Contains personal data (PII)?", "If yes, list the columns and the legal basis.", "", "yes_no"),
    ("Governance", "Columns that must never be used", "Legal, ethical or business reasons; mark them metadata or exclude_from_training.", "variables[].exclude_from_training", ""),
    ("Governance", "Known leakage risks", "Columns filled in after the outcome, or derived from the target.", "variables[].acquisition_time", ""),
    ("Governance", "Regulatory or audit constraints", "", "", ""),
    ("Governance", "Approved by / date", "", "", ""),
]

# Optional profiling columns on Column_Dictionary; they are not written to the YAML.
PROFILE_COLUMNS: list[tuple[str, str]] = [
    ("source_dtype", "Type in the source file (int, float, text, date...)"),
    ("example_values", "Two or three typical values"),
    ("pct_missing", "Share of missing values (%)"),
    ("n_distinct", "Number of distinct values"),
    ("unit", "Unit of measure"),
    ("contains_pii", "Personal data? (yes/no)"),
    ("reviewer_notes", "Open questions, caveats"),
]

# --------------------------------------------------------------------------------------------
# Schema walk
# --------------------------------------------------------------------------------------------

PLACEHOLDERS = {
    "hyperparameter_tuning.search_spaces": "<candidate>",
    "hyperparameter_tuning.search_spaces.<candidate>": "<param>",
}
# Repeated entries are filled on a table sheet: one row per entry, one column per entry field.
TABLES: dict[str, str] = {
    "variables": "Column_Dictionary",
    "feature_engineering.derived_features": "Derived_Features",
    "visual_eda.combinations": "EDA_Charts",
    "modeling.candidates": "Candidates",
    "hyperparameter_tuning.search_spaces": "Search_Spaces",
    "evaluation.custom_metrics": "Custom_Metrics",
}
# Entry fields whose own sub-keys share their column (written as "name:type; name:type").
COLLAPSED = {"feature_engineering.derived_features[].outputs"}


def table_of(path: str) -> str | None:
    for root, sheet in TABLES.items():
        if path == root or path.startswith((root + "[", root + ".")):
            return sheet
    return None


def field_of(path: str, kind: str) -> str | None:
    """Column header of an entry field on its table sheet; None for keys that have no column."""
    sheet = table_of(path)
    if sheet is None or any(path.startswith(c + "[]") for c in COLLAPSED):
        return None
    if sheet == "Search_Spaces":
        rest = path.removeprefix("hyperparameter_tuning.search_spaces.")
        return None if rest == path else rest.rsplit(".", 1)[-1] if rest.count(".") >= 2 else rest.split(".")[-1]
    if kind in ("object", "list") and path not in COLLAPSED:
        return None
    if sheet == "EDA_Charts":
        m = re.match(r"visual_eda\.combinations\.\w+\[\]\.(.+)$", path)
        return m.group(1) if m else None
    root = next(r for r, s in TABLES.items() if s == sheet)
    return path.removeprefix(root + "[].") if path.startswith(root + "[].") else None
VARIABLE_REFS = {
    "partitioning.temporal_column", "partitioning.group_column",
    "visual_eda.combinations.bivariate[].x", "visual_eda.combinations.bivariate[].y",
    "visual_eda.combinations.multivariate[].x", "visual_eda.combinations.multivariate[].y",
    "visual_eda.combinations.multivariate[].hue",
}


@dataclass
class Key:
    path: str
    kind: str  # section | object | list | mapping | scalar
    type: str
    required: str
    default: str
    allowed: list[str]
    constraints: str
    description: str
    condition: str
    note: str

    @property
    def section(self) -> str:
        return re.split(r"[.\[]", self.path, maxsplit=1)[0]

    @property
    def table(self) -> str | None:
        """Table sheet where the value is entered (repeated entries), else None."""
        return table_of(self.path)

    @property
    def field(self) -> str | None:
        return field_of(self.path, self.kind)


def _resolve(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict) and "$ref" in node:
        base = _resolve(defs[node["$ref"].split("/")[-1]], defs)
        return {**base, **{k: v for k, v in node.items() if k != "$ref"}, "_ref": node["$ref"].split("/")[-1]}
    return node


def _branches(node: dict[str, Any]) -> list[dict[str, Any]]:
    out = [node]
    for b in node.get("allOf", []) + node.get("oneOf", []):
        out += [b] + [b[k] for k in ("then", "else") if isinstance(b.get(k), dict)]
    return out


def _properties(node: dict[str, Any], defs: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Every property a node may have, with the sub-schemas that define it.

    The node's own definition wins; conditional branches (if/then/else, oneOf) only contribute
    properties the node does not define itself, merged across branches (e.g. searchParam).
    """
    own = {n: s for n, s in node.get("properties", {}).items() if isinstance(s, dict)}
    props: dict[str, list[dict[str, Any]]] = {n: [_resolve(s, defs)] for n, s in own.items()}
    for b in _branches(node)[1:]:
        for name, sub in b.get("properties", {}).items():
            if name not in own and isinstance(sub, dict):
                props.setdefault(name, []).append(_resolve(sub, defs))
    return props


def _required(node: dict[str, Any]) -> tuple[set[str], set[str]]:
    always = set(node.get("required", []))
    conditional = {k for b in _branches(node)[1:] for k in b.get("required", [])} - always
    return always, conditional


def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return str(value)


def _type_of(subs: list[dict[str, Any]], defs: dict[str, Any]) -> tuple[str, str, list[str]]:
    """(kind, type label, allowed values) of a property defined by one or more sub-schemas."""
    s = {k: v for sub in subs for k, v in sub.items()}
    consts = [sub["const"] for sub in subs if "const" in sub]
    if consts:
        return "scalar", "enum", [str(c) for c in consts]
    if s.get("_ref") == "metricRef":
        return "scalar", "metric name", [*defs["builtinMetric"]["enum"], "custom:<name>"]
    if s.get("_ref") == "estimatorName":
        return "scalar", "estimator name", _estimators()
    if "enum" in s:
        return "scalar", "enum", [str(v) for v in s["enum"]]
    types = sorted({t for sub in subs for t in ([sub["type"]] if isinstance(sub.get("type"), str) else sub.get("type", []))})
    if s.get("_ref") == "slug":
        return "scalar", "name (letters, digits, _ and -)", []
    if s.get("_ref") == "localPath":
        return "scalar", "local path", []
    if "array" in types:
        items = _resolve(s.get("items", {}), defs)
        if items.get("type") == "object" or "properties" in items or "oneOf" in items:
            return "list", "list of entries", []
        _, label, allowed = _type_of([items], defs) if items else ("", "value", [])
        item_types = items.get("type")
        if not allowed and item_types:
            label = " or ".join(item_types) if isinstance(item_types, list) else item_types
        return "scalar", f"list of {label}", allowed
    if "object" in types or "properties" in s or "additionalProperties" in s:
        if any(_properties(sub, defs) for sub in subs) or isinstance(s.get("additionalProperties"), dict):
            return "object", "group of keys", []
        return "mapping", "mapping (free-form)", []
    if types == ["boolean"]:
        return "scalar", "boolean", ["true", "false"]
    return "scalar", " or ".join(types) or "value", []


def _constraints(subs: list[dict[str, Any]]) -> str:
    typed = [sub for sub in subs if isinstance(sub.get("type"), str)]
    if len(typed) > 1 and len(typed) == len(subs):  # one definition per oneOf branch (searchParam)
        parts = [f"{sub['type']}: {c}" for sub in typed if (c := _constraints([sub]))]
        return "; ".join(parts)
    s = {k: v for sub in subs for k, v in sub.items()}
    parts = []
    for key, label in (("minimum", ">="), ("exclusiveMinimum", ">"), ("maximum", "<="), ("exclusiveMaximum", "<")):
        if key in s:
            parts.append(f"{label} {s[key]}")
    if "minLength" in s and s.get("maxLength") == s["minLength"]:
        parts.append(f"exactly {s['minLength']} character(s)")
    elif s.get("minLength", 0) > 1:
        parts.append(f"at least {s['minLength']} characters")
    if "pattern" in s and s.get("_ref") != "slug":
        parts.append(f"pattern {s['pattern']}")
    if s.get("_ref") == "slug":
        parts.append("1-64 chars: letters, digits, _ and -; starts with a letter or digit")
    if s.get("_ref") == "localPath":
        parts.append("no URL schemes")
    if s.get("minItems"):
        parts.append(f"at least {s['minItems']} item(s)")
    if s.get("maxItems"):
        parts.append(f"at most {s['maxItems']} items")
    if s.get("uniqueItems"):
        parts.append("no duplicates")
    if s.get("minProperties"):
        parts.append(f"at least {s['minProperties']} entry")
    return "; ".join(parts)


_ESTIMATORS: list[str] = []


def _estimators() -> list[str]:
    if not _ESTIMATORS:
        with REGISTRY.open(encoding="utf-8") as f:
            _ESTIMATORS.extend(r["name"] for r in csv.DictReader(f))
    return _ESTIMATORS


def schema_keys(schema: dict[str, Any]) -> list[Key]:
    """Every key of the configuration contract, depth first, in schema order."""
    defs = schema["$defs"]
    keys: list[Key] = []

    def visit(node: dict[str, Any], prefix: str, parent_required: bool, in_item: bool) -> None:
        props = _properties(node, defs)
        always, conditional = _required(node)
        for name, subs in props.items():
            if not subs:
                continue
            path = f"{prefix}.{name}" if prefix else name
            kind, label, allowed = _type_of(subs, defs)
            default = next((_fmt(sub["default"]) for sub in subs if "default" in sub), "")
            if name in always:
                req = "Required per entry" if in_item and parent_required else (
                    "Required" if parent_required else "Required if the parent is used")
            elif name in conditional or path in CONDITIONS and CONDITIONS[path].startswith("Required"):
                req = "Conditional"
            else:
                req = "Optional"
            description = DESCRIPTIONS.get(path) or next((sub["description"] for sub in subs if "description" in sub), "")
            keys.append(Key(path, kind, label, req, default, allowed, _constraints(subs), description,
                            CONDITIONS.get(path, ""), NOTES.get(path, "")))
            merged = {k: v for sub in subs for k, v in sub.items()}
            child_required = req == "Required" or (req == "Required per entry" and parent_required)
            if kind == "object":
                for sub in subs:
                    if _properties(sub, defs):
                        visit(sub, path, child_required, in_item)
                        break
                extra = merged.get("additionalProperties")
                if isinstance(extra, dict):
                    visit_map(_resolve(extra, defs), path)
            elif kind == "list":
                item = _resolve(merged["items"], defs)
                visit(item, f"{path}[]", True, True)

    def visit_map(value: dict[str, Any], prefix: str) -> None:
        placeholder = PLACEHOLDERS[prefix]
        path = f"{prefix}.{placeholder}"
        kind, label, _ = _type_of([value], defs)
        keys.append(Key(path, kind, label, "Required per entry", "", [], _constraints([value]),
                        DESCRIPTIONS.get(path, ""), CONDITIONS.get(path, ""), NOTES.get(path, "")))
        if _properties(value, defs) or any(_properties(b, defs) for b in _branches(value)[1:]):
            visit(value, path, True, True)
        extra = value.get("additionalProperties")
        if isinstance(extra, dict):
            visit_map(_resolve(extra, defs), path)

    visit(schema, "", True, False)
    for k in keys:  # the searchParam branches each require their own keys
        if k.path.endswith(("<param>.low", "<param>.high", "<param>.choices")):
            k.required = "Conditional"
        if k.path.endswith("<param>.type"):
            k.required = "Required per entry"
    return keys


def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA.read_text(encoding="utf-8"))


def schema_fingerprint(schema: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON, independent of line endings and formatting."""
    return hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def contract_version() -> str:
    m = re.search(r"\*\*Configuration Contract Version:\*\* `(\d+\.\d+)`", SPEC.read_text(encoding="utf-8"))
    assert m, "contract version not found in the specification header"
    return m.group(1)


# --------------------------------------------------------------------------------------------
# Workbook styling helpers
# --------------------------------------------------------------------------------------------

NAVY, BLUE, PALE, INPUT, LOCKED, REQUIRED, WARN, PROFILE_FILL = (
    "1F3864", "2F5597", "DDEBF7", "FFF2CC", "EDEDED", "F8CBAD", "FCE4D6", "E2EFDA")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")
FONT = "Calibri"


def fill(color: str) -> PatternFill:
    return PatternFill("solid", start_color=color, end_color=color)


def style_header(cell: Any, color: str = NAVY) -> None:
    cell.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
    cell.fill = fill(color)
    cell.alignment = Alignment(wrap_text=True, vertical="center")
    cell.border = BORDER


def style_body(cell: Any, bold: bool = False, italic: bool = False, color: str | None = None) -> None:
    cell.font = Font(name=FONT, size=10, bold=bold, italic=italic)
    cell.alignment = WRAP
    cell.border = BORDER
    if color:
        cell.fill = fill(color)


def style_input(cell: Any, text: bool = True) -> None:
    cell.fill = fill(INPUT)
    cell.border = BORDER
    cell.font = Font(name=FONT, size=10, color="1F3864")
    cell.alignment = WRAP
    cell.protection = Protection(locked=False)
    if text:
        cell.number_format = "@"  # keep 2.5, 0.10 or 007 exactly as typed


def link(cell: Any, sheet: str) -> None:
    """Internal link to another sheet (a location, not an external relationship)."""
    cell.hyperlink = Hyperlink(ref=cell.coordinate, location=f"{quote_sheetname(sheet)}!A1", display=str(cell.value))


def protect(ws: Worksheet) -> None:
    """Lock labels; inputs stay editable. No password: unprotect from the Review tab if needed."""
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False
    ws.protection.autoFilter = False
    ws.protection.sort = False


def set_widths(ws: Worksheet, widths: list[float]) -> None:
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


class Lists:
    """Dropdown sources on a hidden sheet, exposed as workbook-level defined names."""

    def __init__(self, wb: Workbook) -> None:
        self.wb = wb
        self.ws = wb.create_sheet("Lists")
        self.names: dict[tuple[str, ...], str] = {}

    def name_for(self, values: list[str], hint: str) -> str:
        key = tuple(values)
        if key not in self.names:
            col = len(self.names) + 1
            letter = get_column_letter(col)
            name = "L_" + re.sub(r"[^A-Za-z0-9_]", "_", hint)[:40]
            while name in self.wb.defined_names:
                name += "_"
            self.ws.cell(row=1, column=col, value=hint)
            for i, v in enumerate(values, start=2):
                self.ws.cell(row=i, column=col, value=v).number_format = "@"
            ref = f"{quote_sheetname('Lists')}!${letter}$2:${letter}${len(values) + 1}"
            self.wb.defined_names[name] = DefinedName(name, attr_text=ref)
            self.names[key] = name
        return self.names[key]


class Validations:
    """One DataValidation per (sheet, rule), shared by every cell that uses it."""

    def __init__(self) -> None:
        self.cache: dict[tuple[str, str], DataValidation] = {}

    def add(self, ws: Worksheet, cell_range: str, formula: str, strict: bool = True) -> None:
        key = (ws.title, formula + str(strict))
        dv = self.cache.get(key)
        if dv is None:
            dv = DataValidation(type="list", formula1=formula.removeprefix("="), allow_blank=True,
                                errorStyle="stop" if strict else "warning", showErrorMessage=True,
                                errorTitle="Value not in the list",
                                error="Pick a value from the list." if strict else
                                "This value is not in the list. Keep it only if you are sure.")
            ws.add_data_validation(dv)
            self.cache[key] = dv
        dv.add(cell_range)


def numeric_validation(ws: Worksheet, cell: str, key: Key) -> None:
    if not key.type.startswith(("integer", "number")) or " or " in key.type:
        return
    lo = re.search(r">=? (-?[\d.]+)", key.constraints)
    hi = re.search(r"<=? (-?[\d.]+)", key.constraints)
    kind = "whole" if key.type == "integer" else "decimal"
    if lo and hi:
        dv = DataValidation(type=kind, operator="between", formula1=lo.group(1), formula2=hi.group(1))
    elif lo:
        dv = DataValidation(type=kind, operator="greaterThanOrEqual", formula1=lo.group(1))
    elif hi:
        dv = DataValidation(type=kind, operator="lessThanOrEqual", formula1=hi.group(1))
    else:
        dv = DataValidation(type=kind, operator="between", formula1="-1E+300", formula2="1E+300")
    dv.allow_blank = dv.showErrorMessage = True
    dv.errorTitle, dv.error = "Invalid number", f"Expected {key.type} ({key.constraints or 'any value'})."
    ws.add_data_validation(dv)
    dv.add(cell)


# --------------------------------------------------------------------------------------------
# Sheets
# --------------------------------------------------------------------------------------------

SECTION_SHEETS = ["project", "paths", "ingestion", "variables", "feature_engineering", "analytic_eda",
                  "visual_eda", "partitioning", "modeling", "hyperparameter_tuning", "evaluation", "prediction"]
REF_HEADERS = ["YAML path", "Description", "Type", "Required", "Default", "Allowed values",
               "Constraints", "Your value", "When it applies", "Rules & error codes"]
REF_WIDTHS = [44, 60, 18, 16, 14, 34, 30, 30, 34, 40]
VALUE_COL = 8
TABLE_ROWS = {"Column_Dictionary": 300, "Search_Spaces": 150}
DEFAULT_TABLE_ROWS = 60
SHEET_INFO = {
    "Dataset_Profile": "Business context and file facts. Fill this first.",
    "Column_Dictionary": "One row per dataset column -> variables[].",
    "Derived_Features": "One row per derived feature -> feature_engineering.derived_features[].",
    "EDA_Charts": "One row per chart -> visual_eda.combinations.",
    "Candidates": "One row per candidate model -> modeling.candidates[].",
    "Search_Spaces": "One row per tuned parameter -> hyperparameter_tuning.search_spaces.",
    "Custom_Metrics": "One row per project metric -> evaluation.custom_metrics[].",
}


def write_reference_sheet(wb: Workbook, section: str, keys: list[Key], lists: Lists, vals: Validations) -> None:
    ws = wb.create_sheet(section)
    ws.sheet_properties.tabColor = BLUE
    ws.append(REF_HEADERS)
    for c in ws[1]:
        style_header(c)
    ws.row_dimensions[1].height = 30
    for key in keys:
        depth = key.path.count(".") + key.path.count("[]")
        row = [key.path, key.description, key.type, key.required, key.default, " | ".join(key.allowed),
               key.constraints, None, key.condition, key.note]
        ws.append(row)
        r = ws.max_row
        heading = key.kind in ("object", "list")
        for col in range(1, len(REF_HEADERS) + 1):
            style_body(ws.cell(row=r, column=col), bold=heading and col == 1, color=PALE if heading else None)
        ws.cell(row=r, column=1).font = Font(name="Consolas", size=10, bold=heading)
        ws.cell(row=r, column=1).alignment = Alignment(wrap_text=True, vertical="top", indent=min(depth, 6))
        value = ws.cell(row=r, column=VALUE_COL)
        if key.table:
            value.value = f"-> {key.table} sheet"
            style_body(value, italic=True, color=LOCKED)
            value.font = Font(name=FONT, size=10, italic=True, color="0563C1", underline="single")
            link(value, key.table)
        elif heading:
            value.value = "(section)" if depth == 0 else "(group of the keys below)"
            style_body(value, italic=True, color=PALE)
        else:
            style_input(value, text=not key.type.startswith(("integer", "number")))
            ref = f"{get_column_letter(VALUE_COL)}{r}"
            if key.path == "project.config_version":
                value.value = contract_version()
            if key.type.startswith("list of"):
                pass  # comma-separated: the allowed values are listed, no single-value dropdown
            elif key.allowed and "<name>" not in " ".join(key.allowed):
                vals.add(ws, ref, "=" + lists.name_for(key.allowed, key.path.split(".")[-1]))
            elif key.allowed:  # metric names: custom:<name> is also allowed
                builtin = [a for a in key.allowed if "<" not in a]
                vals.add(ws, ref, "=" + lists.name_for(builtin, "builtin_metric"), strict=False)
            elif key.path in VARIABLE_REFS:
                vals.add(ws, ref, "=L_variable_names", strict=False)
            else:
                numeric_validation(ws, ref, key)
            if key.required == "Required":
                ws.conditional_formatting.add(ref, FormulaRule(formula=[f"LEN({ref})=0"], fill=fill(REQUIRED)))
    set_widths(ws, REF_WIDTHS)
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(REF_HEADERS))}{ws.max_row}"
    protect(ws)


@dataclass
class Column:
    key: str  # YAML key relative to the table entry (row 2)
    help: str
    width: float
    allowed: list[str]
    strict: bool = True
    variable_ref: bool = False
    numeric: Key | None = None


def column_from(key: Key, rel: str) -> Column:
    bits = [key.condition.rstrip(".") or key.required]
    is_list = key.type.startswith("list of")
    if key.default:
        bits.append(f"default {key.default}")
    if key.path in COLLAPSED:
        bits.append("name:type pairs separated by ';'")
    elif is_list:
        options = ", ".join(key.allowed)
        bits.append(f"comma-separated: {options}" if key.allowed and len(options) < 90 else
                    f"comma-separated; values listed on the {key.section} sheet" if key.allowed else "comma-separated")
    elif key.allowed:
        bits.append(" | ".join(key.allowed) if len(" | ".join(key.allowed)) < 90 else "see dropdown")
    elif key.constraints:
        bits.append(key.constraints)
    allowed = [a for a in key.allowed if "<" not in a]
    return Column(rel, " - ".join(bits), max(14, min(36, len(rel) + 4)),
                  [] if is_list else allowed, strict=not any("<" in a for a in key.allowed),
                  variable_ref=key.path in VARIABLE_REFS,
                  numeric=key if key.type in ("integer", "number") else None)


def write_table_sheet(wb: Workbook, title: str, intro: str, columns: list[Column], lists: Lists,
                      vals: Validations, extra: list[tuple[str, str]] | None = None) -> Worksheet:
    """Row 1: title band, row 2: YAML key, row 3: help, rows 4+: one entry per row."""
    ws = wb.create_sheet(title)
    ws.sheet_properties.tabColor = "548235"
    n_rows = TABLE_ROWS.get(title, DEFAULT_TABLE_ROWS)
    yaml_cols = len(columns)
    all_cols = yaml_cols + len(extra or [])
    ws.cell(row=1, column=1, value=intro)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=yaml_cols)
    style_header(ws.cell(row=1, column=1), BLUE)
    if extra:
        ws.cell(row=1, column=yaml_cols + 1, value="Profiling notes (not written to the YAML)")
        ws.merge_cells(start_row=1, start_column=yaml_cols + 1, end_row=1, end_column=all_cols)
        style_header(ws.cell(row=1, column=yaml_cols + 1), "548235")
    ws.row_dimensions[1].height = 22
    ws.row_dimensions[3].height = 60
    for i, col in enumerate(columns, start=1):
        style_header(ws.cell(row=2, column=i, value=col.key))
        ws.cell(row=2, column=i).font = Font(name="Consolas", size=10, bold=True, color="FFFFFF")
        style_body(ws.cell(row=3, column=i, value=col.help), italic=True, color=PALE)
        ws.column_dimensions[get_column_letter(i)].width = col.width
        rng = f"{get_column_letter(i)}4:{get_column_letter(i)}{n_rows + 3}"
        if col.variable_ref:
            vals.add(ws, rng, "=L_variable_names", strict=False)
        elif col.allowed:
            vals.add(ws, rng, "=" + lists.name_for(col.allowed, f"{title}_{col.key}"), strict=col.strict)
        elif col.numeric is not None:
            numeric_validation(ws, rng, col.numeric)
    for j, (key, help_text) in enumerate(extra or [], start=yaml_cols + 1):
        style_header(ws.cell(row=2, column=j, value=f"# {key}"), "548235")
        style_body(ws.cell(row=3, column=j, value=help_text), italic=True, color=PROFILE_FILL)
        ws.column_dimensions[get_column_letter(j)].width = 18
    for r in range(4, n_rows + 4):
        for c in range(1, all_cols + 1):
            numeric = c <= yaml_cols and columns[c - 1].numeric is not None
            style_input(ws.cell(row=r, column=c), text=not numeric)
    ws.freeze_panes = "B4"
    ws.auto_filter.ref = f"A3:{get_column_letter(all_cols)}{n_rows + 3}"
    protect(ws)
    return ws


def add_row_checks(ws: Worksheet, n_rows: int, header: list[str], rules: list[tuple[str, str]]) -> None:
    """Highlight the first cell of rows that break a rule; formulas use {column_key} placeholders."""
    letters = {k: get_column_letter(i) for i, k in enumerate(header, start=1)}
    last = get_column_letter(len(header))
    for formula, color in rules:
        expr = re.sub(r"\{(\w+)\}", lambda m: f"${letters[m.group(1)]}4", formula)
        ws.conditional_formatting.add(f"A4:{last}{n_rows + 3}", FormulaRule(formula=[expr], fill=fill(color)))


def table_columns(keys: list[Key], sheet: str) -> list[Column]:
    """One column per entry field of a table sheet, in schema order (first definition wins)."""
    cols: dict[str, Column] = {}
    for k in keys:
        if k.table == sheet and k.field and k.field not in cols:
            cols[k.field] = column_from(k, k.field)
    return list(cols.values())


def write_column_dictionary(wb: Workbook, keys: list[Key], lists: Lists, vals: Validations) -> None:
    cols = table_columns(keys, "Column_Dictionary")
    for c in cols:
        if c.key == "name":
            c.width = 26
        if c.key == "description":
            c.width = 36
    ws = write_table_sheet(wb, "Column_Dictionary", "variables[] - one row per dataset column (the target included)",
                           cols, lists, vals, extra=PROFILE_COLUMNS)
    n = TABLE_ROWS["Column_Dictionary"]
    wb.defined_names["L_variable_names"] = DefinedName(
        "L_variable_names", attr_text=f"{quote_sheetname(ws.title)}!$A$4:$A${n + 3}")
    header = [c.key for c in cols]
    add_row_checks(ws, n, header, [
        # E-LEAK-001: near_target feature without opt-in
        ('AND({dependency}="independent",{acquisition_time}="near_target",{allow_near_target_in_training}<>"true")', REQUIRED),
        # schema: ordinal needs categories; constant imputation needs fill_value; a target is a number or a class
        ('AND({type}="ordinal",LEN({categories})=0)', REQUIRED),
        ('AND({imputation}="constant",LEN({fill_value})=0)', REQUIRED),
        ('AND({dependency}="dependent",LEN({type})>0,NOT(OR({type}="numerical",{type}="categorical",{type}="boolean")))', REQUIRED),
        # a name without the three mandatory keys
        ('AND(LEN({name})>0,OR(LEN({type})=0,LEN({dependency})=0,LEN({acquisition_time})=0))', WARN),
    ])


def write_derived_features(wb: Workbook, keys: list[Key], lists: Lists, vals: Validations) -> None:
    cols = table_columns(keys, "Derived_Features")
    ws = write_table_sheet(wb, "Derived_Features", "feature_engineering.derived_features[] - one row per feature, in "
                           "dependency order (inputs defined above)", cols, lists, vals)
    add_row_checks(ws, DEFAULT_TABLE_ROWS, [c.key for c in cols], [
        ('AND({operation}="plugin",OR(LEN({plugin_class})=0,LEN({outputs})=0))', REQUIRED),
        ('AND(LEN({operation})>0,{operation}<>"plugin",LEN({plugin_class})+LEN({outputs})+LEN({uses_target})>0)', REQUIRED),
        ('AND({imputation}="constant",LEN({fill_value})=0)', REQUIRED),
    ])


def write_charts(wb: Workbook, keys: list[Key], lists: Lists, vals: Validations) -> None:
    groups = [k.path.split(".")[-1] for k in keys if re.fullmatch(r"visual_eda\.combinations\.\w+", k.path)]
    plot_types = list(dict.fromkeys(a for k in keys if k.table == "EDA_Charts" and k.field == "plot_type"
                                    for a in k.allowed))
    cols = [Column("chart_group", f"Required - {' | '.join(groups)}", 16, groups),
            Column("plot_type", "Required - must suit the group (see the visual_eda sheet)", 22, plot_types)]
    usage = {"variables": "univariate; correlation_heatmap (>= 2). Comma-separated",
             "x": "bivariate; faceted_scatter", "y": "bivariate; faceted_scatter", "hue": "faceted_scatter only"}
    for c in table_columns(keys, "EDA_Charts"):
        if c.key == "plot_type":
            continue
        c.help = usage.get(c.key, c.help)
        c.variable_ref = c.key != "variables"
        c.width = 30 if c.key == "variables" else 22
        cols.append(c)
    ws = write_table_sheet(wb, "EDA_Charts", "visual_eda.combinations - one row per chart", cols, lists, vals)
    add_row_checks(ws, DEFAULT_TABLE_ROWS, [c.key for c in cols], [
        ('AND({chart_group}="univariate",NOT(OR({plot_type}="hist_kde",{plot_type}="hist_kde_box",{plot_type}="bar_count")))', REQUIRED),
        ('AND({chart_group}="bivariate",NOT(OR({plot_type}="scatter_reg",{plot_type}="boxplot_strip",{plot_type}="rolling_trend")))', REQUIRED),
        ('AND({chart_group}="multivariate",NOT(OR({plot_type}="correlation_heatmap",{plot_type}="faceted_scatter")))', REQUIRED),
    ])


def write_candidates(wb: Workbook, keys: list[Key], lists: Lists, vals: Validations) -> None:
    cols = table_columns(keys, "Candidates")
    ws = write_table_sheet(wb, "Candidates", "modeling.candidates[] - one row per candidate model "
                           "(the baseline is on the modeling sheet)", cols, lists, vals)
    add_row_checks(ws, DEFAULT_TABLE_ROWS, [c.key for c in cols], [
        ('AND({type}="single",LEN({estimator})=0)', REQUIRED),
        ('AND(OR({type}="voting",{type}="stacking"),LEN({base_estimators})=0)', REQUIRED),
        ('AND({type}="stacking",LEN({meta_estimator.estimator})=0)', REQUIRED),
    ] if all(k in [c.key for c in cols] for k in ("estimator", "base_estimators", "meta_estimator.estimator")) else [])


def write_search_spaces(wb: Workbook, keys: list[Key], lists: Lists, vals: Validations) -> None:
    cols = table_columns(keys, "Search_Spaces")
    for c in cols:
        c.help = {"<candidate>": "Required - a candidate name from the Candidates sheet",
                  "<param>": "Required - parameter of that candidate's estimator"}.get(c.key, c.help)
    write_table_sheet(wb, "Search_Spaces", "hyperparameter_tuning.search_spaces - one row per tuned parameter",
                      cols, lists, vals)
    n = TABLE_ROWS["Search_Spaces"]
    wb.defined_names["L_candidate_names"] = DefinedName("L_candidate_names",
                                                        attr_text=f"Candidates!$A$4:$A${DEFAULT_TABLE_ROWS + 3}")
    vals.add(wb["Search_Spaces"], f"A4:A{n + 3}", "=L_candidate_names", strict=False)


def write_custom_metrics(wb: Workbook, keys: list[Key], lists: Lists, vals: Validations) -> None:
    write_table_sheet(wb, "Custom_Metrics", "evaluation.custom_metrics[] - one row per project metric",
                      table_columns(keys, "Custom_Metrics"), lists, vals)


def write_profile(wb: Workbook, lists: Lists, vals: Validations, keys: list[Key]) -> None:
    ws = wb.create_sheet("Dataset_Profile")
    ws.sheet_properties.tabColor = "C55A11"
    ws.append(["Topic", "Question", "Your answer", "Guidance", "Feeds YAML key"])
    for c in ws[1]:
        style_header(c)
    by_path = {k.path: k for k in keys}
    group = None
    for topic, question, guidance, feeds, options in PROFILE:
        if topic != group:
            ws.append([topic])
            r = ws.max_row
            for col in range(1, 6):
                style_body(ws.cell(row=r, column=col), bold=True, color=PALE)
            group = topic
        ws.append([topic, question, None, guidance, feeds])
        r = ws.max_row
        for col in (1, 2, 4, 5):
            style_body(ws.cell(row=r, column=col))
        ws.cell(row=r, column=5).font = Font(name="Consolas", size=9)
        style_input(ws.cell(row=r, column=3))
        if options == "yes_no":
            vals.add(ws, f"C{r}", "=" + lists.name_for(["yes", "no", "unknown"], "yes_no"))
        elif options == "metric":
            vals.add(ws, f"C{r}", "=" + lists.name_for([a for a in by_path["modeling.primary_metric"].allowed
                                                         if "<" not in a], "builtin_metric"), strict=False)
        elif options:
            vals.add(ws, f"C{r}", "=" + lists.name_for(by_path[options].allowed, options.split(".")[-1]))
    set_widths(ws, [18, 44, 40, 60, 40])
    ws.freeze_panes = "C2"
    protect(ws)


def write_instructions(wb: Workbook, keys: list[Key], fingerprint: str) -> None:
    ws = wb.active
    assert ws is not None
    ws.title = "Instructions"
    ws.sheet_properties.tabColor = NAVY
    set_widths(ws, [30, 100])
    version = contract_version()
    n = TABLE_ROWS["Column_Dictionary"] + 3
    letter = {c.key: get_column_letter(i) for i, c in enumerate(table_columns(keys, "Column_Dictionary"), start=1)}

    def var_range(field: str) -> str:
        return f"Column_Dictionary!${letter[field]}$4:${letter[field]}${n}"
    rows: list[tuple[str, str, str | None]] = [
        ("title", "Pipeline configuration intake template", None),
        ("text", (f"Configuration contract {version}  |  generated from specs/data/schemas/pipeline_config.schema.json "
                  "by tools/generators/make_intake_template.py"), None),
        ("blank", "", None),
        ("h", "Purpose", None),
        ("text", ("Collects everything needed to write pipeline_config.yaml (spec §3) for a new dataset. Each "
                  "section sheet lists every key of one top-level YAML section with its description, type, "
                  "default and allowed values; you type your choice in the yellow 'Your value' column."), None),
        ("blank", "", None),
        ("h", "How to fill it in", None),
        ("step", "1. Dataset_Profile: business context, file facts and governance answers.", "Dataset_Profile"),
        ("step", "2. Column_Dictionary: one row per dataset column (type, role, acquisition time, cleaning).", "Column_Dictionary"),
        ("step", "3. Section sheets from 'project' to 'prediction': fill the keys you want to set.", "project"),
        ("step", "4. Table sheets for repeated entries: derived features, charts, candidates, search spaces, custom metrics.", "Candidates"),
        ("step", ("5. Convert: python tools/scripts/intake_to_config.py <this file>.xlsx -o pipeline_config.yaml "
                  "(reports unreadable cells by sheet and cell, then checks the YAML with every data-free rule)."), None),
        ("step", "6. Run: python -m ml_cycle.cli --config pipeline_config.yaml --stage validate", None),
        ("blank", "", None),
        ("h", "Conventions", None),
        ("text", "Blank cell = the documented default (Default column). Keys without a default that are left blank are omitted.", None),
        ("text", "Lists: comma-separated values, e.g.  NA, N/A, -999. Use YAML flow syntax when a value contains a comma: [\"a,b\", c].", None),
        ("text", "Mappings (params, kwargs): YAML flow mapping, e.g.  {alpha: 1.0, max_iter: 500}.", None),
        ("text", "Booleans: true / false (dropdown). Numbers: plain digits with '.' as decimal separator.", None),
        ("text", "Paths: local and relative to the folder that will contain the YAML file; URLs are rejected (SEC-06).", None),
        ("text", "Names (project, candidates, derived features, metrics): letters, digits, '_' and '-' only; they become file names.", None),
        ("text", ("Leakage: mark every column with its acquisition_time. near_target features need an explicit opt-in; "
                  "after_target columns never become features (temporal-leakage-policy.md)."), None),
        ("text", "Labels are protected (no password) so the structure stays intact; unprotect from the Review tab if you must.", None),
        ("blank", "", None),
        ("h", "Colour legend", None),
        ("legend", "Your input", INPUT),
        ("legend", "Required and still empty / row breaks a rule", REQUIRED),
        ("legend", "Row incomplete (name without type, dependency or acquisition time)", WARN),
        ("legend", "Filled on another sheet (click the link)", LOCKED),
        ("legend", "Section or group heading", PALE),
        ("legend", "Profiling notes, not written to the YAML", PROFILE_FILL),
        ("blank", "", None),
        ("h", "Live checks", None),
        ("check", "Dataset columns declared (>= 2)", f"=COUNTA({var_range('name')})"),
        ("check", "Dependent variables (must be exactly 1, E-CFG-003)", f'=COUNTIF({var_range("dependency")},"dependent")'),
        ("check", "Independent features", f'=COUNTIF({var_range("dependency")},"independent")'),
        ("check", "near_target features (each needs allow_near_target_in_training, E-LEAK-001)",
         f'=COUNTIFS({var_range("dependency")},"independent",{var_range("acquisition_time")},"near_target")'),
        ("check", "sample_weight variables (at most 1, E-CFG-016)", f'=COUNTIF({var_range("type")},"sample_weight")'),
        ("check", "Candidate models", f"=COUNTA(Candidates!$A$4:$A${DEFAULT_TABLE_ROWS + 3})"),
        ("check", "Enabled outlier weights (must sum to 1.0, E-CFG-005)", "=_outlier_weight_sum"),
        ("blank", "", None),
        ("h", "Sheets", None),
    ]
    for section in SECTION_SHEETS:
        n = sum(1 for k in keys if k.section == section)
        rows.append(("sheet", section, f"{DESCRIPTIONS[section]} ({n} keys)"))
    for name, info in SHEET_INFO.items():
        rows.append(("sheet", name, info))
    rows += [
        ("blank", "", None),
        ("h", "Not covered here", None),
        ("text", ("HITL overrides (paths.hitl_overrides) are a separate YAML written after the eda stage "
                  "(specs/data/schemas/hitl_overrides.schema.json, ADR-006). Use exclude_from_training here "
                  "only for exclusions known up front."), None),
        ("text", ("To start from an existing configuration: python tools/scripts/intake_to_config.py "
                  "--prefill pipeline_config.yaml -o filled.xlsx"), None),
        ("text", ("Regenerate this workbook after any schema change: python tools/generators/make_intake_template.py "
                  "(add --check to verify coverage)."), None),
        ("text", f"Schema fingerprint: {fingerprint}", None),
    ]
    for kind, a, b in rows:
        ws.append([a if kind != "blank" else None])
        r = ws.max_row
        cell_a, cell_b = ws.cell(row=r, column=1), ws.cell(row=r, column=2)
        if kind == "title":
            cell_a.font = Font(name=FONT, size=18, bold=True, color=NAVY)
            ws.row_dimensions[r].height = 30
        elif kind == "h":
            cell_a.font = Font(name=FONT, size=12, bold=True, color="FFFFFF")
            for c in (cell_a, cell_b):
                c.fill = fill(BLUE)
        elif kind in ("text", "step"):
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
            cell_a.alignment = WRAP
            cell_a.font = Font(name=FONT, size=10)
            ws.row_dimensions[r].height = 15 * max(1, len(a) // 120 + 1)
            if kind == "step" and b:
                link(cell_a, b)
                cell_a.font = Font(name=FONT, size=10, color="0563C1", underline="single")
        elif kind == "legend":
            cell_a.value = None
            cell_a.fill = fill(b or "FFFFFF")
            cell_a.border = BORDER
            cell_b.value = a
            cell_b.font = Font(name=FONT, size=10)
        elif kind == "check":
            cell_a.font = Font(name=FONT, size=10)
            cell_a.alignment = WRAP
            cell_b.value = b
            cell_b.font = Font(name=FONT, size=10, bold=True)
            cell_b.alignment = Alignment(horizontal="left")
        elif kind == "sheet":
            link(cell_a, a)
            cell_a.font = Font(name=FONT, size=10, color="0563C1", underline="single")
            cell_b.value = b
            cell_b.font = Font(name=FONT, size=10)
            cell_b.alignment = WRAP
    protect(ws)


def write_meta(wb: Workbook, keys: list[Key], fingerprint: str) -> None:
    ws = wb.create_sheet("_meta")
    ws.append(["contract_version", contract_version()])
    ws.append(["schema_fingerprint", fingerprint])
    ws.append(["generator", "tools/generators/make_intake_template.py"])
    ws.append(["key_count", len(keys)])
    ws.sheet_state = "hidden"
    protect(ws)


def outlier_weight_formula(wb: Workbook, keys: list[Key]) -> None:
    """Defined name summing the weights of the enabled outlier detectors on the analytic_eda sheet."""
    ws = wb["analytic_eda"]
    rows = {str(ws.cell(row=r, column=1).value).strip(): r for r in range(2, ws.max_row + 1)}
    v = get_column_letter(VALUE_COL)
    terms = []
    for method in ("modified_z_score", "mean_std_z_score", "tail_percentile"):
        base = f"analytic_eda.outlier_detection.methods.{method}"
        terms.append(f'IF(analytic_eda!${v}${rows[base + ".enabled"]}="true",N(analytic_eda!${v}${rows[base + ".weight"]}),0)')
    wb.defined_names["_outlier_weight_sum"] = DefinedName("_outlier_weight_sum", attr_text="+".join(terms))


def build_workbook() -> Workbook:
    """The blank intake workbook, in memory."""
    schema = load_schema()
    keys = schema_keys(schema)
    missing = [k.path for k in keys if not k.description]
    if missing:
        raise SystemExit(f"keys without a description in {Path(__file__).name}: {missing}")
    fingerprint = schema_fingerprint(schema)
    wb = Workbook()
    write_instructions(wb, keys, fingerprint)
    lists = Lists(wb)
    vals = Validations()
    write_profile(wb, lists, vals, keys)
    write_column_dictionary(wb, keys, lists, vals)  # defines L_variable_names used below
    for section in SECTION_SHEETS:
        write_reference_sheet(wb, section, [k for k in keys if k.section == section], lists, vals)
    write_derived_features(wb, keys, lists, vals)
    write_charts(wb, keys, lists, vals)
    write_candidates(wb, keys, lists, vals)
    write_search_spaces(wb, keys, lists, vals)
    write_custom_metrics(wb, keys, lists, vals)
    outlier_weight_formula(wb, keys)
    write_meta(wb, keys, fingerprint)
    lists.ws.sheet_state = "hidden"
    order = ["Instructions", "Dataset_Profile", "project", "paths", "ingestion", "Column_Dictionary", "variables",
             "feature_engineering", "Derived_Features", "analytic_eda", "visual_eda", "EDA_Charts", "partitioning",
             "modeling", "Candidates", "hyperparameter_tuning", "Search_Spaces", "evaluation", "Custom_Metrics",
             "prediction", "Lists", "_meta"]
    wb._sheets = [wb[name] for name in order]  # openpyxl has no public reorder API
    wb.active = 0
    wb.properties.title = "Pipeline configuration intake template"
    wb.properties.creator = "tools/generators/make_intake_template.py"
    return wb


def build(output: Path = OUTPUT) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    build_workbook().save(output)
    return output


# --------------------------------------------------------------------------------------------
# Coverage check
# --------------------------------------------------------------------------------------------

def check(path: Path = OUTPUT) -> list[str]:
    """Problems that make the workbook out of date with the schema; empty when it is complete."""
    if not path.is_file():
        return [f"{path} does not exist: run python tools/generators/make_intake_template.py"]
    schema = load_schema()
    keys = schema_keys(schema)
    wb = load_workbook(path)
    problems = [f"no description for {k.path}" for k in keys if not k.description]
    meta = {r[0]: r[1] for r in wb["_meta"].iter_rows(values_only=True)}
    if meta.get("schema_fingerprint") != schema_fingerprint(schema):
        problems.append("workbook was generated from another version of the schema: regenerate it")
    listed: dict[str, str] = {}
    for section in SECTION_SHEETS:
        if section not in wb.sheetnames:
            problems.append(f"sheet {section} is missing")
            continue
        for (cell,) in wb[section].iter_rows(min_row=2, max_col=1, values_only=True):
            if cell:
                listed[str(cell).strip()] = section
    expected = {k.path for k in keys}
    problems += [f"schema key {p} has no row" for p in sorted(expected - set(listed))]
    problems += [f"row {p} is not a schema key" for p in sorted(set(listed) - expected)]
    problems += [f"{p} is on sheet {listed[p]}, expected {k.section}" for k in keys
                 for p in [k.path] if p in listed and listed[p] != k.section]
    headers = {sheet: {str(c.value) for c in wb[sheet][2] if c.value}
               for sheet in TABLES.values() if sheet in wb.sheetnames}
    for sheet in set(TABLES.values()) - set(headers):
        problems.append(f"sheet {sheet} is missing")
    for k in keys:  # every entry field of a repeated section needs a column on its table sheet
        if k.table in headers and k.field and k.field not in headers[k.table]:
            problems.append(f"{k.table} has no column for {k.path} (expected header {k.field!r})")
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify the workbook instead of writing it")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.check:
        problems = check(args.output)
        for p in problems:
            print(f"[intake-template] {p}")
        n = len(schema_keys(load_schema()))
        print(f"[intake-template] {'FAILED' if problems else 'OK'}: {n} schema keys checked")
        return 1 if problems else 0
    out = build(args.output)
    print(f"[intake-template] wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
