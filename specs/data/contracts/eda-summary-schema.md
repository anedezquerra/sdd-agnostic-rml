# EDA Summary Contract

**File:** `<temp_parquet_dir>/<run_id>-eda-summary.parquet` (Snappy). One row per declared variable, in declaration order. Written by the `eda` stage (FR-EDA-05). Statistics cover the analysed rows: Train+Val by default, all rows when `analytic_eda.include_test_rows: true` (ADR-007).

| Column | Type | Nullable | Definition |
| :--- | :--- | :--- | :--- |
| `variable` | string | no | Variable name |
| `type` | string | no | Declared `type` |
| `dependency` | string | no | Declared `dependency` |
| `acquisition_time` | string | no | Declared `acquisition_time` |
| `leakage_flag` | string | no | `none` \| `near_target_allowed` \| `after_target_stripped` \| `target` |
| `n_rows` | int64 | no | Rows analysed (Train+Val by default) |
| `n_missing` | int64 | no | Missing values after sentinel normalization and range handling |
| `missing_pct` | float64 | no | `100 * n_missing / n_rows` |
| `missingness_recommendation` | string | no | `keep_variable` \| `analyze_imputation` \| `drop_variable` (FR-EDA-01) |
| `n_out_of_range` | int64 | yes | Values outside `[min_value, max_value]` before the action was applied; null when no bounds are declared |
| `out_of_range_pct` | float64 | yes | `100 * n_out_of_range / n_rows` |
| `n_unique` | int64 | no | Distinct non-missing values |
| `mean`, `std`, `min`, `q1`, `median`, `q3`, `max` | float64 | yes | Numerical variables only |
| `skewness`, `excess_kurtosis` | float64 | yes | Numerical variables only |
| `n_outliers_composite` | int64 | yes | Rows with $S_i \ge$ `combined_score_cutoff` (numerical independent variables only) |
| `outlier_pct` | float64 | yes | `100 * n_outliers_composite / non-missing count` |
| `pearson_with_target`, `spearman_with_target` | float64 | yes | Numerical independent variables only |
| `mutual_info_with_target` | float64 | yes | Independent variables (seeded with `random_state`) |
| `vif` | float64 | yes | Numerical independent variables when `compute_vif: true` |
| `high_corr_partners` | list<string> | no | Variables whose pairwise correlation exceeds `high_corr_threshold` (empty list if none) |

The target's own diagnostics (normality p-values, zero inflation, quantile-bin shares) appear in the EDA report's **Target Diagnostics** section, not in this table.
