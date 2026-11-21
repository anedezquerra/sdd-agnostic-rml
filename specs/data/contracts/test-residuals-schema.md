# Test Residuals Contract

**File:** `<temp_parquet_dir>/<run_id>-test-residuals.parquet` (Snappy). Written by the `evaluate` stage (FR-EVL-03). One row per Test row × evaluated model (baseline and champion; a single set of rows with role `baseline_champion` when they coincide).

| Column | Type | Nullable | Definition |
| :--- | :--- | :--- | :--- |
| *each `id` variable* | as declared | no | Primary-key columns, original names |
| `model_name` | string | no | Model evaluated |
| `model_role` | string | no | `baseline` \| `champion` \| `baseline_champion` |
| `y_true` | float64 | no | Observed target, original scale |
| `y_pred` | float64 | no | Prediction, original scale |
| `residual` | float64 | no | `y_true - y_pred` |
| `abs_error` | float64 | no | `abs(residual)` |
| `pct_error` | float64 | yes | `100 * residual / y_true`; null when `y_true == 0` |
| `target_quantile_bin` | int16 | no | `1 … quantile_bins`, bin edges computed on the Train+Val target |
| `outside_training_range` | bool | no | `y_pred` outside the bundle's `target_range` |
| `is_composite_outlier` | bool | no | Row flagged by the composite outlier rule using thresholds learned on training rows |

Rows appear in Test-partition order. `y_pred` must equal the bundle's `pipeline.predict` output on `<run_id>-test.parquet` exactly.
