# CV Metrics Contract

**File:** `<temp_parquet_dir>/<run_id>-cv-metrics.parquet` (Snappy). Long format, written by the `train` stage (FR-MOD-05). One row per model × evaluation split × metric.

| Column | Type | Nullable | Definition |
| :--- | :--- | :--- | :--- |
| `run_id` | string | no | Run identifier |
| `model_name` | string | no | Baseline or candidate name |
| `model_role` | string | no | `naive` \| `baseline` \| `candidate` |
| `split` | string | no | `cv_fold` (CV enabled) \| `validation` (CV disabled) |
| `fold` | int32 | yes | Fold index `0 … n_splits-1` for `cv_fold`; null for `validation` |
| `metric` | string | no | Builtin metric name or `custom:<name>` |
| `value` | float64 | yes | Score on the held-out fold / validation set, original target scale; NaN when a non-selection custom metric failed (W-PLG-001) |
| `greater_is_better` | bool | no | From `metric-direction.csv` or the custom metric declaration |
| `fit_status` | string | no | `ok` \| `failed` (W-TRN-001; `value` is null) |
| `params_json` | string | no | JSON of the final estimator parameters (tuned or static); `{"strategy": "mean"}` or `"median"` for the naive reference |

Aggregates (mean, std) used for ranking are derived from this table and are not stored in it.
