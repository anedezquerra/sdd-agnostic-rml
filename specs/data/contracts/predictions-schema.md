# Predictions & Inference Audit Contract

## Predictions
**File:** `<temp_parquet_dir>/<run_id>-predictions.parquet` (Snappy). One row per input row, in input order (FR-PRD-03).

| Column | Type | Nullable | Definition |
| :--- | :--- | :--- | :--- |
| `row_index` | int64 | no | 0-based position of the row in the input file |
| *each `id` variable* | as declared | yes | Copied from input when present |
| `prediction` | float64 | no | Prediction on the original target scale |
| `model_name` | string | no | From bundle metadata |
| `source_run_id` | string | no | `run_id` of the training run that produced the bundle |
| `had_out_of_range` | bool | no | At least one feature value of this row was out of range (W-PRD-003) |

## Inference Audit Log
**File:** `<logs_dir>/<run_id>-inference-audit.json`

```json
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
  "out_of_range": {"sensor_temp_c": {"count": 3, "action": "coerce_to_nan"}, "near_event_pressure": {"count": 1, "action": "clip_to_bounds"}},
  "leakage_audit": [{"variable": "near_event_pressure", "acquisition_time": "near_target", "code": "W-LEAK-001"}],
  "unseen_categories": {"region_code": 5},
  "drift": {"sensor_temp_c": {"psi": 0.31, "warning": true}, "region_code": {"psi": 0.02, "warning": false}},
  "extrapolation_share": 0.004,
  "versions": {"bundle": {"scikit-learn": "1.5.2"}, "runtime": {"scikit-learn": "1.5.2"}},
  "warnings": ["W-PRD-001", "W-PRD-002", "W-PRD-003", "W-PRD-004", "W-PRD-005"],
  "notices": ["I-PRD-001"]
}
```

Invariant: `rows_in == rows_scored`.
