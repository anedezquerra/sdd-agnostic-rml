# Non-Functional Requirements: Performance & Operational Robustness

## 1. Supported operating envelope (NFR-PERF)
| Dimension | Supported | Notes |
| :--- | :--- | :--- |
| Rows | up to 1,000,000 | Beyond this the pipeline may work but is not tested. |
| Raw columns | up to 500 | After onehot expansion, at most 5,000 model features. |
| Memory | 16 GB RAM for the upper envelope | Peak memory must stay below 4× the in-memory size of the validated snapshot, excluding estimator internals. |
| Machine | single machine, single process (estimators may use threads) | Distributed execution is a non-goal. |

Performance targets on the reference configuration with tuning disabled, measured on a 4-core / 16 GB machine:
* `validate` on 100,000 rows × 50 columns: under 60 seconds.
* `eda` on the same data: under 5 minutes.
* `predict` on 100,000 rows: under 60 seconds.

`tests/performance/` generates synthetic data at these sizes (see `specs/data/contracts/synthetic-dataset.md`) and records timings; a target miss is a failing test.

## 2. Atomic, verifiable artifacts (NFR-OPS-01)
* Every artifact is written to a temporary file in its target directory (`.<name>.tmp-<pid>`) and then renamed, so a crash never leaves a partially written file under its final name. Once a target is complete, temporary files that a killed process left for it are removed, so retrying the stage leaves none behind.
* The manifest is rewritten atomically after each artifact is registered.
* Before a stage consumes an upstream artifact, it recomputes the SHA-256 and compares it with the manifest (`E-RUN-006`).

## 3. Concurrency (NFR-OPS-02)
* Run creation uses exclusive file creation of the manifest; collisions advance the `run_id` by one second (FR-RUN-01).
* One invocation at a time per run, enforced by `<run_id>.lock` (FR-RUN-04). The lock records host, process id and start time. Locks of dead processes on the same host are reclaimed (`W-RUN-001`); any other held lock is `E-RUN-004`.
* Independent runs may execute concurrently in the same directories.

## 4. Interruption and failure (NFR-OPS-03)
* SIGINT/SIGTERM: the current stage is marked `failed` with `E-RUN-005`, the lock is released, the process exits with code 130.
* SIGKILL cannot be handled: the stage stays `running` and the lock stays held by the dead process. The next invocation with `--run-id` reclaims the lock (`W-RUN-001`) and retries the stage.
* Unexpected exceptions: `E-INT-001`, full traceback in the daily log, user-facing message without traceback, exit code 1.
* A failed stage can be retried with `--run-id` (FR-RUN-03).

## 5. Logging (NFR-OPS-04)
The daily log `<logs_dir>/yyyy-mm-dd.log` (UTC date) is JSON Lines; each line is one event:

```json
{"ts": "2026-11-19T14:03:22.418Z", "level": "WARNING", "run_id": "2026-11-19-140301", "stage": "validate", "code": "W-ING-003", "message": "2 values of sensor_temp_c could not be parsed and were set to missing", "context": {"variable": "sensor_temp_c", "count": 2}}
```

* `level` ∈ `DEBUG`, `INFO`, `WARNING`, `ERROR`. Every `E-`, `W-` and `I-` code is logged with its code.
* Raw data values are logged only as counts or, for identifiers, at most 5 sample keys.
* Lines are appended with a single write call so concurrent runs do not interleave partial lines.

## 6. Time budgets (NFR-OPS-05)
* Optuna studies are bounded by `timeout_seconds` (I-TRN-001).
* Long-running stages emit an `INFO` progress event at least every 60 seconds (model, fold, trial), so a stuck run is distinguishable from a slow one.
