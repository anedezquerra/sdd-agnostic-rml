# Pipeline Lifecycle State Machine

## Objective
Defines which stages a CLI invocation executes, in which order, and how a run's state evolves across invocations (spec §2.2–§2.4, ADR-005, ADR-006, ADR-007).

## Run-level states

```mermaid
stateDiagram-v2
    [*] --> RESOLVE_RUN
    RESOLVE_RUN --> VALIDATE: new training run (mode validate | eda | train | all)
    RESOLVE_RUN --> EDA: --run-id, mode eda, validate completed
    RESOLVE_RUN --> TRAIN: --run-id, mode train, validate completed
    RESOLVE_RUN --> EVALUATE: --run-id, mode evaluate, train completed
    RESOLVE_RUN --> PREDICT: new inference run (mode predict)
    RESOLVE_RUN --> FAILED: E-CLI-001 / E-RUN-001..004

    VALIDATE --> EDA: mode in {eda, all}
    VALIDATE --> TRAIN: mode train (eda recorded as skipped)
    VALIDATE --> COMPLETED: mode validate
    EDA --> TRAIN: mode all
    EDA --> COMPLETED: mode eda
    TRAIN --> EVALUATE: mode all
    TRAIN --> COMPLETED: mode train
    EVALUATE --> COMPLETED
    PREDICT --> COMPLETED

    VALIDATE --> FAILED: any E-* code
    EDA --> FAILED: any E-* code
    TRAIN --> FAILED: any E-* code (incl. E-HITL-*)
    EVALUATE --> FAILED: any E-* code
    PREDICT --> FAILED: any E-* code

    COMPLETED --> [*]: release lock, exit 0
    FAILED --> [*]: release lock, exit 1 (2 for E-CLI-001, 130 for E-RUN-005)
```

## Transition table

| From | To | Guard | Actions |
| :--- | :--- | :--- | :--- |
| `RESOLVE_RUN` | `VALIDATE` | No `--run-id`; mode ∈ {validate, eda, train, all} | Create `run_id` (UTC; advance one second on collision, at most 60 times, else `E-RUN-001`) by exclusively creating the manifest; acquire lock; record `config_sha256` |
| `RESOLVE_RUN` | `EDA` / `TRAIN` / `EVALUATE` | `--run-id` given; prerequisite stage `completed`; base config hash matches; target stage not `completed`; lock free or stale | Acquire lock (`W-RUN-001` when reclaiming a stale one); load manifest |
| `RESOLVE_RUN` | `PREDICT` | Mode predict; no `--run-id`; bundle path from `--model` or `prediction.model_bundle` | Create inference run and manifest (`kind: inference`); acquire lock |
| `RESOLVE_RUN` | `FAILED` | Disallowed flag combination (`E-CLI-001`), stage already completed (`E-RUN-001`), unknown run or missing prerequisite (`E-RUN-002`), config hash mismatch (`E-RUN-003`), lock held (`E-RUN-004`) | No artifacts written |
| `VALIDATE` | next | No `E-*` code | Persist validated snapshot and **partitions** (ADR-007); record dataset and plugin hashes |
| `EDA` | — | On entry | Verify partition hashes (`E-RUN-006`); analyse Train+Val unless `include_test_rows` |
| `TRAIN` | — | On entry | Verify partition hashes; read and merge HITL overrides (§2.4); record applied overrides |
| `EVALUATE` | — | On entry | Verify bundle (SEC-01) and Test partition hashes; first read of the Test partition |
| any stage | `FAILED` | An `E-*` code is raised, SIGINT/SIGTERM (`E-RUN-005`) or an unexpected exception (`E-INT-001`) | Mark the stage `failed` with its codes; later stages are not started; release lock |

## Invariants
1. Stage order within a run is always `validate` < `eda` < `train` < `evaluate`; `eda` may be `skipped`, the others may not.
2. A `completed` stage is never re-executed within the same run; a `failed` stage may be retried with `--run-id`.
3. The Test partition is written by `VALIDATE` and first read in `EVALUATE`.
4. HITL overrides are read only on entry to `TRAIN`.
5. Every exit leaves the manifest with no stage in status `running` and no lock held by the exiting process.
6. At most one invocation operates on a run at any time.
