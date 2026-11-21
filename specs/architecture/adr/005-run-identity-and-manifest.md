# ADR 005: Run Identity and Manifest-Based Artifact Resolution

## Status
Accepted

## Context
Specification 2.0 named every artifact with "the execution timestamp" and allowed stages to run in separate CLI invocations (`eda`, then a reviewer edits the configuration, then `train`). A separate invocation has a different timestamp, so `train` had no defined way to find the validated snapshot, and `evaluate` had no defined way to find the test split and the bundles. Globbing for "the newest file" is non-deterministic and unsafe when runs overlap.

## Decision
1. A **run** is the unit of identity. Its `run_id` is `yyyy-mm-dd-HHMMSS` at the start of its first stage, and it prefixes every artifact the run produces, whichever invocation produced it.
2. Each run owns a **manifest** (`<manifests_dir>/<run_id>-run-manifest.json`, schema `specs/data/schemas/run_manifest.schema.json`) listing stage statuses, artifact paths and SHA-256 hashes, error and warning codes, config and dataset hashes, HITL overrides, the promotion decision and the environment.
3. Stages locate upstream artifacts **only** via the manifest. Continuing a run requires an explicit `--run-id`; there is no implicit "latest run" resolution.
4. Completed stages are immutable (`E-RUN-001` on re-run); failed stages may be retried.
5. A continued run must use a byte-identical base configuration (`E-RUN-003`); training-time changes are expressed as HITL overrides (ADR-006).
6. The `predict` stage creates its own inference run whose manifest references the source bundle, its hash and its `source_run_id`.

## Consequences
* HITL workflows (`eda` → review → `train --run-id …`) are well defined and auditable.
* Artifacts of one run sort together and are traceable to an exact configuration and dataset.
* Two runs started in the same second collide (`E-RUN-001`); acceptable for a batch tool, and the user simply re-invokes.
* The manifest is the integration point for contract tests (`tests/contract/`) and reproducibility checks.
