# ADR 006: Human-in-the-Loop Overrides as a Separate Allow-Listed File

## Status
Accepted

## Context
Principle 1.2.3 promises that EDA recommendations "can be reviewed and overridden in YAML prior to model training", but specification 2.0 defined no format, location or merge rule. Letting the reviewer edit `pipeline_config.yaml` directly would (a) break run continuation, because the base configuration hash changes (ADR-005), and (b) allow leakage governance to be silently relaxed between EDA and training, e.g. by reclassifying an `after_target` variable.

## Decision
1. Overrides live in a separate YAML file referenced by `paths.hitl_overrides`, validated against `specs/data/schemas/hitl_overrides.schema.json`.
2. The path is set in the base configuration when the run is created (the configuration hash is fixed per run, ADR-005); the file is read at the **start of `train`**, so it can be written after `eda` of the same run.
3. Only an allow-list of keys is overridable: per-variable preprocessing choices and `exclude_from_training`, the outlier `training_action`, candidate `enabled` flags, and the tuning master switch. Everything else is `E-HITL-002`. Governance fields (`acquisition_time`, `allow_near_target_in_training`, `dependency`, `type`), partitioning and seeds are never overridable.
4. Variables and candidates are matched by name (`E-HITL-003` for unknown names); the merged configuration is fully re-validated.
5. Every applied override is recorded as `key / before / after` in the run manifest and in the training report, and the merged configuration is what the model bundle freezes.

## Consequences
* Reviewer decisions are explicit, diffable and auditable.
* Leakage governance stays a property of the base configuration, which is hashed and immutable within a run.
* Changes outside the allow-list require a new run with an edited base configuration, which is intentional.
