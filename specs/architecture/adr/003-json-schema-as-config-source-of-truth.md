# ADR 003: JSON Schema as the Configuration Source of Truth

## Status
Accepted

## Context
The configuration contract was described in three places that disagreed: the YAML example in the main specification, `pipeline_config.schema.json` (which covered less than half of the keys), and NFR-CODE-02, which requires strict Pydantic v2 models. In a Spec-Driven Development repository exactly one artifact must be authoritative, and it must live in `specs/`.

Some rules cannot be expressed in JSON Schema: enabled outlier weights summing to 1.0, references from charts, splits and ensembles to declared variables and candidates, leakage governance, split/CV compatibility, and the estimator allow-list.

## Decision
1. `specs/data/schemas/pipeline_config.schema.json` (Draft 2020-12) is the **source of truth for configuration structure**: keys, types, enums, bounds, defaults, and simple conditionals. `additionalProperties: false` is used throughout so misspelled keys fail.
2. `make codegen` copies the schemas and decision tables into `src/ml_cycle/generated/specs/` (the engine validates against these copies at runtime) and writes the contract version to `generated/contract.py`; `make verify-drift` fails if they are stale. Generating Pydantic v2 models from the schema into `generated/types/` (e.g. with `datamodel-code-generator`) is the next step and follows the same rule: never edited by hand.
3. Cross-field and governance rules are hand-written validators in `src/ml_cycle/shared/config/` that wrap the generated models. Each rule has a stable code in `specs/behavior/matrices/error-policy.csv`; that CSV is the source of truth for semantic rules.
4. `tests/fixtures/valid/pipeline_config.yaml` is the reference configuration. The YAML block in the main specification reproduces it and must be kept identical (a contract test compares them).
5. The same pattern applies to `hitl_overrides.schema.json` and `run_manifest.schema.json`.
6. YAML is parsed as **YAML 1.2** with a safe loader that rejects duplicate keys (`ruamel.yaml`, `typ="safe"`). YAML 1.1 loaders such as PyYAML silently accept duplicate keys (last one wins), read `1e-8` as a string and `no` as `false`; each of those would turn a typo into a silent behavior change.
7. Per-type option rules and defaults live in `specs/behavior/matrices/variable-option-compatibility.csv`, and `project.config_version` declares which contract version a configuration targets.

## Consequences
* One authoritative place per concern: structure in JSON Schema, semantics in the error-policy matrix.
* Leakage rules are deliberately **not** encoded in JSON Schema, so they fail with the domain-specific code `E-LEAK-001` instead of a generic `E-CFG-002`.
* `tools/validators/validate_specs.py` (run by `make spec-lint`) and `tests/contract/` validate every fixture against the schema, check that the spec's YAML block equals the reference fixture, and check that every error code is defined once and used.
* Adds a code-generation dependency to the dev toolchain.
