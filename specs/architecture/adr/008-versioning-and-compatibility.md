# ADR 008: Versioning and Compatibility Policy

## Status
Accepted

## Context
Several artifacts carry versions (`project.config_version`, the bundle and manifest `schema_version`, the engine package version) but nothing defined what makes a change breaking, how long old artifacts stay readable, or what `make spec-diff` should check. Without a policy, a project that pins a configuration or keeps old model bundles cannot know whether an engine upgrade will break it. This matters most when the repository is used as a template for many projects.

## Decision

### 1. Versioned contracts
| Contract | Version field | Format |
| :--- | :--- | :--- |
| Configuration (`pipeline_config.schema.json`, `hitl_overrides.schema.json`, decision matrices that constrain configuration) | `project.config_version`; the main specification header states the current contract version | `major.minor` |
| Run manifest (`run_manifest.schema.json`) | `schema_version` | `major.minor` |
| Model bundle (`model-bundle-schema.md`) | `schema_version` | `major.minor` |
| Engine (`ml_cycle` package) | package version | semantic versioning `major.minor.patch` |
| Error codes (`error-policy.csv`) | none: codes are append-only | — |

### 2. What is breaking (requires a major bump)
For configuration and manifest schemas, any change that can make a previously valid document invalid or change its meaning:
* removing or renaming a property, or adding a **required** property;
* removing an enum value, narrowing a type, tightening a bound (`minimum`, `maximum`, `minLength`, …), or making `additionalProperties` stricter;
* changing a **default** value (silently changes behavior of configs that omit the key);
* changing a semantic rule so that a valid configuration now fails, or the same configuration produces a different model.

For bundles: any change to the dictionary keys or their meaning that an older or newer engine could not read.

### 3. What is additive (requires a minor bump)
Adding an optional property with a default that preserves previous behavior, adding an enum value, relaxing a bound, adding an error or warning code, adding a decision-table row that only allows more.

### 4. Compatibility guarantees
* An engine supports exactly one configuration **major** version and every minor version up to its own (`E-CFG-015` otherwise). Engine major = configuration major.
* A deprecated configuration key keeps working for at least one further minor version and raises `W-CFG-002` naming its replacement; it is removed only in the next major. The deprecation table is `specs/behavior/matrices/deprecated-keys.csv` (deprecated key path → replacement path and the major version that removes it), copied into the engine by `make codegen`; the engine and moves each deprecated key to its replacement before schema validation; when both are given, the replacement wins. Contract 2.5 deprecates no key.
* The engine reads bundles and manifests with the same major version and a minor version not above its own. Anything else is `E-PRD-006` (bundles) or `E-RUN-007` (manifests). Old runs are never migrated in place; re-run them with the new engine.
* Error codes are never renumbered or reused; a retired code leaves a gap.

### 5. Enforcement (`make spec-diff`)
`tools/validators/spec_diff.py` compares each schema with its version on the base branch (default `origin/main`), classifies every difference as breaking or additive by the rules above, and fails when:
* there is a breaking change without a major bump of the matching version, or
* there is an additive change without at least a minor bump.

The configuration contract version is read from the reference fixture `project.config_version`; `make spec-lint` checks that the specification header states the same version.

## Consequences
* Projects can pin an engine major version and upgrade minor versions safely.
* Changing a default is deliberately expensive (major bump); prefer adding a new key.
* `spec-diff` covers JSON Schemas automatically; changes to semantic rules (matrices, prose) still need reviewer judgement, guided by section 2.
