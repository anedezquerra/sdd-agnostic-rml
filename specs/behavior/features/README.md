# Feature File Conventions

These conventions keep the scenarios unambiguous, traceable and bindable to a single set of pytest-bdd step definitions in `tests/acceptance/`. `make spec-lint` enforces every rule marked **(checked)**.

## Steps
* Every step, after Scenario Outline values are substituted, matches exactly one pattern in [steps.md](steps.md), the step catalogue **(checked)**. Each catalogue pattern becomes one step definition; unused patterns are rejected **(checked)**.
* To express something new, first add a pattern to the catalogue (with its meaning), then use it. Prefer the generic setup steps (`the configuration key {string} is set to {value}`, `the column {string} contains the raw value {value} in {int} rows`) over new specialised wording.
* Outline cells that are substituted into a step must keep the step matchable: quote string values, and keep literal parentheses out of step text.

## Order of setup
A run fixes its configuration (by hash) and partitions when it is created (ADR-005, ADR-007). Therefore:
* Configuration and data changes go **before** the step that creates the run (`the pipeline runs with stage …` for a new run, or `the pipeline ran with stage … and created run …`).
* A Background must not create a run if its scenarios change configuration or data; use `the pipeline ran with stage {string} and created run {string} with the configuration key {string} set to {value}` for per-scenario variants.
* HITL scenarios set `paths.hitl_overrides` before the run is created and write only the overrides file afterwards.

## Tags
Every tag must match a row of this table **(checked)**; pytest registers each tag as a marker and runs with `--strict-markers`.

| Tag | Where | Meaning |
| :--- | :--- | :--- |
| `@P1` / `@P2` / `@P3` | feature | Implementation priority. P1 features back the four mandatory acceptance tests (spec §9.2). |
| `@stage-<name>`, `@acceptance-9.2.n`, `@spec-<section>` | feature | Main stage (`validate`, `eda`, `train`, `evaluate`, `predict`), mandatory acceptance test (n = 1…4), or specification section. |
| `@NFR-<area>` | feature | A non-functional requirement area defined in `specs/architecture/nfr/` (for example `@NFR-OPS`). |
| `@artifacts`, `@cli`, `@e2e`, `@feature-engineering`, `@hitl`, `@leakage`, `@run-lifecycle`, `@security` | feature | Topic. |
| `@FR-xxx-nn`, `@SEC-nn` | **scenario only** **(checked)** | The requirements this scenario verifies. Every requirement in the main specification and the threat model must be tagged on at least one scenario **(checked)**. |

## Codes
* Every code in `specs/behavior/matrices/error-policy.csv` must be asserted positively by at least one scenario (`the pipeline fails with error …`, `the run records warning|notice …`) **(checked)**.
* Every code a scenario asserts must exist in the catalogue **(checked)**.
* Configuration-only error codes also have an invalid fixture in `tests/fixtures/invalid/config/` that fails for exactly that code **(checked)**.

## Data
"The synthetic regression dataset" is the deterministic generator output defined in `specs/data/contracts/synthetic-dataset.md`; expected values in scenarios must be derivable from that contract or stated in the scenario.
