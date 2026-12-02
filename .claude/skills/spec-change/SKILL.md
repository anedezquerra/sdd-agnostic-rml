---
name: spec-change
description: Walk a behaviour change through this repository's spec-driven loop - edit the spec, lint and version-check it, regenerate, write the failing test, implement, verify, then record it in the CHANGELOG and FILES.md. Use for any new feature, rule, configuration key, schema field, decision-table row or behaviour fix in ml_cycle. For a new error, warning or info code use add-error-code instead.
---

# Spec change

Every behaviour change goes spec → codegen → failing test → code, in that order. Do the steps in order; do not skip a check because the change looks small. Where `make` is missing, run the recipe from the Makefile directly (see CLAUDE.md).

## 1. Find what the change touches
Read the relevant parts before editing anything:
- **Requirement text:** `specs/agnostic_regression_ml_lifecycle_specification.md` (requirements are `**FR-XXX-NN**` / `**SEC-NN**`), or the NFR files in `specs/architecture/nfr/`.
- **Configuration shape:** `specs/data/schemas/pipeline_config.schema.json` (and `hitl_overrides.schema.json`, `run_manifest.schema.json`).
- **Decision tables:** `specs/behavior/matrices/*.csv` (estimator registry, variable options, derived-feature operations, error policy, deprecated keys, …).
- **Behaviour:** `specs/behavior/features/*.feature` and the step catalogue `specs/behavior/features/steps.md`.
- **Decisions:** `specs/architecture/adr/`. If the change is an architectural trade-off, write a new ADR (next number, same sections: Status, Context, Decision, Consequences) and link it from the specs it affects.

State which requirement IDs the change serves. A change with no requirement gets one in the specification first.

## 2. Edit the specs
- Edit the specification text, schema, matrix rows and feature scenarios together, so they say the same thing.
- **Schema or configuration-constraining matrix changed?** Decide breaking vs additive by ADR-008 §2–3 and bump the contract: `project.config_version` in `tests/fixtures/valid/pipeline_config.yaml` **and** the "Configuration Contract Version" in the main specification header. Breaking → major, additive → minor. A new required key or changed default is breaking.
- **New scenario:** prefer a new `Examples:` row of an existing `Scenario Outline` whose steps already exist. A new step text must first be added to `steps.md`, then implemented in `tests/acceptance/steps_*.py`. Tag it with its requirement IDs plus tags from `specs/behavior/features/README.md`, and bind it in the matching `tests/acceptance/test_<stage>_scenarios.py` `*_SCENARIOS` mapping.
- **Reference configuration changed?** Keep the YAML block in the main specification equal to `tests/fixtures/valid/pipeline_config.yaml`, then regenerate the invalid fixtures (`python tools/generators/make_invalid_fixtures.py`) and the intake workbook (`python tools/generators/make_intake_template.py`).

## 3. Check the specs
```
python tools/validators/validate_specs.py            # make spec-lint: all checks must pass
python tools/validators/spec_diff.py --base origin/main   # make spec-diff: version bump matches the change
```
Fix every finding before going on. Do not weaken a check to make it pass.

## 4. Regenerate
```
python tools/generators/codegen.py                    # make codegen
git status --porcelain -- src/ml_cycle/generated docs/rendered
```
Commit the regenerated files with the spec change. Never edit `src/ml_cycle/generated/` by hand.

## 5. Write the failing test first
- Pure rule or calculation → `tests/unit/`; adapter or file behaviour → `tests/integration/`; spec/schema/fixture agreement → `tests/contract/`; user-visible behaviour → the acceptance scenario from step 2.
- Run it and confirm it fails for the expected reason before implementing.

## 6. Implement
- Pure logic in `src/ml_cycle/core/` (no I/O, no `adapters` or plotting imports); CLI, files and charts in `src/ml_cycle/adapters/`; cross-cutting code in `src/ml_cycle/shared/`.
- Read tables from `ml_cycle/generated/` (for example `load_registry(GENERATED)`) instead of copying them into code.
- Configuration rules that need no data belong in `src/ml_cycle/core/domain/config_rules.py`, which spec-lint also uses as its oracle.

## 7. Verify
```
python -m ruff check .
python -m mypy
python -c "from importlinter.cli import lint_imports_command; lint_imports_command()"
python -m pytest tests/unit tests/integration tests/contract -q --cov --cov-report=term-missing
python -m pytest tests/acceptance -q -n auto -k "<words from the affected scenario names>"
```
The full acceptance suite takes hours locally; run the affected scenarios and let CI run the rest. Say plainly which suites were run and which were left to CI.

## 8. Record it
- `CHANGELOG.md` → `[Unreleased]`, under the section of each folder touched: Specifications (`specs/`), Implementation (`src/ml_cycle/`), Tooling. Mention the contract bump if there was one.
- `FILES.md` → update the entry of every file whose purpose changed; add entries for new files.
- Engine version: a contract major bump also bumps the engine major in `pyproject.toml` (engine major = configuration major, ADR-008 §4).

## 9. Hand over
Commit on a branch (never on `main`), with no attribution lines. Ask before pushing. Give the maintainer a pull-request description that follows `.github/PULL_REQUEST_TEMPLATE/pull_request_template.md`: summary, requirement IDs, contract bump, and the ticked checklist with what was actually run.
