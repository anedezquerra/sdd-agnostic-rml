---
name: add-error-code
description: Add a new error, warning or info code (E-*, W-*, I-*) to ml_cycle - the error-policy row, the specification text, the contract decision, the rule in code, the invalid fixture for configuration-only codes, and the scenario that asserts it. Use whenever a new failure or notice needs a stable code, or when spec-lint reports a code that is undefined, unused, unasserted or missing a fixture.
---

# Add an error code

Codes are the stable contract between the engine, its reports and its users. They live in `specs/behavior/matrices/error-policy.csv` and are **append-only**: never renumber, reuse or delete one (a retired code leaves a gap, ADR-008 §4). Follow the `spec-change` order: spec, codegen, failing test, code. Where `make` is missing, run the Makefile recipe directly (see CLAUDE.md).

## 1. Pick the code
- **Prefix = severity:** `E-` error (the stage fails), `W-` warning (the run continues, the user should act), `I-` info (recorded for the audit trail). spec-lint checks that the prefix matches the `severity` column.
- **Area:** reuse an existing one (`CFG`, `CLI`, `FE`, `HITL`, `ING`, `INT`, `IO`, `LEAK`, `PLG`, `PRD`, `PRT`, `RUN`, `SEC`, `TRN`, `EVL`, `VIS`). A new area needs a reason.
- **Number:** one more than the highest number ever used for that prefix and area (check `git log -p -- specs/behavior/matrices/error-policy.csv` if a gap might be a retired code). Three digits.
- Check the code does not already exist: `grep -rn "<CODE>" specs src tests tools`.

## 2. Add the policy row
Append to `specs/behavior/matrices/error-policy.csv`, keeping the header width (`code,severity,detected_in,condition,behavior,spec_ref`):
- `detected_in`: `cli`, `validate`, `eda`, `train`, `evaluate`, `predict` or `any`, several joined with `|`.
- `condition`: when it fires, concrete enough to test. Quote the field if it contains a comma.
- `behavior`: what the engine does (exit code, what is written or skipped, what is logged).
- `spec_ref`: the requirement IDs (`FR-…`, `SEC-…`, ADRs) it enforces. Every `FR-`/`SEC-` ID must exist in the specification or the threat model.

## 3. Say it in the specification
Name the code in the requirement text of `specs/agnostic_regression_ml_lifecycle_specification.md` (or the NFR, contract or ADR it belongs to), the way existing requirements do ("…violations are `E-CFG-019`"). spec-lint fails on a code that is defined but never used.

## 4. Decide the contract bump (ADR-008)
- A new `W-`/`I-` code, or an `E-` code for a case that already failed under another code, is **additive** → minor bump.
- A new `E-` rule that makes a previously valid configuration fail is **breaking** → major bump (and engine major).
- Bump `project.config_version` in `tests/fixtures/valid/pipeline_config.yaml` and the "Configuration Contract Version" in the specification header together. State the reasoning in the CHANGELOG.

## 5. Write the scenario that asserts it
Every code must be positively asserted by a scenario step of the form `error "<CODE>"`, `warning "<CODE>"` or `notice "<CODE>"` (spec-lint `code-assertions`).
- Prefer a new `Examples:` row in an existing `Scenario Outline` that already ends with `Then the pipeline fails with error "<code>"` (`feature-engineering.feature`, `data-ingestion.feature` and `evaluation.feature` have such outlines; find them with `grep -n 'error "<code>"' specs/behavior/features/*.feature`). Otherwise add a scenario next to its closest relative: `config-validation.feature` asserts most configuration codes one scenario each, for example `Then the pipeline fails with error "E-CFG-004"`.
- A new step text goes into `specs/behavior/features/steps.md` first, then into `tests/acceptance/steps_*.py`. A new scenario is bound in `tests/acceptance/test_<stage>_scenarios.py`.

## 6. Configuration-only codes: add the invalid fixture
A code is configuration-only when `validate` can decide it from the configuration and files next to it, without data.
1. Implement it in `config_semantics` in `src/ml_cycle/core/domain/config_rules.py`, using its local helper `add("<CODE>", "<message>")`. That function is both the engine's rule and spec-lint's oracle (through `tools/validators/config_semantics.py`).
2. Add `"<CODE>"` to `CONFIG_ONLY_CODES` in `tools/validators/validate_specs.py`. If the oracle cannot decide it without estimator introspection or data, also add it to `ORACLE_GAPS` with a comment.
3. Add a case to `CASES` in `tools/generators/make_invalid_fixtures.py`: `(code, slug, description, mutation)`, a single minimal change to the reference configuration that triggers this code **and no other error**.
4. Regenerate: `python tools/generators/make_invalid_fixtures.py`. It writes `tests/fixtures/invalid/config/<CODE>-<slug>.yaml` with its `# expect:` header; never hand-edit that folder.

## 7. Runtime codes: raise or record it in the engine
- Errors: `raise PipelineError(Finding("<CODE>", message, context))` from `ml_cycle.shared.errors`. Every `E-` finding found in one pass should be reported together (pass a list). The exit code is 1, except for the codes `exit_code_for` handles.
- Warnings and info: `notices.add("<CODE>", message, **context)` on the stage's `Notices`; they reach the manifest, the log and the reports.
- Put the condition in `src/ml_cycle/core/` when it is pure logic, in `src/ml_cycle/adapters/` when it is about files or the CLI.
- `I-LEAK-*` and `W-LEAK-*` codes are added to the leakage-audit block of the reports automatically from the error policy.

## 8. Check and test
```
python tools/generators/codegen.py                    # copies error-policy.csv into ml_cycle/generated
python tools/validators/validate_specs.py             # error-codes, invalid-fixtures, code-assertions, traceability
python tools/validators/spec_diff.py --base origin/main
python -m pytest tests/unit tests/integration tests/contract -q
python -m pytest tests/acceptance -q -n auto -k "<words from the scenario name>"
```
Write a unit test for the rule's boundaries (fires on the bad case, stays silent on the nearest valid case) before implementing it.

## 9. Record it
`CHANGELOG.md` → `[Unreleased]`: the new code, what triggers it, and the contract bump. Then follow the `spec-change` hand-over: commit on a branch with no attribution lines, ask before pushing, and draft the pull-request description from the template.
