# CLAUDE.md

Guidance for Claude Code in this repository. Humans: see [README.md](README.md), [CONTRIBUTING.md](CONTRIBUTING.md) and [FILES.md](FILES.md).

## What this is
A spec-driven regression engine (`ml_cycle`). `specs/` is the source of truth; code, generated files and tests follow from it. The main specification is `specs/agnostic_regression_ml_lifecycle_specification.md`; decisions live in `specs/architecture/adr/`.

## Golden rules
- **Specs first.** A behaviour change starts in `specs/` (specification, schema, decision table, feature file or ADR), then codegen, then a failing test, then code. Use the `spec-change` skill; for a new `E-`/`W-`/`I-` code use `add-error-code`.
- **Never edit generated files.** `src/ml_cycle/generated/` is written by `tools/generators/codegen.py`; change the spec and regenerate. `assets/pipeline_config_intake_template.xlsx` and `tests/fixtures/invalid/config/` are generated too (`make intake-template`, `make fixtures`). A hook refuses edits to all three.
- **Guardrails are enforced, not advisory.** Hooks in `.claude/hooks/` (configured in `.claude/settings.json`) ask the user before any change to a guardrail file (`tools/validators/`, `tests/contract/`, `.github/`, `.claude/`, this file, `pyproject.toml`, `Makefile`, `.pre-commit-config.yaml`), by file tool or shell; refuse force pushes, pushes to `main`, `--no-verify` and history rewrites; ask before every other push and before destructive git or file commands; and, before a turn ends, run ruff, spec-lint, import-linter and the test guard on changed work. Never work around a guardrail; if one blocks you wrongly, tell the user.
- **Never weaken a test to make it pass.** Removing tests or scenarios, adding skips, dropping asserts or lowering a gate fails `make test-guard` and the Test Guard check; only the maintainer's `allow-test-weakening` label lets a justified weakening through.
- **Contracts are versioned (ADR-008).** Changing `pipeline_config.schema.json` or a decision table that constrains configuration needs a contract bump: major for breaking, minor for additive. The version is `project.config_version` in `tests/fixtures/valid/pipeline_config.yaml` and the header of the main specification. `make spec-diff` enforces it.
- **Error codes are append-only.** Never renumber or reuse a code in `specs/behavior/matrices/error-policy.csv`.
- **Package layout (ADR-004).** `core/` is pure logic with no I/O and never imports `adapters/` or plotting libraries; `adapters/` holds the CLI, filesystem and plotting; `shared/` is cross-cutting and never imports `adapters/`. `make architecture` checks this.
- **Lists come from the specs.** Do not hand-copy a table that a spec CSV already holds (estimator registry, error policy, matrices); read it from `ml_cycle/generated/`.

## Skills
Project skills in `.claude/skills/`: `spec-change` (any behaviour change), `add-error-code`, `add-estimator`, `new-adr`, `add-plugin` (project plugins), `run-pipeline` (a real end-to-end run on synthetic data, about two minutes) and `intake-to-config` (Excel intake workbook to YAML).

## Commands
`make` is not always installed (this Windows machine has none); every target is one Python command, so run the recipe from the [Makefile](Makefile) directly when `make` is missing.

| Target | Runs | When |
| :--- | :--- | :--- |
| `make spec-lint` | `python tools/validators/validate_specs.py` | after any change to `specs/`, fixtures or feature files |
| `make spec-diff` | `python tools/validators/spec_diff.py --base origin/main` | after a schema change |
| `make codegen` | `python tools/generators/codegen.py` | after changing schemas or matrices; commit the output |
| `make check` | `lint`, `typecheck`, `architecture`, `spec-lint` and `test-guard` in one go | before every commit |
| `make lint` / `typecheck` / `architecture` | ruff / mypy / import-linter | one gate at a time |
| `make coverage` | unit, integration, contract, security and e2e suites, floor 75% | before every commit (about 10 minutes) |
| `make test-acceptance-affected` | the acceptance scenarios a change can affect (what pull requests run) | before pushing a change to `src/` or `specs/behavior/` |
| `make test-acceptance` | every Gherkin scenario, `-n auto` | about 5 hours locally; runs nightly in CI |
| `make test-guard` | fails when tests or gates are weaker than on `origin/main` | before every commit (the Stop hook runs it too) |
| `make mutation MODULE=<name>.` | mutmut on one `core/domain` module | after changing that module's logic; weekly in CI |

Install with `pip install -c constraints.txt -e ".[dev]"`. After changing dependencies in `pyproject.toml`, run `make lock` and commit `constraints.txt`.

## Tests
- Acceptance scenarios live in `specs/behavior/features/*.feature`; every step must match the catalogue `specs/behavior/features/steps.md`; step code is in `tests/acceptance/steps_*.py`; each scenario is bound once in a `*_SCENARIOS` mapping of `tests/acceptance/test_<stage>_scenarios.py` (spec-lint checks this).
- Feature tags must match the tag table of `specs/behavior/features/README.md`; pytest runs with `--strict-markers`.
- The reference configuration is `tests/fixtures/valid/pipeline_config.yaml`; synthetic data comes from `tests/fixtures/generators/synthetic.py`.

## Git and pull requests
- `main` is protected: work on a branch and merge through a pull request that the maintainer approves.
- Ask before pushing. The maintainer opens pull requests (the `gh` CLI is not installed).
- No AI attribution lines in commits or pull requests (`.claude/settings.json` turns them off).
- Every change gets a `CHANGELOG.md` entry under `[Unreleased]`, in the section of the folder it touches; update `FILES.md` when a file is added, removed or changes purpose.
