# File Reference

One entry per file in the repository, explaining what it is for, what it defines, how it relates to other files, and how authoritative it is. Empty `.gitkeep` placeholders, which only keep empty folders in Git, are not listed. For the folder-level layout see [STRUCTURE.md](STRUCTURE.md).

**Authority labels**

| Label | Meaning |
| :--- | :--- |
| **Source of truth** | The authoritative definition. When another file disagrees, this one wins and the other must be fixed. |
| **Derived** | Must stay consistent with a source of truth. A check enforces this or should. |
| **Governance** | Process and repository rules, not product behavior. |
| **Placeholder** | Present but not yet functional; describes intended content. |

**How the specification files fit together**

```
agnostic_regression_ml_lifecycle_specification.md   (requirements: FR-*, NFR-*, SEC-* ids)
 ├─ vocabulary ───────────► specs/product/domain/glossary.md
 ├─ structure of inputs ──► specs/data/schemas/*.schema.json ◄── validated by ── tests/fixtures/**.yaml
 ├─ rules, codes, estimators ► specs/behavior/matrices/*.csv
 ├─ stage ordering ───────► specs/behavior/state-machines/pipeline-lifecycle.md
 ├─ output formats ───────► specs/data/contracts/*.md
 ├─ decisions & rationale ► specs/architecture/adr/*.md, specs/architecture/nfr/*.md
 ├─ policies & metrics ───► specs/data/governance/*.md, specs/security/threat-models/*.md, specs/ai/evals/*.md
 └─ executable behavior ──► specs/behavior/features/*.feature ──► tests/acceptance/ (to be implemented)

tools/validators/validate_specs.py + tests/contract/  ──► check that all of the above agree (make spec-lint, make test-contract)
```

---

## 1. Root files

### [README.md](README.md)
* **Purpose:** Entry point for anyone opening the repository: what the project is, the three `make` commands of the workflow, and links to the key documents.
* **Relations:** Links to [STRUCTURE.md](STRUCTURE.md), this file, [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
* **Authority:** Governance.

### [FILES.md](FILES.md)
* **Purpose:** This file: a per-file explanation of the repository.
* **Relations:** Complements [STRUCTURE.md](STRUCTURE.md), which explains folders. Update it whenever a file is added, removed or changes role.
* **Authority:** Governance (derived from the actual file tree).

### [STRUCTURE.md](STRUCTURE.md)
* **Purpose:** Folder-by-folder guide to the Spec-Driven Development layout: what belongs in each `specs/`, `src/`, `tests/`, `infra/`, `tools/` and `docs/` folder.
* **Note:** Describes the generic SDD template, so it also explains folders that are empty in this project (for example `specs/api/grpc/` or `specs/ui/`). The `src/` section reflects the `ml_cycle` package layout from ADR-004.
* **Authority:** Governance.

### [CONTRIBUTING.md](CONTRIBUTING.md)
* **Purpose:** The contribution workflow and its golden rule: no implementation change without first updating `specs/`. Steps: open a spec-change issue, update specs, lint, generate code, write failing tests, implement.
* **Relations:** Refers to the issue templates, the `make` targets and `src/ml_cycle/generated/`.
* **Authority:** Governance.

### [CHANGELOG.md](CHANGELOG.md)
* **Purpose:** Version history in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, split into Specifications, Implementation and Tests.
* **Current state:** Only an `[Unreleased]` section, covering the scaffold and the specification 2.1 work.
* **Authority:** Governance.

### [LICENSE](LICENSE)
* **Purpose:** MIT license. The copyright holder is the placeholder `sdd-ml-regression`; replace it with the real owner before publishing.
* **Authority:** Governance.

### [pyproject.toml](pyproject.toml)
* **Purpose:** Python project metadata (`sdd-ml-regression` 2.6.0, Python ≥ 3.11), build system and tool configuration.
* **Defines:**
  * Runtime dependencies the specification requires, with lower bounds and the requirement each one serves (pyarrow for Parquet, scikit-learn ≥ 1.4 for `TargetEncoder`, ruamel.yaml for YAML 1.2, defusedxml for safe `.xlsx`, …).
  * `dev` extras: pytest, pytest-bdd, pytest-xdist, jsonschema, gherkin-official, datamodel-code-generator, ruff (`>=0.15,<0.18`), mypy, import-linter, pip-audit, pre-commit, pytest-cov, uv (resolves the lock file), hypothesis (property tests), mutmut (mutation testing, configured under `[tool.mutmut]`).
  * setuptools package discovery under `src/`; pytest test paths `tests/` and import paths `src/` and `tests/fixtures/generators/` (so tests import `synthetic` without editing `sys.path`); ruff line length 100 with `src/ml_cycle/generated` excluded and its rule set pinned (pyflakes, basic pycodestyle errors, import order, bugbear, comprehensions, pyupgrade, performance, implicit string concatenation, unused `noqa`; `ISC003` and `PERF401` ignored) so a new ruff release cannot change the gate; pytest runs with `--strict-markers`; import-linter contracts for ADR-004; coverage measures `ml_cycle` with branches (generated code omitted) and fails under 75%; mypy runs in strict mode and checks `src/ml_cycle` (generated code excluded, untyped scientific libraries ignored).
* **Note:** Versions here are lower bounds; the exact versions live in [constraints.txt](constraints.txt).
* **Authority:** Source of truth for packaging and tool settings.

### [constraints.txt](constraints.txt)
* **Purpose:** The lock file: every runtime and dev dependency, direct and transitive, pinned to one version, resolved by `make lock` (uv) for Python 3.11–3.13 on every platform (environment markers where versions differ). `make install` and CI install with `pip install -c constraints.txt -e ".[dev]"`, so local and CI environments match.
* **Note:** Regenerated, never edited by hand. Run `make lock` after changing dependencies in `pyproject.toml`; a contract test fails when a declared dependency is not pinned.
* **Authority:** Generated from `pyproject.toml`.

### [Makefile](Makefile)
* **Purpose:** The task runner behind the workflow: `help`, `install`, `lock`, `check` (lint, typecheck, architecture, spec-lint and the test guard), `coverage`, `test-guard`, `test-e2e`, `test-security`, `test-acceptance-affected`, `mutation`, `fixtures`, `intake-template`, `lint`, `typecheck`, `audit`, `spec-lint`, `spec-diff`, `codegen`, `verify-drift`, `test-unit`, `test-integration`, `test-contract`, `test-acceptance`, `test-all`, `docs-build`.
* **What is real today:**
  * `spec-lint` runs [tools/validators/validate_specs.py](tools/validators/validate_specs.py).
  * `spec-diff` runs [tools/validators/spec_diff.py](tools/validators/spec_diff.py) against `BASE_REF` (default `origin/main`) and skips when that ref does not exist.
  * `test-contract` runs [tests/contract/](tests/contract/test_spec_consistency.py) and must pass.
  * `test-unit`, `test-integration`, `test-acceptance` run pytest on their folders; an empty folder fails (pytest exit code 5).
  * `install` installs the engine and dev tools at the versions in `constraints.txt`; `lock` re-resolves that file with uv.
  * `coverage` runs the unit, integration and contract suites with coverage and fails under the floor set in `pyproject.toml`.
  * `lint` runs ruff, `typecheck` runs mypy, `architecture` runs import-linter (ADR-004), `audit` runs pip-audit on the project's resolved runtime dependencies.
  * `codegen` copies the schemas and decision tables into the engine package and writes the contract version; `verify-drift` fails when that output differs from what is committed (tracked or untracked).
  * `fixtures` regenerates the invalid-fixture catalogue; `intake-template` regenerates the configuration intake workbook; `docs-build` is labelled "not implemented yet".
* **Authority:** Governance (partly placeholder).

### [.editorconfig](.editorconfig)
* **Purpose:** Editor-independent formatting: UTF-8, LF line endings, final newline, trimmed trailing whitespace, 2-space indent; 4 spaces for Python, C#, Java and Rust; tabs for the Makefile.
* **Authority:** Governance.

### [.gitattributes](.gitattributes)
* **Purpose:** Normalizes line endings to LF and marks `src/ml_cycle/generated/**` and `docs/rendered/**` as generated, so GitHub collapses them in pull-request diffs.
* **Authority:** Governance.

### [.gitignore](.gitignore)
* **Purpose:** Ignores OS and editor files, secrets (`.env`, `*.pem`, `*.key`), build outputs, caches for Python and other languages, and Terraform state. Explicitly keeps `.gitkeep`, `src/ml_cycle/generated/` and `docs/rendered/`.
* **Note:** Ignores the pipeline's output folders at the repository root (`/artifacts/`, `/logs/`, `/data/`), anchored so `specs/data/` stays tracked. Still contains template entries for Node, Go, Rust and .NET that this Python project does not need.
* **Authority:** Governance.

### [CLAUDE.md](CLAUDE.md)
* **Purpose:** Instructions Claude Code reads in every session here: the specs-first rule, files never edited by hand, contract versioning, error codes, the ADR-004 layout, the commands (with their direct Python form where `make` is missing), the test layout, and the branch and pull-request rules.
* **Authority:** Governance (summarises CONTRIBUTING.md and the ADRs; they win on conflict).

### [.claude/settings.json](.claude/settings.json)
* **Purpose:** Claude Code project settings: commits and pull requests carry no AI attribution lines; permission rules deny force pushes, `--no-verify` and `filter-branch` and ask before any push, `reset --hard` or recursive delete; `PreToolUse` hooks run `.claude/hooks/guard_files.py` before every file edit and `.claude/hooks/guard_commands.py` before every shell command; a `Stop` hook runs `.claude/hooks/stop_gates.py`.
* **Authority:** Governance.

### [.claude/skills/spec-change/SKILL.md](.claude/skills/spec-change/SKILL.md)
* **Purpose:** Claude Code skill for a behaviour change: find the affected specs, edit them, bump the contract per ADR-008, `spec-lint` and `spec-diff`, `codegen`, failing test, implementation in the right layer, verification, CHANGELOG and FILES.md, and the pull-request hand-over.
* **Authority:** Governance.

### [.claude/skills/add-error-code/SKILL.md](.claude/skills/add-error-code/SKILL.md)
* **Purpose:** Claude Code skill for a new `E-`/`W-`/`I-` code: choosing the code, the `error-policy.csv` row, the specification text, the contract decision, the asserting scenario, the invalid fixture and oracle entry for configuration-only codes, and raising or recording it in the engine.
* **Authority:** Governance.

### [.claude/skills/add-estimator/SKILL.md](.claude/skills/add-estimator/SKILL.md)
* **Purpose:** Claude Code skill for a new regressor: registry row and its columns, dependency and lock, contract bump, an adapter when the library is not fully scikit-learn compatible, SHAP handling in evaluate, and the training scenario row.
* **Authority:** Governance.

### [.claude/skills/new-adr/SKILL.md](.claude/skills/new-adr/SKILL.md)
* **Purpose:** Claude Code skill for an Architecture Decision Record: when one is needed, the next number, the Status/Context/Decision/Consequences format, superseding, and the links from the specification, FILES.md and the CHANGELOG.
* **Authority:** Governance.

### [.claude/skills/add-plugin/SKILL.md](.claude/skills/add-plugin/SKILL.md)
* **Purpose:** Claude Code skill for a project's custom metric or feature-transformer plugin: when a plugin is needed, the contract and security limits, the configuration declaration, the codes each check raises, and how to verify it.
* **Authority:** Governance.

### [.claude/skills/run-pipeline/SKILL.md](.claude/skills/run-pipeline/SKILL.md)
* **Purpose:** Claude Code skill for a real end-to-end run in a scratch folder: the reference configuration, its plugins and the synthetic data, tuning off, `--stage all` then `--stage predict`, and where the manifests, reports, predictions and logs land.
* **Authority:** Governance.

### [.claude/skills/intake-to-config/SKILL.md](.claude/skills/intake-to-config/SKILL.md)
* **Purpose:** Claude Code skill for converting a filled intake workbook into `pipeline_config.yaml` with `tools/scripts/intake_to_config.py`, explaining cell and rule errors, prefilling a workbook from YAML, and the data checks that follow.
* **Authority:** Governance.

### [.claude/hooks/guard_paths.py](.claude/hooks/guard_paths.py)
* **Purpose:** The paths the hooks protect: generated files (refused, with the generator to run) and guardrail files (`tools/validators/`, `tests/contract/`, `.github/`, `.claude/`, `CLAUDE.md`, `pyproject.toml`, `Makefile`, `.pre-commit-config.yaml`; changes need the user's approval).
* **Authority:** Governance.

### [.claude/hooks/guard_files.py](.claude/hooks/guard_files.py)
* **Purpose:** `PreToolUse` hook for Claude Code's file tools: denies edits to generated files and asks the user before any edit to a guardrail file. The generators themselves are unaffected.
* **Authority:** Governance.

### [.claude/hooks/guard_commands.py](.claude/hooks/guard_commands.py)
* **Purpose:** `PreToolUse` hook for the Bash and PowerShell tools, reading the whole command (permission rules only match prefixes): denies force pushes, pushes to `main`, skipped git hooks, history rewrites and turning hooks off; asks before every other push, destructive git and file commands, and shell writes that touch a generated or guardrail file.
* **Authority:** Governance.

### [.claude/hooks/stop_gates.py](.claude/hooks/stop_gates.py)
* **Purpose:** `Stop` hook: when files the gates cover changed against `origin/main`, runs ruff, spec-lint, import-linter and the test guard before Claude Code ends a turn, and blocks the stop with the failures so they are fixed or explained. Remembers a passing state in `.claude/.stop-gates-pass` (git-ignored) and never blocks twice in a row.
* **Authority:** Governance.

---

## 2. `.github/` — repository governance and CI

### [.github/CODEOWNERS](.github/CODEOWNERS)
* **Purpose:** Required reviewer for every path: the maintainer, `@anedezquerra`. The `main` branch ruleset requires a code-owner approval, so every pull request needs the maintainer's approval to merge.
* **Note:** To share ownership later, add owners per path here (later lines take precedence).
* **Authority:** Governance.

### [.github/workflows/sdd-ci.yml](.github/workflows/sdd-ci.yml)
* **Purpose:** CI on pushes and pull requests to `main`. Job 1 lints specs, checks contract version bumps against the base branch (full git history is fetched for this) and verifies zero code-generation drift; job 2 runs ruff, mypy (strict), import-linter and pip-audit; job 3 runs unit, integration, contract, security and e2e tests with the coverage floor (`make coverage`) on Python 3.11, 3.12 and 3.13; job 4 runs the acceptance scenarios the change can affect (`make test-acceptance-affected`, selected by [tools/ci/affected_acceptance.py](tools/ci/affected_acceptance.py)) on Python 3.11. The full acceptance suite runs nightly. Every job installs `.[dev]` at the versions in `constraints.txt`, with pip caching.
* **Relations:** Calls the [Makefile](Makefile) targets, so it is exactly as strict as those targets.
* **Authority:** Governance.

### [.github/workflows/acceptance-nightly.yml](.github/workflows/acceptance-nightly.yml)
* **Purpose:** The full acceptance suite (every scenario) at 03:00 UTC on `main` and on demand; a failure opens an issue, or comments on the open one.
* **Authority:** Governance.

### [.github/workflows/mutation.yml](.github/workflows/mutation.yml)
* **Purpose:** Weekly (and on-demand) mutation testing of `src/ml_cycle/core/domain` with mutmut, one job per module against the unit and contract tests; surviving mutants go to the job summary and an artifact. Report-only until a baseline score is agreed.
* **Authority:** Governance.

### [.github/workflows/skill-evals.yml](.github/workflows/skill-evals.yml)
* **Purpose:** Manually started agent evals of the Claude Code skills ([tests/ai-evals/skill_evals.py](tests/ai-evals/skill_evals.py)); installs Claude Code and needs the `ANTHROPIC_API_KEY` repository secret.
* **Authority:** Governance.

### [.github/workflows/test-guard.yml](.github/workflows/test-guard.yml)
* **Purpose:** Pull-request check "Test Guard": runs [tools/validators/test_guard.py](tools/validators/test_guard.py) against the base branch and fails when tests or gates were weakened. With the maintainer's `allow-test-weakening` label it reports without failing; it re-runs when labels change.
* **Authority:** Governance.

### [.github/ISSUE_TEMPLATE/config.yml](.github/ISSUE_TEMPLATE/config.yml)
* **Purpose:** Disables blank issues and links to STRUCTURE.md, so every issue goes through a structured form.
* **Authority:** Governance.

### [.github/ISSUE_TEMPLATE/spec-change.yml](.github/ISSUE_TEMPLATE/spec-change.yml)
* **Purpose:** Form for proposing a specification change: target `specs/` area, backward-compatibility impact, motivation and acceptance criteria.
* **Note:** The area dropdown lists all template areas, including ones this project does not use (API, UI).
* **Authority:** Governance.

### [.github/ISSUE_TEMPLATE/spec-deviation-bug.yml](.github/ISSUE_TEMPLATE/spec-deviation-bug.yml)
* **Purpose:** Form for reporting a mismatch between specification and behavior: kind of deviation, the spec file path, expected versus actual behavior.
* **Authority:** Governance.

### [.github/PULL_REQUEST_TEMPLATE/pull_request_template.md](.github/PULL_REQUEST_TEMPLATE/pull_request_template.md)
* **Purpose:** Pull-request checklist: specs updated first, spec lint passed, generated code committed, ADR recorded when needed, tests added.
* **Authority:** Governance.

---

## 3. `specs/` — specifications

### [specs/agnostic_regression_ml_lifecycle_specification.md](specs/agnostic_regression_ml_lifecycle_specification.md)
* **Purpose:** The master requirements document (version 2.4, configuration contract `2.4`) for a dataset- and algorithm-agnostic tabular regression pipeline driven by one YAML configuration.
* **Defines:**
  * §1 principles, non-goals, assumptions and operating envelope.
  * §2 the CLI, the six stages, stage precedence and exit codes (`FR-CLI-01…03`), run identity, manifest, locking and failure bookkeeping (`FR-RUN-01…05`), HITL overrides (`FR-HITL-01…03`), error handling, and versioning and compatibility (`FR-VER-01…03`).
  * §3 configuration rules (`FR-CFG-01…05`: path resolution, YAML 1.2, contract version, option compatibility, estimator registry) and the reference configuration (a verbatim copy of the fixture).
  * §4 ingestion (`FR-ING-01…09`), §5 EDA and charts (`FR-EDA-01…05`, `FR-VIS-01…03`), §6 feature engineering (`FR-FE-01…06`: declarative derived features and plugin transformers) and partitioning and modeling (`FR-MOD-01…07`, including final refit and naive reference), §7 evaluation (`FR-EVL-01…04`, including exact metric definitions), §8 artifacts, inference with drift checks (`FR-PRD-01…05`) and the report contract (`FR-RPT-01`).
  * §9 code-quality and operational requirements, the four mandatory acceptance tests, the specification self-checks, security requirements and an index of all other specification files.
* **Relations:** Every other spec file elaborates one of its sections; requirement IDs are the link used by feature-file tags.
* **Authority:** Source of truth for requirements. Delegates structure to the schemas and rules to the matrices.

### `specs/data/schemas/` — machine-readable structure

#### [pipeline_config.schema.json](specs/data/schemas/pipeline_config.schema.json)
* **Purpose:** JSON Schema (Draft 2020-12) for `pipeline_config.yaml`.
* **Defines:** Every section and key with types, allowed values, bounds and defaults (including `config_version`, `timezone`, per-variable `datetime_format` and `max_onehot_categories`, `include_test_rows`, `degradation_warning_pct`, `drift_psi_warning`); `additionalProperties: false` so misspelled keys fail; conditional rules (ordinal variables need `categories`, `constant` imputation needs `fill_value`, only datetime variables may `extract_features`, the target must be numerical, temporal and group splits need their column, per-type candidate fields). Names that become filenames are restricted to `[A-Za-z0-9_-]`, and path fields reject URLs.
* **Relations:** Pydantic models are generated from it (ADR-003). Rules it cannot express live in `error-policy.csv`. Any violation is error `E-CFG-002`.
* **Authority:** Source of truth for configuration structure.

#### [hitl_overrides.schema.json](specs/data/schemas/hitl_overrides.schema.json)
* **Purpose:** JSON Schema for the human-in-the-loop overrides file read at the start of `train`.
* **Defines:** The allow-list of overridable keys: per-variable preprocessing choices and `exclude_from_training`, the outlier `training_action`, candidate `enabled` flags and the tuning switch. Any other key is rejected (`E-HITL-002`).
* **Relations:** Spec §2.4, ADR-006, `hitl-overrides.feature`.
* **Authority:** Source of truth.

#### [run_manifest.schema.json](specs/data/schemas/run_manifest.schema.json)
* **Purpose:** JSON Schema for the per-run manifest file, the only way stages find each other's outputs.
* **Defines:** `run_id` format (UTC), run kind (training or inference), config, dataset, custom-metric and feature-plugin SHA-256 hashes (schema version 1.1), engine version, applied HITL overrides, per-stage status, artifacts with hashes, error and warning codes, the promotion decision (including the naive score and fold-score spread), inference provenance and the environment snapshot.
* **Relations:** Spec §2.3, ADR-005, `run-lifecycle.feature`.
* **Authority:** Source of truth.

### `specs/behavior/` — behavior and rules

#### [features/README.md](specs/behavior/features/README.md)
* **Purpose:** Conventions for every feature file: steps must come from the step catalogue, setup must happen before the run that depends on it is created, requirement tags belong on scenarios (priority and stage tags on features), every error code must be asserted, and expected values must follow from the synthetic-dataset contract. Rules enforced by `make spec-lint` are marked as checked.
* **Relations:** `steps.md`; read by whoever writes the pytest-bdd step definitions in `tests/acceptance/`.
* **Authority:** Source of truth for scenario-writing rules.

#### [features/steps.md](specs/behavior/features/steps.md)
* **Purpose:** The step catalogue: every allowed step pattern (391 today), grouped into setup (configuration, data, runs and faults), actions and outcomes, with typed parameters (`{string}`, `{int}`, `{number}`, `{list}`, `{mapping}`, `{value}`, `{dir}`) and `(a|b)` alternatives, plus a meaning where the wording is not self-explanatory.
* **Relations:** Every one of the 2,500+ concrete steps (after Scenario Outline expansion) must match exactly one pattern, and every pattern must be used; checked by `make spec-lint`. Each pattern becomes one pytest-bdd step definition.
* **Authority:** Source of truth for step wording.

#### [features/security.feature](specs/behavior/features/security.feature)
* **Purpose:** One scenario group per security requirement SEC-01 … SEC-10: tampered bundles, plugin path confinement (including symlinks), unsafe and duplicate-key YAML, filename traversal, secret leakage, remote paths, estimator allow-list, report escaping of hostile category labels, spreadsheet XML bombs, and edited plugin code embedded in a bundle.
* **Relations:** Threat model; `E-SEC-*`, `E-CFG-001`, `E-ING-001` codes.
* **Authority:** Source of truth (P2).

#### [features/feature-engineering.feature](specs/behavior/features/feature-engineering.feature)
* **Purpose:** Derived features and plugins: the reference features are built; stateless operations follow their definitions; invalid values are counted; stateful operations and plugins learn from training rows only (also per fold); unseen groups fall back; leakage is inherited (including through chains); declarations are validated; plugins never see the target in `transform`; plugin problems in `validate` and contract violations in `train`; bundles carry their plugin code; derived features appear in EDA, reports, HITL and drift checks; determinism.
* **Relations:** FR-FE-01…06; ADR-009; `derived-feature-operations.csv`; `feature-plugin.md`.
* **Authority:** Source of truth (P2).

#### [features/config-validation.feature](specs/behavior/features/config-validation.feature)
* **Purpose:** Executable scenarios for rejecting bad configurations in `validate`: malformed YAML, unsafe YAML tags, schema violations, missing and misspelled keys, multiple errors reported together, outlier weight sums, inconsistent thresholds, target count, duplicate names, dangling references, incompatible split/CV, undeclared custom metrics, unknown estimators, duplicate YAML keys, unsupported `config_version`, type/option incompatibilities and defaults, unknown estimator parameters, invalid search spaces, no remaining features, multiple sample weights, generated-name collisions, path resolution against the config directory, unwritable output folders.
* **Relations:** Acceptance test 9.2 #1; codes `E-CFG-*`, `E-IO-001`; `FR-CFG-*`.
* **Authority:** Source of truth for expected behavior (priority P1).

#### [features/leakage-prevention.feature](specs/behavior/features/leakage-prevention.feature)
* **Purpose:** Scenarios for the temporal leakage firewall: `after_target` variables stripped from X, a perfectly correlated leak that must not change metrics compared with a control run, `near_target` opt-in, the leakage-audit block in every report, overrides that cannot relax governance, and EDA that does not see the Test partition unless explicitly allowed, in which case the run is flagged.
* **Relations:** Acceptance test 9.2 #2; `temporal-leakage-policy.md`; fixture `bad_leakage_config.yaml`.
* **Authority:** Source of truth (P1).

#### [features/binary-classification.feature](specs/behavior/features/binary-classification.feature)
* **Purpose:** Scenarios for the binary task: classifiers trained and recorded with their classes, settings of another task refused, label checks, class shares kept in every partition, a class missing from Test or training rows, and balanced class weights.
* **Relations:** Spec §3.1 (`FR-TSK-*`); ADR-010; `tests/fixtures/valid/pipeline_config_binary.yaml`.
* **Authority:** Source of truth (P2).

#### [features/partitioning.feature](specs/behavior/features/partitioning.feature)
* **Purpose:** Scenarios for disjoint, complete Train/Validation/Test partitions under all four split strategies, group and temporal integrity, CV folds replacing the validation set, the Test set not being read before `evaluate`, preprocessing fitted on training rows only (also inside each fold), too-few-rows errors, seed-dependent reproducibility, partitions created by `validate`, the stratification fallback, unused group variables and tampered partition files.
* **Relations:** Acceptance test 9.2 #3; `split-cv-compatibility.csv`.
* **Authority:** Source of truth (P1).

#### [features/reproducibility.feature](specs/behavior/features/reproducibility.feature)
* **Purpose:** End-to-end determinism: two identical runs give identical champion, metrics, residuals, tuned parameters and confidence intervals. Also covers what the manifest records, configuration frozen in bundles, working image links in reports, loadable bundles that reproduce predictions, and no environment secrets in any artifact.
* **Relations:** Acceptance test 9.2 #4; `reproducibility-and-determinism.md`.
* **Authority:** Source of truth (P1).

#### [features/data-ingestion.feature](specs/behavior/features/data-ingestion.feature)
* **Purpose:** Missing-value sentinels, out-of-range handling for each action, missing targets, exact duplicates, primary-key integrity, dataset/declaration mismatches, `strict_schema`, unparseable and infinite values, boolean tokens, undeclared categories, timezones and per-variable datetime formats, duplicate headers, empty files, unusable targets, invalid sample weights, incomplete split keys, high-cardinality categoricals, the three file formats, and validated-snapshot dtypes.
* **Relations:** `FR-ING-*`; `out-of-range-actions.csv`.
* **Authority:** Source of truth (P2).

#### [features/eda-analysis.feature](specs/behavior/features/eda-analysis.feature)
* **Purpose:** Missingness triage at the exact thresholds, composite outlier scoring, winsorizing and dropping outliers using training rows only, target diagnostics and transform recommendations, normality-test choice, collinearity and VIF flags, EDA outputs.
* **Relations:** `FR-EDA-*`; `missingness-triage.csv`; `eda-summary-schema.md`.
* **Authority:** Source of truth (P2).

#### [features/model-training.feature](specs/behavior/features/model-training.feature)
* **Purpose:** Baseline trained first, identical folds for all models, disabled candidates, missing-value indicators, target transforms, non-feature variables kept out of X, Optuna tuning and timeouts, failing candidates versus failing baseline, the promotion rule with worked examples, tie-breaking, which bundles are saved, final refit on Train+Val, the naive reference, promotions within CV noise, constant features, non-finite predictions, and ensembles reusing tuned parameters.
* **Relations:** `FR-MOD-02…05`; `regression-metrics-rubric.md`; `cv-metrics-schema.md`.
* **Authority:** Source of truth (P2).

#### [features/evaluation.feature](specs/behavior/features/evaluation.feature)
* **Purpose:** Metrics for every partition and both models, seeded bootstrap intervals, custom-metric arguments and failure modes, MAPE with zero targets, the residuals contract, mandatory diagnostic plots, the worst-errors table, explainability options, refusal of tampered bundles, in-sample Train+Val metrics, Test degradation, small Test sets, extrapolation, and permutation importance per raw column.
* **Relations:** `FR-EVL-*`; `test-residuals-schema.md`; `custom-metric-plugin.md`.
* **Authority:** Source of truth (P2).

#### [features/prediction.feature](specs/behavior/features/prediction.feature)
* **Purpose:** Batch inference: one prediction per input row in order, equality with the training pipeline, training-time sentinel rules, target and unknown columns, missing required columns, out-of-range values never dropping rows, bundle integrity, inference manifests, PSI drift warnings, unseen categories, extrapolation, non-finite predictions, empty inputs and library version differences.
* **Relations:** `FR-PRD-*`; `predictions-schema.md`; SEC-01.
* **Authority:** Source of truth (P2).

#### [features/run-lifecycle.feature](specs/behavior/features/run-lifecycle.feature)
* **Purpose:** Runs spanning several CLI calls: continuing with `--run-id`, immutable completed stages, retrying failed stages, prerequisites, unchanged base configuration, no "latest run" guessing, the manifest never left in a running state, UTC run IDs, simultaneous runs, run locks and stale-lock recovery, interruptions (exit 130) and internal errors.
* **Relations:** `FR-RUN-*`; ADR-005; `run_manifest.schema.json`.
* **Authority:** Source of truth (P2).

#### [features/hitl-overrides.feature](specs/behavior/features/hitl-overrides.feature)
* **Purpose:** Overrides written after EDA and applied at training, auditing of applied changes, forbidden keys, unknown names, missing file, re-validation after merging, disabled candidates inside ensembles, behavior with no overrides.
* **Relations:** `FR-HITL-*`; ADR-006; `hitl_overrides.schema.json`; the two `hitl_overrides*.yaml` fixtures.
* **Authority:** Source of truth (P2).

#### [features/visual-eda.feature](specs/behavior/features/visual-eda.feature)
* **Purpose:** Only declared charts are drawn, incompatible or under-populated charts are skipped with warnings, large-data fallbacks are deterministic, layout settings are enforced, chart filenames are sanitized.
* **Relations:** `FR-VIS-*`; `plot-type-compatibility.csv`; SEC-04.
* **Authority:** Source of truth (P3).

#### [features/artifact-output.feature](specs/behavior/features/artifact-output.feature)
* **Purpose:** Artifact naming table, `run_id` format, manifest hashes matching the files, daily-log appending, bundle dictionary structure, integrity sidecars, Parquet compression.
* **Relations:** Spec §8.1–8.2; `model-bundle-schema.md`.
* **Authority:** Source of truth (P3).

#### [features/cli-execution.feature](specs/behavior/features/cli-execution.feature)
* **Purpose:** Which stages each mode runs, `--stage` versus `execution_mode`, usage errors with exit code 2, hard errors with exit code 1, warnings with exit code 0, and the `python -m ml_cycle.cli --help` contract.
* **Relations:** Spec §2.1–2.2; `pipeline-lifecycle.md`.
* **Authority:** Source of truth (P3).

#### [matrices/error-policy.csv](specs/behavior/matrices/error-policy.csv)
* **Purpose:** Catalogue of all 99 error (`E-`), warning (`W-`) and info (`I-`) codes.
* **Columns:** `code`, `severity`, `detected_in` (stage), `condition`, `behavior`, `spec_ref`.
* **Relations:** Holds every rule JSON Schema cannot express (ADR-003). Feature files assert these codes; code numbering has intentional gaps (no `E-CFG-010`, `E-ING-006`) so codes never get renumbered.
* **Authority:** Source of truth for semantic rules and codes.

#### [matrices/variable-option-compatibility.csv](specs/behavior/matrices/variable-option-compatibility.csv)
* **Purpose:** For each variable type: allowed dependencies, imputation methods, scalers and encodings, their defaults, whether bounds and categories are allowed, and other options. For example `string`, `id`, `group` and `sample_weight` can only be `metadata`, and missing numerical values default to median imputation.
* **Relations:** `FR-CFG-04`, `E-CFG-012`; partially checked against the reference configuration by `make spec-lint`.
* **Authority:** Source of truth.

#### [matrices/estimator-registry.csv](specs/behavior/matrices/estimator-registry.csv)
* **Purpose:** The allow-list of supported estimators (17 today): configuration name, library and import path, minimum version, allowed roles (baseline, candidate, ensemble meta-estimator), whether it is tree-based (for SHAP), native missing-value handling (informational, since the pipeline always imputes), sample-weight support, seed parameter, and the settings that make it deterministic.
* **Relations:** `FR-CFG-05`; codes `E-CFG-011`, `E-CFG-013`, `E-CFG-017`, `E-CFG-018`; SEC-07; `make spec-lint` checks the reference configuration against it.
* **Authority:** Source of truth for which estimators exist and how they are configured.

#### [matrices/derived-feature-operations.csv](specs/behavior/matrices/derived-feature-operations.csv)
* **Purpose:** The catalogue of derived-feature operations (14 declarative ones plus `plugin`): arity, allowed input types, output type, whether the operation learns state from training rows, parameters, exact definition, and how invalid values are handled.
* **Relations:** FR-FE-01/02; codes `E-CFG-019`, `W-FE-001`; checked by `make spec-lint` against the reference configuration.
* **Authority:** Source of truth for derived-feature operations.

#### [matrices/missingness-triage.csv](specs/behavior/matrices/missingness-triage.csv)
* **Purpose:** Decision table mapping a variable's missing percentage to `keep_variable`, `analyze_imputation` or `drop_variable`, using `keep_max_pct` and `impute_max_pct`.
* **Relations:** `FR-EDA-01`; boundary cases in `eda-analysis.feature`.
* **Authority:** Source of truth.

#### [matrices/out-of-range-actions.csv](specs/behavior/matrices/out-of-range-actions.csv)
* **Purpose:** What each `out_of_range_action` does to the value and the row during training and during inference (where `drop_row` behaves as `coerce_to_nan` so every row is scored).
* **Relations:** `FR-ING-03`, `FR-PRD-03`.
* **Authority:** Source of truth.

#### [matrices/deprecated-keys.csv](specs/behavior/matrices/deprecated-keys.csv)
* **Purpose:** Deprecated configuration keys: dotted key path, the replacement path, and the configuration major version that removes it. The engine moves each to its replacement before schema validation, with `W-CFG-002`. Empty for the current contract.
* **Relations:** `FR-VER-02`, ADR-008 §4; `config-validation.feature`.
* **Authority:** Source of truth.

#### [matrices/metric-direction.csv](specs/behavior/matrices/metric-direction.csv)
* **Purpose:** For each built-in metric: whether higher is better, whether it may be the primary metric, and calculation notes (MAPE zero handling, adjusted R² feature count, Huber delta).
* **Relations:** Used by the promotion rule (`FR-MOD-05`, rubric).
* **Authority:** Source of truth.

#### [matrices/task-compatibility.csv](specs/behavior/matrices/task-compatibility.csv)
* **Purpose:** What each `project.task_type` accepts: target types, target transform, class weights, split strategies and CV methods.
* **Relations:** `FR-TSK-01` to `FR-TSK-03`; codes `E-CFG-012`, `E-CFG-021`; the `tasks` columns of `estimator-registry.csv` and `metric-direction.csv` cover estimators and metrics.
* **Authority:** Source of truth.

#### [matrices/split-cv-compatibility.csv](specs/behavior/matrices/split-cv-compatibility.csv)
* **Purpose:** All 25 combinations of split strategy and CV method, each marked allowed, warn (`W-PRT-001`) or error (`E-CFG-008`) with the reason.
* **Relations:** `FR-MOD-01`; `config-validation.feature`, `partitioning.feature`.
* **Authority:** Source of truth.

#### [matrices/plot-type-compatibility.csv](specs/behavior/matrices/plot-type-compatibility.csv)
* **Purpose:** For each chart type and role (x, y, hue, variables): the allowed variable types and the fallback used above `max_plot_rows`.
* **Relations:** `FR-VIS-02`; `visual-eda.feature`.
* **Authority:** Source of truth.

#### [state-machines/pipeline-lifecycle.md](specs/behavior/state-machines/pipeline-lifecycle.md)
* **Purpose:** The run state machine as a Mermaid diagram and a transition table: run creation and locking, stage order per mode, continuation guards, artifact hash checks, failure and interruption states, the predict path, and invariants (for example, the Test partition is written in `VALIDATE` and first read in `EVALUATE`; one invocation per run at a time).
* **Relations:** Spec §2.2–2.4; `cli-execution.feature`, `run-lifecycle.feature`.
* **Authority:** Source of truth for stage ordering.

### `specs/data/contracts/` — output formats

#### [report-structure.md](specs/data/contracts/report-structure.md)
* **Purpose:** Layout of the EDA, training and evaluation reports: title and header table, exact numbered section headings in order, table columns, number formatting, and the closing Leakage Audit Warning and Run Notices sections. Every number must come from an artifact in the manifest.
* **Relations:** `FR-RPT-01`; `artifact-output.feature` checks heading order and values.
* **Authority:** Source of truth.

#### [feature-plugin.md](specs/data/contracts/feature-plugin.md)
* **Purpose:** How to write a feature plugin: location and loading, the scikit-learn transformer interface (constructor, `fit` on training rows with the target only when declared, `transform` without the target), output, determinism, serializability and purity rules, allowed imports, the checks the engine runs and their codes, and output naming. Includes a worked example class.
* **Relations:** FR-FE-04/06; SEC-02, SEC-10; implemented by the reference plugin fixture.
* **Authority:** Source of truth.

#### [synthetic-dataset.md](specs/data/contracts/synthetic-dataset.md)
* **Purpose:** Contract for the deterministic test-data generator every scenario uses: signature, the columns matching the reference configuration, the ground-truth formula for the target, switches that inject specific defects (missing values, sentinels, duplicates, leaks, constant columns, skew), an inference variant with controllable drift, and a classification variant (ADR-010).
* **Relations:** Implemented by [tests/fixtures/generators/synthetic.py](tests/fixtures/generators/synthetic.py) and checked by `tests/unit/test_synthetic_generator.py`.
* **Authority:** Source of truth for test data.

#### [model-bundle-schema.md](specs/data/contracts/model-bundle-schema.md)
* **Purpose:** Contents of each `.pkl` model bundle (`schema_version` 1.1, refitted `pipeline`, embedded feature-plugin source (`plugins`), `input_schema` with a training profile for drift checks, `metadata` with target range and engine version), its `.sha256` integrity sidecar, and invariants (bundles are immutable; loading one reproduces the evaluated predictions).
* **Relations:** Spec §8.2; SEC-01; `artifact-output.feature`.
* **Authority:** Source of truth.

#### [eda-summary-schema.md](specs/data/contracts/eda-summary-schema.md)
* **Purpose:** Columns of the EDA summary Parquet file (one row per variable): missingness and its recommendation, out-of-range counts, descriptive statistics, outlier counts, target associations, VIF, correlated partners, leakage flag.
* **Relations:** `FR-EDA-05`.
* **Authority:** Source of truth.

#### [cv-metrics-schema.md](specs/data/contracts/cv-metrics-schema.md)
* **Purpose:** Long-format table of per-fold (or validation) scores for every model and metric, with fit status and final parameters.
* **Relations:** `FR-MOD-05`.
* **Authority:** Source of truth.

#### [test-residuals-schema.md](specs/data/contracts/test-residuals-schema.md)
* **Purpose:** Per-row Test predictions and errors for baseline and champion: identifiers, `y_true`, `y_pred`, residual, absolute and percentage error, target bin, outlier flag.
* **Relations:** `FR-EVL-03`.
* **Authority:** Source of truth.

#### [predictions-schema.md](specs/data/contracts/predictions-schema.md)
* **Purpose:** Columns of the predictions Parquet file and the structure of the inference audit JSON (including drift PSI per feature, unseen categories, extrapolation share and library versions), with the invariant that every input row is scored.
* **Relations:** `FR-PRD-04`.
* **Authority:** Source of truth.

#### [custom-metric-plugin.md](specs/data/contracts/custom-metric-plugin.md)
* **Purpose:** How to write a custom metric: file location rules, function signature, inputs and output, purity requirements, a worked example, the validation checks and runtime failure codes.
* **Relations:** `FR-EVL-02`; SEC-02.
* **Authority:** Source of truth.

### `specs/product/domain/`

#### [glossary.md](specs/product/domain/glossary.md)
* **Purpose:** Definitions of the terms used across specs, features and reports (run, partition, Train+Val, selection score, baseline, champion, lift, naive reference, leakage audit, PSI, training profile, project root, …).
* **Authority:** Source of truth for vocabulary.

### `specs/data/governance/`

#### [temporal-leakage-policy.md](specs/data/governance/temporal-leakage-policy.md)
* **Purpose:** Defines the three acquisition-time classes and an enforcement table: for each declaration, the effect, code and stage. States that governance fields cannot be changed through HITL overrides.
* **Relations:** `FR-ING-02`; ADR-001; `leakage-prevention.feature`.
* **Authority:** Source of truth for leakage policy.

### `specs/architecture/` — decisions and non-functional requirements

#### [adr/001-leakage-safe-preprocessing.md](specs/architecture/adr/001-leakage-safe-preprocessing.md)
* **Decision:** All stateful transformations live inside a scikit-learn `Pipeline` / `ColumnTransformer` fitted on training folds only.
* **Authority:** Accepted ADR.

#### [adr/002-parquet-intermediate-storage.md](specs/architecture/adr/002-parquet-intermediate-storage.md)
* **Decision:** Intermediate datasets between stages are Parquet with Snappy compression, to preserve dtypes and reduce I/O.
* **Authority:** Accepted ADR.

#### [adr/003-json-schema-as-config-source-of-truth.md](specs/architecture/adr/003-json-schema-as-config-source-of-truth.md)
* **Decision:** The JSON Schema defines configuration structure; Pydantic models are generated from it; semantic rules are hand-written validators catalogued in `error-policy.csv`; leakage rules are intentionally kept out of the schema to get specific error codes.
* **Authority:** Accepted ADR.

#### [adr/004-package-layout.md](specs/architecture/adr/004-package-layout.md)
* **Decision:** One installable package `src/ml_cycle/` with hexagonal sub-packages (`core`, `adapters`, `generated`, `shared`) and a thin `cli.py` for `python -m ml_cycle.cli`. `core` must not import `adapters`.
* **Authority:** Accepted ADR.

#### [adr/005-run-identity-and-manifest.md](specs/architecture/adr/005-run-identity-and-manifest.md)
* **Decision:** A run is the unit of identity; its `run_id` prefixes all artifacts; stages find upstream outputs only through the run manifest; continuation is explicit with `--run-id`.
* **Authority:** Accepted ADR.

#### [adr/006-hitl-overrides.md](specs/architecture/adr/006-hitl-overrides.md)
* **Decision:** Reviewer changes after EDA go in a separate, allow-listed overrides file read at `train`, audited, and frozen into the bundle; governance fields are never overridable.
* **Authority:** Accepted ADR.

#### [adr/007-holdout-before-eda.md](specs/architecture/adr/007-holdout-before-eda.md)
* **Decision:** Partitions are created at the end of `validate`, and EDA analyses Train+Val only by default, so reviewers never see the Test set before choosing HITL overrides. Data checks that need the training rows fail in `validate`, before EDA work.
* **Authority:** Accepted ADR.

#### [adr/008-versioning-and-compatibility.md](specs/architecture/adr/008-versioning-and-compatibility.md)
* **Decision:** Which contracts are versioned and how; what counts as a breaking (major) or additive (minor) change, including that changing a default is breaking; deprecation for one minor version before removal; the engine reads only same-major, not-newer-minor configurations, bundles and manifests; `make spec-diff` enforces version bumps for the JSON Schemas.
* **Authority:** Accepted ADR.

#### [adr/009-feature-engineering-extension-point.md](specs/architecture/adr/009-feature-engineering-extension-point.md)
* **Decision:** Projects add features through declarative derived features and plugin transformers in configuration, never by editing the engine. Derived features are computed inside the model pipeline (fitted on training rows only), inherit the leakage rules of their inputs (target or `after_target` inputs are a hard error), and plugin code is embedded in bundles so prediction is self-contained. Order-dependent features (lags, rolling windows) are out of scope for now.
* **Authority:** Accepted ADR.

#### [adr/010-classification-task-types.md](specs/architecture/adr/010-classification-task-types.md)
* **Decision:** Binary, multi-class and multi-target classification join the same engine through a declared `project.task_type`, behind one task interface, in additive contract versions (2.7 to 2.9). Fixes how classes, stratification, class weights, the decision threshold (never chosen on Test) and outputs work; several targets get independent models and can never be features of each other. Decided, not implemented yet.
* **Authority:** Accepted ADR.

#### [nfr/performance-and-operations.md](specs/architecture/nfr/performance-and-operations.md)
* **Purpose:** Supported data envelope and performance targets, atomic artifact writes with hash verification, run locking and concurrency, interruption and internal-error handling, the JSON Lines log format, and time budgets.
* **Relations:** `FR-RUN-04`, `FR-RUN-05`; `run-lifecycle.feature`, `artifact-output.feature`; `tests/performance/`.
* **Authority:** Source of truth.

#### [nfr/reproducibility-and-determinism.md](specs/architecture/nfr/reproducibility-and-determinism.md)
* **Purpose:** Reproducibility requirements: one seed propagated everywhere randomness occurs, environment snapshot, dataset checksum, configuration freeze, UTC time base, and identical results to 6 decimal places.
* **Relations:** `reproducibility.feature`.
* **Authority:** Source of truth.

### `specs/ai/evals/`

#### [regression-metrics-rubric.md](specs/ai/evals/regression-metrics-rubric.md)
* **Purpose:** The exact champion-promotion rule: which scores are used, ranking and tie-breaking, the lift formula for both metric directions, the zero-baseline case, sanity signals (naive reference, CV noise, Test degradation), the known tuning bias, and a table of worked examples.
* **Relations:** `FR-MOD-05`; `metric-direction.csv`; promotion scenarios in `model-training.feature`.
* **Authority:** Source of truth.

#### [metric-definitions.md](specs/ai/evals/metric-definitions.md)
* **Purpose:** Exact formulas for all 11 built-in metrics, including sample weighting, the Huber threshold, the sMAPE variant, where MAPE deliberately differs from scikit-learn, when each metric is undefined, and a worked example (weighted and unweighted) that implementations must reproduce to 6 decimals.
* **Relations:** `FR-EVL-04`; codes `W-EVL-006`, `E-TRN-002`; the worked example is an outline in `evaluation.feature`; `make spec-lint` checks its metric list against the schema and `metric-direction.csv`.
* **Authority:** Source of truth for metric computation.

#### [classification-metric-definitions.md](specs/ai/evals/classification-metric-definitions.md)
* **Purpose:** Exact formulas, direction and undefined cases for the 16 classification metrics of ADR-010, guidance on choosing a primary metric, and a binary and a multi-class worked example. Not available in the configuration yet.
* **Relations:** ADR-010; `tests/contract/test_classification_metrics.py` recomputes the worked examples with scikit-learn.
* **Authority:** Source of truth for the planned classification metrics.

### `specs/security/threat-models/`

#### [model-bundle-and-plugin-loading.md](specs/security/threat-models/model-bundle-and-plugin-loading.md)
* **Purpose:** Threat model for code that runs from outside the package (unpickling bundles, importing the custom-metric module), configuration-driven filenames, and untrusted dataset content in reports and spreadsheets.
* **Defines:** Assets, trust boundaries, ten threats (STRIDE), requirements SEC-01 to SEC-10 (including report escaping, safe spreadsheet parsing and embedded plugin code), how `tests/security/` should verify each, and accepted residual risks.
* **Relations:** Spec §9.3; `E-SEC-*` codes.
* **Authority:** Source of truth for security requirements.

---

## 4. `tests/` — tests and fixtures

### [tests/fixtures/valid/pipeline_config.yaml](tests/fixtures/valid/pipeline_config.yaml)
* **Purpose:** The reference configuration. It passes the schema and every semantic rule, and feature files call it "the reference configuration" and modify copies of it.
* **Relations:** Copied verbatim into spec §3; when they differ, this file wins.
* **Authority:** Source of truth for the example configuration.

### [tests/fixtures/valid/pipeline_config_binary.yaml](tests/fixtures/valid/pipeline_config_binary.yaml)
* **Purpose:** The reference configuration of a binary task, with small models and no tuning, for the data of `make_synthetic_classification`.
* **Relations:** Spec §3.1; `binary-classification.feature`; checked by `make spec-lint`.
* **Authority:** Source of truth for the example binary configuration.

### [tests/fixtures/valid/plugins/custom_metrics.py](tests/fixtures/valid/plugins/custom_metrics.py)
* **Purpose:** The reference custom-metric plugin (`asymmetric_underprediction_penalty`) that the reference configuration points to, so that configuration passes the plugin checks in `validate`.
* **Relations:** `custom-metric-plugin.md`; FR-EVL-02.
* **Authority:** Derived (example implementation of the contract).

### [tests/fixtures/valid/plugins/feature_transformers.py](tests/fixtures/valid/plugins/feature_transformers.py)
* **Purpose:** The reference feature-plugin module, with `GroupDeviation` (a value minus the training mean of its group), used by the reference configuration's `temp_vs_tier` derived feature.
* **Relations:** `feature-plugin.md`; verified by `tests/contract/test_reference_plugins.py`.
* **Authority:** Derived (example implementation of the contract).

### [tests/fixtures/valid/hitl_overrides.yaml](tests/fixtures/valid/hitl_overrides.yaml)
* **Purpose:** A valid overrides file with five changes (KNN imputation for one variable, excluding another, winsorizing, disabling one candidate, disabling tuning).
* **Relations:** `hitl-overrides.feature`, `reproducibility.feature`.
* **Authority:** Derived (must validate against `hitl_overrides.schema.json`).

### [tests/fixtures/valid/synthetic_regression_dataset.md](tests/fixtures/valid/synthetic_regression_dataset.md)
* **Purpose:** Pointer explaining that scenarios use the deterministic generator defined in `synthetic-dataset.md` instead of a static file.
* **Authority:** Placeholder (until the generator exists).

### [tests/fixtures/invalid/bad_leakage_config.yaml](tests/fixtures/invalid/bad_leakage_config.yaml)
* **Purpose:** A complete, schema-valid configuration whose only defect is a `near_target` feature without opt-in. It must fail with `E-LEAK-001`, not a schema error. The plugin settings are omitted so no unrelated plugin error can occur.
* **Relations:** `leakage-prevention.feature`.
* **Authority:** Derived from the reference configuration.

### `tests/fixtures/invalid/config/`: one invalid configuration per data-free error code
Generated by [tools/generators/make_invalid_fixtures.py](tools/generators/make_invalid_fixtures.py) (`make fixtures`) from the reference configuration, each with one minimal change and a `# expect: <code>` header. `make spec-lint` checks that each fails for exactly its code (structural codes by YAML loading or the schema, the rest by the [config_semantics.py](tools/validators/config_semantics.py) oracle) and that every configuration-only code has a fixture. Plugin references are removed except where the code is about plugins. **Authority:** Derived (regenerate, never edit).

| File | Expected code | Change |
| :--- | :--- | :--- |
| [E-CFG-001-duplicate-key.yaml](tests/fixtures/invalid/config/E-CFG-001-duplicate-key.yaml) | `E-CFG-001` | project.random_state appears twice (duplicate keys are rejected) |
| [E-CFG-002-negative-dpi.yaml](tests/fixtures/invalid/config/E-CFG-002-negative-dpi.yaml) | `E-CFG-002` | visual_eda.layout.dpi is negative |
| [E-CFG-003-no-target.yaml](tests/fixtures/invalid/config/E-CFG-003-no-target.yaml) | `E-CFG-003` | no variable has dependency: dependent |
| [E-CFG-004-duplicate-variable.yaml](tests/fixtures/invalid/config/E-CFG-004-duplicate-variable.yaml) | `E-CFG-004` | sensor_temp_c is declared twice |
| [E-CFG-005-outlier-weights.yaml](tests/fixtures/invalid/config/E-CFG-005-outlier-weights.yaml) | `E-CFG-005` | enabled outlier weights sum to 0.95 |
| [E-CFG-006-missingness-thresholds.yaml](tests/fixtures/invalid/config/E-CFG-006-missingness-thresholds.yaml) | `E-CFG-006` | keep_max_pct exceeds impute_max_pct |
| [E-CFG-007-undeclared-chart-variable.yaml](tests/fixtures/invalid/config/E-CFG-007-undeclared-chart-variable.yaml) | `E-CFG-007` | a chart references an undeclared variable |
| [E-CFG-008-group-split-kfold.yaml](tests/fixtures/invalid/config/E-CFG-008-group-split-kfold.yaml) | `E-CFG-008` | group split with plain k-fold CV leaks groups across folds |
| [E-CFG-009-undeclared-custom-metric.yaml](tests/fixtures/invalid/config/E-CFG-009-undeclared-custom-metric.yaml) | `E-CFG-009` | primary_metric names an undeclared custom metric |
| [E-CFG-011-unregistered-estimator.yaml](tests/fixtures/invalid/config/E-CFG-011-unregistered-estimator.yaml) | `E-CFG-011` | an estimator outside the registry |
| [E-CFG-012-scaler-on-categorical.yaml](tests/fixtures/invalid/config/E-CFG-012-scaler-on-categorical.yaml) | `E-CFG-012` | a scaler on a categorical variable |
| [E-CFG-013-unknown-estimator-param.yaml](tests/fixtures/invalid/config/E-CFG-013-unknown-estimator-param.yaml) | `E-CFG-013` | a parameter RandomForestRegressor does not have (needs estimator introspection; checked only for well-formedness) |
| [E-CFG-014-no-features.yaml](tests/fixtures/invalid/config/E-CFG-014-no-features.yaml) | `E-CFG-014` | every independent variable is metadata and no derived features exist |
| [E-CFG-015-unsupported-version.yaml](tests/fixtures/invalid/config/E-CFG-015-unsupported-version.yaml) | `E-CFG-015` | config_version 3.0 is a newer major version |
| [E-CFG-016-two-sample-weights.yaml](tests/fixtures/invalid/config/E-CFG-016-two-sample-weights.yaml) | `E-CFG-016` | two sample_weight variables |
| [E-CFG-017-seed-in-params.yaml](tests/fixtures/invalid/config/E-CFG-017-seed-in-params.yaml) | `E-CFG-017` | random_state set in candidate params |
| [E-CFG-018-meta-role-not-allowed.yaml](tests/fixtures/invalid/config/E-CFG-018-meta-role-not-allowed.yaml) | `E-CFG-018` | LGBMRegressor is not allowed as a stacking meta-estimator |
| [E-CFG-019-ratio-arity.yaml](tests/fixtures/invalid/config/E-CFG-019-ratio-arity.yaml) | `E-CFG-019` | ratio with a single input |
| [E-CFG-020-input-defined-later.yaml](tests/fixtures/invalid/config/E-CFG-020-input-defined-later.yaml) | `E-CFG-020` | a derived feature uses one defined later in the list |
| [E-LEAK-001-near-target-without-opt-in.yaml](tests/fixtures/invalid/config/E-LEAK-001-near-target-without-opt-in.yaml) | `E-LEAK-001` | near_target feature without allow_near_target_in_training |
| [E-LEAK-002-derived-from-target.yaml](tests/fixtures/invalid/config/E-LEAK-002-derived-from-target.yaml) | `E-LEAK-002` | a derived feature computed from the target |
| [E-PLG-001-metrics-module-missing.yaml](tests/fixtures/invalid/config/E-PLG-001-metrics-module-missing.yaml) | `E-PLG-001` | custom_metrics_module does not exist |
| [E-PLG-002-metric-function-missing.yaml](tests/fixtures/invalid/config/E-PLG-002-metric-function-missing.yaml) | `E-PLG-002` | the declared metric function is not in the module |
| [E-PLG-003-metric-signature.yaml](tests/fixtures/invalid/config/E-PLG-003-metric-signature.yaml) | `E-PLG-003` | the metric function takes only y_true |
| [E-PLG-005-plugins-module-not-set.yaml](tests/fixtures/invalid/config/E-PLG-005-plugins-module-not-set.yaml) | `E-PLG-005` | a plugin derived feature without feature_engineering.plugins_module |
| [E-PLG-006-plugin-class-missing.yaml](tests/fixtures/invalid/config/E-PLG-006-plugin-class-missing.yaml) | `E-PLG-006` | plugin_class not defined in the plugins module |
| [E-PLG-007-plugin-params-unbound.yaml](tests/fixtures/invalid/config/E-PLG-007-plugin-params-unbound.yaml) | `E-PLG-007` | params the plugin constructor does not accept |
| [E-SEC-001-metrics-module-outside-root.yaml](tests/fixtures/invalid/config/E-SEC-001-metrics-module-outside-root.yaml) | `E-SEC-001` | custom_metrics_module points outside the project root |
| [W-CFG-001-tie-breaker-equals-primary.yaml](tests/fixtures/invalid/config/W-CFG-001-tie-breaker-equals-primary.yaml) | `W-CFG-001` | tie_breaker_metric equals primary_metric |
| [W-PRT-001-random-split-group-kfold.yaml](tests/fixtures/invalid/config/W-PRT-001-random-split-group-kfold.yaml) | `W-PRT-001` | random split with group k-fold CV (groups may straddle Train+Val and Test) |
| [plugins/custom_metrics.py](tests/fixtures/invalid/config/plugins/custom_metrics.py) | — | Plugin copy used by the plugin fixtures |
| [plugins/feature_transformers.py](tests/fixtures/invalid/config/plugins/feature_transformers.py) | — | Plugin copy used by the plugin fixtures |

### [tests/fixtures/invalid/hitl_overrides_forbidden_key.yaml](tests/fixtures/invalid/hitl_overrides_forbidden_key.yaml)
* **Purpose:** An overrides file that tries to reclassify a variable's acquisition time. It must fail with `E-HITL-002`.
* **Relations:** `leakage-prevention.feature`, `hitl-overrides.feature`.
* **Authority:** Derived.

### [tests/contract/test_spec_consistency.py](tests/contract/test_spec_consistency.py)
* **Purpose:** Runnable contract tests (46 today) that need no implementation: every validator check as its own test (including the step catalogue and the invalid fixtures), 28 deliberately broken configurations that the schema must reject, YAML 1.2 and duplicate-key loader behavior, and a sample run manifest that must satisfy its schema.
* **Relations:** Imports [tools/validators/validate_specs.py](tools/validators/validate_specs.py); run by `make coverage` in CI.
* **Authority:** Derived (enforces consistency between sources of truth).

### [tests/contract/test_classification_metrics.py](tests/contract/test_classification_metrics.py)
* **Purpose:** The worked examples of `classification-metric-definitions.md` equal scikit-learn's values, and every defined metric has an example for its tasks.
* **Authority:** Derived.

### [tests/contract/test_reference_plugins.py](tests/contract/test_reference_plugins.py)
* **Purpose:** Runs both reference plugins against their contracts: `GroupDeviation` (parameters, no input mutation, output shape and type, learning from training rows, unseen groups, determinism, joblib round-trip) and the custom metric (value on known inputs, float return).
* **Relations:** `feature-plugin.md`, `custom-metric-plugin.md`.
* **Authority:** Derived.

### [tests/contract/test_affected_acceptance.py](tests/contract/test_affected_acceptance.py)
* **Purpose:** The acceptance selector: every bound scenario has a stage set; shared ground selects everything and documentation nothing; a feature file selects only its scenarios; an engine module selects every scenario running a stage that imports it; predict and evaluate scenarios count the training stages.
* **Authority:** Governance.

### [tests/contract/test_regression_reference.py](tests/contract/test_regression_reference.py)
* **Purpose:** The regression comparison tool reports every kind of difference, captures frames at full precision and masks only run identity.
* **Authority:** Governance.

### [tests/contract/test_skills.py](tests/contract/test_skills.py)
* **Purpose:** Keeps the Claude Code skills accurate: frontmatter and the CLAUDE.md skill list, and every path, `make` target, error code, CLI flag, identifier, quoted scenario and cited commit a skill names must exist; every agent-eval case uses an existing skill.
* **Authority:** Governance.

### [tests/contract/test_test_guard.py](tests/contract/test_test_guard.py)
* **Purpose:** Feeds the test guard each kind of weakening (and an unchanged or extended tree) and checks that exactly the weakenings are reported.
* **Authority:** Governance.

### [tests/contract/test_intake_template.py](tests/contract/test_intake_template.py)
* **Purpose:** Fails when the configuration intake workbook no longer covers the configuration schema: every schema key has a row on its section sheet and, inside repeated entries, a column on its table sheet; every top-level section has a sheet; the workbook was generated from the current schema; a freshly generated workbook passes the same check. Also tests the converter: the reference configuration survives YAML → workbook → YAML unchanged and passes every rule, unreadable cells are reported by cell with nothing written, and a blank workbook yields schema findings.
* **Relations:** Runs the `check` of [tools/generators/make_intake_template.py](tools/generators/make_intake_template.py) against [assets/pipeline_config_intake_template.xlsx](assets/pipeline_config_intake_template.xlsx).
* **Authority:** Derived.

### [tests/contract/test_spec_diff.py](tests/contract/test_spec_diff.py)
* **Purpose:** 22 tests for the breaking-change classifier: 16 kinds of schema change classified as breaking, additive or irrelevant, the version-bump rules, unchanged schemas producing no changes, and graceful skipping when the base ref is missing.
* **Relations:** Tests [tools/validators/spec_diff.py](tools/validators/spec_diff.py); ADR-008.
* **Authority:** Derived.

### [tests/fixtures/generators/synthetic.py](tests/fixtures/generators/synthetic.py)
* **Purpose:** The deterministic synthetic-data generator from `synthetic-dataset.md`: the reference configuration's columns, the ground-truth target, every defect switch, a classification variant with a binary and a three-class target, an inference variant with drift, and a writer for csv, parquet and xlsx.
* **Relations:** Used by the acceptance, integration and unit tests.
* **Authority:** Derived (implements the contract).

### [tests/acceptance/conftest.py](tests/acceptance/conftest.py)
* **Purpose:** Re-exports the harness fixtures and every step definition so each scenario module sees every step. pytest-bdd registers a step as a fixture in the module that defines it.
* **Relations:** `harness.py` and the `steps_*.py` modules.
* **Authority:** Derived.

### [tests/acceptance/harness.py](tests/acceptance/harness.py)
* **Purpose:** The shared acceptance harness: the catalogue-syntax parser (`cat`), the per-scenario `Project` (copies the reference configuration and plugins, edits configuration and data exactly as the steps say, runs the real CLI in-process, and inspects the manifest, the daily log and the Parquet artifacts), the spies, the `project` fixture, the fixture that blocks network access for every scenario, and helpers used by several step modules.
* **Relations:** `steps.md`, `features/README.md`; drives `src/ml_cycle/adapters/inbound/cli.py`.
* **Authority:** Derived.

### [tests/acceptance/steps_*.py](tests/acceptance/)
* **Purpose:** pytest-bdd step definitions, one module per domain: `steps_config` (configuration setup), `steps_data` (datasets and earlier runs), `steps_outcomes` (actions and shared outcomes), `steps_train`, `steps_eda`, `steps_evaluate`, `steps_predict`, and `steps_operations` (logging, faults, CLI and the estimator registry). Each step is declared in the step catalogue's own syntax with named parameters (`{key:string}`), so it reads like its `steps.md` entry.
* **Relations:** `steps.md`; `harness.py`.
* **Authority:** Derived.

### [tests/acceptance/test_validate_scenarios.py](tests/acceptance/test_validate_scenarios.py)
* **Purpose:** Binds the 82 scenarios (153 test cases after outline expansion) that need only the `validate` stage: configuration validation, data ingestion, leakage at validate, partition creation, CLI usage and exit codes, security checks on configuration, plugin checks, run IDs and the daily log. Three cases skip on Windows (read-only directories, symlinks).
* **Relations:** `make spec-lint` checks that every scenario is bound exactly once across the `*_SCENARIOS` mappings and that every binding names an existing scenario.
* **Authority:** Derived.

### [tests/integration/test_validate_run.py](tests/integration/test_validate_run.py)
* **Purpose:** Runs `validate` on the reference configuration and checks that the manifest satisfies `run_manifest.schema.json`, every artifact hash matches, the lock is released, partitions are disjoint with 5 CV folds, and two runs give identical partitions.
* **Authority:** Derived.

### [tests/integration/test_chart_rendering.py](tests/integration/test_chart_rendering.py)
* **Purpose:** The chart layers with randomness (strip jitter, regression band) follow `random_state`: the same rows and seed give the same image bytes, and NumPy's global random state is left as it was (FR-VIS-02, NFR-REPRO).
* **Authority:** Derived.

### [tests/unit/test_properties_partitioning.py](tests/unit/test_properties_partitioning.py)
* **Purpose:** Hypothesis property tests for partitioning (FR-MOD-01, ADR-007): for generated datasets, every split strategy and every split/CV combination that `split-cv-compatibility.csv` allows gives disjoint, complete, non-empty and reproducible partitions; groups never straddle partitions or folds; temporal splits keep Train/Validation strictly before Test; time-series folds never validate on older rows; target bins hold enough rows and are given up only when two such bins are impossible.
* **Authority:** Derived.

### [tests/unit/test_properties_leakage.py](tests/unit/test_properties_leakage.py)
* **Purpose:** Hypothesis property tests for the leakage rules (FR-ING-02, FR-FE-01, ADR-001, ADR-009): for generated variables and chains of derived features, the data-free rules report exactly the leakage findings an independent oracle predicts (`I-LEAK-001`, `W-LEAK-001`, `E-LEAK-001`, `E-LEAK-002`, inherited transitively), and the target and `after_target` variables never become features.
* **Authority:** Derived.

### [tests/unit/test_estimator_registry.py](tests/unit/test_estimator_registry.py)
* **Purpose:** `CatBoostRegressor` and `NGBRegressor` from the registry: seed and determinism settings, reproducible fits with the same seed, no files in the working directory, stacking and voting ensembles, and `E-CFG-013` parameter discovery.
* **Authority:** Derived.

### [tests/unit/test_binary_task.py](tests/unit/test_binary_task.py)
* **Purpose:** The binary task: labels, class checks, partitions, class weights, naive reference, every registered classifier alone and in ensembles, and the configuration rules of the task.
* **Authority:** Derived.

### [tests/unit/test_binary_metrics.py](tests/unit/test_binary_metrics.py)
* **Purpose:** The engine's binary metrics give the worked examples of `classification-metric-definitions.md`, undefined cases have a reason, and custom metrics get labels.
* **Authority:** Derived.

### [tests/unit/test_task.py](tests/unit/test_task.py)
* **Purpose:** The task interface: the engine has exactly the tasks the contract offers, no module but `task.py` reads or compares the task type, and each regression behaviour (target checks, strata, transform wrapper, naive reference, extrapolation audit).
* **Authority:** Derived.

### [tests/unit/test_synthetic_generator.py](tests/unit/test_synthetic_generator.py)
* **Purpose:** The generator is deterministic, has the contract's columns and distributions, carries real signal, applies defect switches, drifts inference data on request, and draws classification labels from the documented ground truth.
* **Authority:** Derived.

### [tests/acceptance/test_pipeline_determinism.py](tests/acceptance/test_pipeline_determinism.py)
* **Purpose:** Placeholder for the determinism acceptance test; contains only a comment. The working acceptance tests are in `test_validate_scenarios.py`.
* **Note:** Will be superseded by pytest-bdd step definitions that bind `reproducibility.feature`.
* **Authority:** Placeholder.

---

## 5. `tools/` — automation

### [tools/ci/affected_acceptance.py](tools/ci/affected_acceptance.py)
* **Purpose:** Selects the acceptance scenarios a change can affect, for pull requests (`make test-acceptance-affected`): a changed feature file or binding module selects its scenarios; a changed engine module selects the scenarios that run a stage whose import closure (the import-linter graph) contains it, the CLI and configuration loader counting for every stage; shared ground (harness, steps, fixtures, dependencies, schemas, decision tables, generated files, the CI workflow, this selector) selects all; documentation selects none. The stages a scenario runs come from its steps.
* **Relations:** Tested by `tests/contract/test_affected_acceptance.py`; the nightly workflow runs every scenario.
* **Authority:** Governance.

### [tools/scripts/regression_reference.py](tools/scripts/regression_reference.py)
* **Purpose:** Proves that a change leaves regression results alone (ADR-010): `capture` runs five full cases with the engine of a given `src/` folder and records notices, promotion, Parquet artifacts, reports, bundle metadata and figure hashes with run identity masked; `compare` lists every difference at full precision. Captures are machine-specific and not committed.
* **Relations:** ADR-010; tested by `tests/contract/test_regression_reference.py`.
* **Authority:** Derived.

### [tools/validators/validate_specs.py](tools/validators/validate_specs.py)
* **Purpose:** The specification linter behind `make spec-lint`. Seventeen checks:
  * schemas are valid JSON Schema; fixtures pass or fail their schema as intended (loaded as YAML 1.2 with duplicate keys rejected);
  * the spec's YAML block equals the reference fixture; the reference configuration raises no error under the data-free rule oracle (`config_semantics.py`); every invalid fixture fails for exactly its code and every configuration-only code has a fixture;
  * every feature file parses; every decision table is well-formed;
  * every error code is defined once, has the right severity, is used somewhere, and points to an existing requirement;
  * every referenced spec/test path exists; every `FR-*`/`SEC-*` requirement is tagged on at least one scenario, requirement tags appear on scenarios only, and every tag is a real requirement; every error code is positively asserted by a scenario;
  * every concrete step matches exactly one step-catalogue pattern and every pattern is used;
  * every scenario is bound exactly once by a `*_SCENARIOS` mapping in `tests/acceptance/test_*.py`, and every binding names a scenario that exists;
  * every feature and scenario tag matches the tag table in `specs/behavior/features/README.md` (structured tags, `@NFR-<area>` areas named in the specification, and the listed topic tags);
  * the spec header's contract version equals the fixture's `config_version`; the schema, `metric-direction.csv` and `metric-definitions.md` list the same metrics;
  * no mojibake and no pre-ADR-004 source paths in files git tracks or would track (ignored files are skipped).
* **Relations:** Imported by `tests/contract/test_spec_consistency.py`. Paths that are referenced before they exist are listed in its `PLANNED_PATHS`.
* **Authority:** Governance.

### [tools/validators/config_semantics.py](tools/validators/config_semantics.py)
* **Purpose:** The spec oracle for every rule decidable from a configuration file alone: contract version, variables and type/option compatibility, leakage (including derived features), outlier weights and thresholds, references, split/CV compatibility, custom metrics, the estimator registry, plugin modules (inspected with `ast`, never imported), and the at-least-one-feature rule. Returns `CODE: message` findings.
* **Relations:** Used by `validate_specs.py` for the reference configuration and the invalid fixtures. Not covered (need data or estimator introspection): `E-CFG-013`, `E-IO-001` and data checks. It keeps the examples honest; it is not the engine.
* **Authority:** Governance.

### [tools/validators/test_guard.py](tools/validators/test_guard.py)
* **Purpose:** The test-weakening guard behind `make test-guard` and the Test Guard workflow. Compares the working tree with a base git ref and reports removed test functions or scenarios, lost Examples rows, new skips (in code, not strings) or `@skip`/`@wip` tags, fewer `assert` statements, lower Hypothesis `max_examples`, a lower coverage floor, a removed `--strict-markers`, removed ruff rule families or added ignores, removed import-linter contracts or spec-lint checks, codes added to `ORACLE_GAPS` or removed from `CONFIG_ONLY_CODES`, and removed `make` steps in CI. `--report-only` prints without failing.
* **Relations:** Tested by `tests/contract/test_test_guard.py`; also run by the Stop hook.
* **Authority:** Governance.

### [tools/validators/spec_diff.py](tools/validators/spec_diff.py)
* **Purpose:** The breaking-change detector behind `make spec-diff` (ADR-008). Compares each JSON Schema with its version on a base git ref, classifies every difference (removed or newly required properties, enum changes, tightened bounds, changed defaults, stricter `additionalProperties`, …) as breaking or additive, and fails when the configuration or manifest version was not bumped accordingly. Also has a pairwise mode (`--old`/`--new`) for reviewing two schema files.
* **Relations:** Tested by `tests/contract/test_spec_diff.py`; run in CI against the pull request's base branch.
* **Authority:** Governance.

### [tools/generators/codegen.py](tools/generators/codegen.py)
* **Purpose:** `make codegen`: copies `specs/data/schemas/*.json` and `specs/behavior/matrices/*.csv` into `src/ml_cycle/generated/specs/` and writes `generated/contract.py` with the contract version from the main specification header. Pydantic model generation (ADR-003) is the next step.
* **Authority:** Governance.

### [tools/generators/make_invalid_fixtures.py](tools/generators/make_invalid_fixtures.py)
* **Purpose:** Regenerates `tests/fixtures/invalid/config/` (`make fixtures`): the reference configuration without plugins, one minimal mutation per data-free error code, and copies of the reference plugins (the custom-metric copy adds a deliberately wrong function for `E-PLG-003`).
* **Relations:** Run after any change to the reference configuration; `make spec-lint` fails if a fixture no longer fails for exactly its code.
* **Authority:** Governance.

## 6. `src/ml_cycle/` — the engine (version 2.6.0: every stage)

The engine implements every stage: `validate` (CLI and exit codes, configuration loading and every data-free rule, run creation with manifest, lock and JSON Lines log, data ingestion, the validated snapshot and the partitions), `eda`, `train` and `evaluate` in training runs, and `predict` in inference runs. The engine major version equals the configuration contract major version (FR-VER-01). Layout per ADR-004: `core` holds pure logic (no I/O), `adapters` the CLI and filesystem, `shared` cross-cutting code.

### [src/ml_cycle/__init__.py](src/ml_cycle/__init__.py)
* **Purpose:** Package marker and engine version (`2.6.0`), recorded in every manifest.

### [src/ml_cycle/cli.py](src/ml_cycle/cli.py)
* **Purpose:** The `python -m ml_cycle.cli` entry point required by the specification; delegates to the CLI adapter.

### [src/ml_cycle/adapters/inbound/cli.py](src/ml_cycle/adapters/inbound/cli.py)
* **Purpose:** Argument parsing (usage errors are `E-CLI-001`, exit 2), stage precedence (`W-CLI-001`), flag-combination rules, configuration loading, run creation, the per-stage loop, manifest bookkeeping, interruption (`E-RUN-005`, exit 130) and internal errors (`E-INT-001`, traceback only in the log).
* **Relations:** FR-CLI-01…03, FR-RUN-01…05.

### [src/ml_cycle/adapters/outbound/files.py](src/ml_cycle/adapters/outbound/files.py)
* **Purpose:** SHA-256 hashing, atomic writes for bytes and Parquet (temporary file plus rename) that refuse a path resolving outside its configured directory, symlinks followed (`E-IO-001`, SEC-04; every caller names its directory), and dataset reading for csv, parquet and xlsx that keeps raw text and duplicate headers intact; `.xlsx` files expanding more than 20× are rejected (SEC-09).
* **Relations:** NFR-OPS-01, FR-ING-01.

### [src/ml_cycle/adapters/outbound/ngboost_regressor.py](src/ml_cycle/adapters/outbound/ngboost_regressor.py)
* **Purpose:** Registry import path of `NGBRegressor`: a subclass of `ngboost.NGBRegressor` tagged as a scikit-learn regressor (with R² `score`), so that stacking and voting ensembles accept it. The engine uses its point predictions only.
* **Relations:** FR-CFG-05; `estimator-registry.csv`.

### [src/ml_cycle/adapters/outbound/run_store.py](src/ml_cycle/adapters/outbound/run_store.py)
* **Purpose:** UTC run IDs created by exclusive file creation with one-second stepping on collision, manifest load and atomic save, run locks with stale-lock reclaim, and the environment snapshot. Process liveness is checked through the Win32 API on Windows, because `os.kill(pid, 0)` would terminate the process there.
* **Relations:** FR-RUN-01, FR-RUN-02, FR-RUN-04; `run_manifest.schema.json`.

### [src/ml_cycle/core/domain/config_rules.py](src/ml_cycle/core/domain/config_rules.py)
* **Purpose:** Every configuration rule decidable without data (contract version, variables, type/option compatibility, leakage including derived features, thresholds, references, split/CV compatibility, metrics, estimator registry, plugin modules inspected with `ast`, at least one feature). Returns `CODE: message` findings. Shared by the engine and `make spec-lint` (through `tools/validators/config_semantics.py`).

### [src/ml_cycle/core/domain/ingestion.py](src/ml_cycle/core/domain/ingestion.py)
* **Purpose:** FR-ING-01…09 as pure data-frame transformations: column checks, sentinel normalization, type coercion (numerical, boolean tokens, datetimes with time zones, categorical and ordinal), range actions, exact duplicates, primary keys, target integrity, sample weights, split keys, and the onehot cardinality check on Train+Val.

### [src/ml_cycle/core/domain/partitioning.py](src/ml_cycle/core/domain/partitioning.py)
* **Purpose:** FR-MOD-01: random, stratified-binned (with bin merging and random fallback), group and temporal splits; validation split or CV fold assignment (`_cv_fold`) for k-fold, stratified, group and time-series methods; for a classification task the check that Test and the training rows of every fold hold every class (FR-TSK-03).

### [src/ml_cycle/core/domain/task.py](src/ml_cycle/core/domain/task.py)
* **Purpose:** The task interface of ADR-010 with its regression and binary implementations: target checks and values, stratification bins, target-transform wrapper, voting and stacking ensembles, target-encoding mode, naive reference, bundle target metadata, class checks and weights, extrapolation audit and prediction columns. `task_for(cfg)` is the only place that reads the task type.
* **Relations:** ADR-010; `tests/unit/test_task.py`, `tests/unit/test_binary_task.py`.

### [src/ml_cycle/core/domain/classification_metrics.py](src/ml_cycle/core/domain/classification_metrics.py)
* **Purpose:** The binary metrics of `classification-metric-definitions.md`, with the reason when one is undefined; called by `metrics.py`.

### [src/ml_cycle/core/use_cases/regression_diagnostics.py](src/ml_cycle/core/use_cases/regression_diagnostics.py)
* **Purpose:** The regression task's diagnostics in `evaluate`: the test-residuals frame, the champion's worst errors and the count of predictions outside the training range.
* **Relations:** FR-EVL-03; `test-residuals-schema.md`.

### [src/ml_cycle/adapters/inbound/regression_report.py](src/ml_cycle/adapters/inbound/regression_report.py)
* **Purpose:** The regression task's share of the evaluate output: the residuals artifact's name, the diagnostic plots, and the Worst Errors and Extrapolation sections of the report.
* **Relations:** FR-EVL-03, `report-structure.md`; used by the evaluate stage adapter.

### [src/ml_cycle/core/ports/__init__.py](src/ml_cycle/core/ports/__init__.py)
* **Purpose:** The `ArtifactWriter` port the core uses to persist artifacts without doing I/O itself.

### [src/ml_cycle/core/use_cases/validate.py](src/ml_cycle/core/use_cases/validate.py)
* **Purpose:** The validate stage: ingest, write the snapshot, partition, check cardinality, write the partitions.

### [src/ml_cycle/shared/config/loader.py](src/ml_cycle/shared/config/loader.py)
* **Purpose:** Configuration loading: YAML 1.2 with duplicate keys and Python tags rejected (`E-CFG-001`), JSON Schema validation reporting every violation with readable key paths (`E-CFG-002`), schema defaults, the data-free rules, plugin imports with signature and constructor binding checks (`E-PLG-*`), estimator parameter introspection (`E-CFG-013`), writable output folders (`E-IO-001`), path resolution against the configuration's folder and module hashes.

### [src/ml_cycle/shared/errors/__init__.py](src/ml_cycle/shared/errors/__init__.py)
* **Purpose:** `Finding`, `PipelineError` (carries one or more `E-` findings so all are reported together), `Notices` for `W-`/`I-` codes, and the exit-code mapping.

### [src/ml_cycle/shared/telemetry/__init__.py](src/ml_cycle/shared/telemetry/__init__.py)
* **Purpose:** The daily JSON Lines log (UTC date, one event per line, written with a single append) and the console messages.

### Package markers
[src/ml_cycle/adapters/__init__.py](src/ml_cycle/adapters/__init__.py), [src/ml_cycle/adapters/inbound/__init__.py](src/ml_cycle/adapters/inbound/__init__.py), [src/ml_cycle/adapters/outbound/__init__.py](src/ml_cycle/adapters/outbound/__init__.py), [src/ml_cycle/core/__init__.py](src/ml_cycle/core/__init__.py), [src/ml_cycle/core/domain/__init__.py](src/ml_cycle/core/domain/__init__.py), [src/ml_cycle/core/use_cases/__init__.py](src/ml_cycle/core/use_cases/__init__.py), [src/ml_cycle/shared/__init__.py](src/ml_cycle/shared/__init__.py), [src/ml_cycle/shared/config/__init__.py](src/ml_cycle/shared/config/__init__.py) are empty package markers.

### `src/ml_cycle/generated/` — generated by `make codegen` (do not edit)
Copies of the machine-readable specification the engine reads at runtime, plus the contract version. **Authority:** Derived; `make verify-drift` fails if they differ from what codegen produces.

| Generated file | Source |
| :--- | :--- |
| [__init__.py](src/ml_cycle/generated/__init__.py) | package marker |
| [contract.py](src/ml_cycle/generated/contract.py) | `main specification header` |
| [specs/behavior/matrices/deprecated-keys.csv](src/ml_cycle/generated/specs/behavior/matrices/deprecated-keys.csv) | `specs/behavior/matrices/deprecated-keys.csv` |
| [specs/behavior/matrices/derived-feature-operations.csv](src/ml_cycle/generated/specs/behavior/matrices/derived-feature-operations.csv) | `specs/behavior/matrices/derived-feature-operations.csv` |
| [specs/behavior/matrices/error-policy.csv](src/ml_cycle/generated/specs/behavior/matrices/error-policy.csv) | `specs/behavior/matrices/error-policy.csv` |
| [specs/behavior/matrices/estimator-registry.csv](src/ml_cycle/generated/specs/behavior/matrices/estimator-registry.csv) | `specs/behavior/matrices/estimator-registry.csv` |
| [specs/behavior/matrices/metric-direction.csv](src/ml_cycle/generated/specs/behavior/matrices/metric-direction.csv) | `specs/behavior/matrices/metric-direction.csv` |
| [specs/behavior/matrices/missingness-triage.csv](src/ml_cycle/generated/specs/behavior/matrices/missingness-triage.csv) | `specs/behavior/matrices/missingness-triage.csv` |
| [specs/behavior/matrices/out-of-range-actions.csv](src/ml_cycle/generated/specs/behavior/matrices/out-of-range-actions.csv) | `specs/behavior/matrices/out-of-range-actions.csv` |
| [specs/behavior/matrices/plot-type-compatibility.csv](src/ml_cycle/generated/specs/behavior/matrices/plot-type-compatibility.csv) | `specs/behavior/matrices/plot-type-compatibility.csv` |
| [specs/behavior/matrices/split-cv-compatibility.csv](src/ml_cycle/generated/specs/behavior/matrices/split-cv-compatibility.csv) | `specs/behavior/matrices/split-cv-compatibility.csv` |
| [specs/behavior/matrices/task-compatibility.csv](src/ml_cycle/generated/specs/behavior/matrices/task-compatibility.csv) | `specs/behavior/matrices/task-compatibility.csv` |
| [specs/behavior/matrices/variable-option-compatibility.csv](src/ml_cycle/generated/specs/behavior/matrices/variable-option-compatibility.csv) | `specs/behavior/matrices/variable-option-compatibility.csv` |
| [specs/data/schemas/hitl_overrides.schema.json](src/ml_cycle/generated/specs/data/schemas/hitl_overrides.schema.json) | `specs/data/schemas/hitl_overrides.schema.json` |
| [specs/data/schemas/pipeline_config.schema.json](src/ml_cycle/generated/specs/data/schemas/pipeline_config.schema.json) | `specs/data/schemas/pipeline_config.schema.json` |
| [specs/data/schemas/run_manifest.schema.json](src/ml_cycle/generated/specs/data/schemas/run_manifest.schema.json) | `specs/data/schemas/run_manifest.schema.json` |

## 7. `assets/` — templates for users

### [assets/pipeline_config_intake_template.xlsx](assets/pipeline_config_intake_template.xlsx)
* **Purpose:** Intake questionnaire filled in once a dataset exists, gathering what is needed to write `pipeline_config.yaml` (spec §3). Sheets: Instructions (conventions, colour legend, live checks such as the number of dependent variables and the outlier weight sum), Dataset_Profile (file facts, business context, inference and governance questions, each mapped to the YAML key it informs), one reference sheet per top-level section with one row per key (YAML path, description, type, required, default, allowed values, constraints, input cell, when it applies, rules and error codes), and table sheets for repeated entries: Column_Dictionary (`variables`, plus profiling notes that are not exported), Derived_Features, EDA_Charts, Candidates, Search_Spaces and Custom_Metrics. Inputs have dropdowns for enumerations, booleans, estimators and declared variable names; labels are protected without a password.
* **Relations:** Generated by [tools/generators/make_intake_template.py](tools/generators/make_intake_template.py); checked by [tests/contract/test_intake_template.py](tests/contract/test_intake_template.py). Converted to YAML (and prefilled from YAML) by [tools/scripts/intake_to_config.py](tools/scripts/intake_to_config.py). HITL overrides are out of scope (separate file, ADR-006).
* **Authority:** Derived (regenerate, never edit).

### [tests/e2e/test_cli_e2e.py](tests/e2e/test_cli_e2e.py)
* **Purpose:** The engine as users run it, in a separate process: `validate` on synthetic data exits 0 and leaves a completed manifest, its artifacts and a log; usage errors exit 2 without creating a run; an invalid configuration exits 1 and names `E-CFG-001`; a wheel built from the repository contains every `ml_cycle` module and the generated specifications. Catches packaging and entry-point problems the in-process acceptance harness cannot.
* **Authority:** Derived.

### [tests/security/test_threat_model.py](tests/security/test_threat_model.py)
* **Purpose:** The threat model's Verification list as fast tests, one section per requirement: tampered and sidecar-less bundles never unpickled (SEC-01, with a canary proving no code ran), plugin paths and a symlink or junction escaping the root (SEC-02), `!!python/object` and duplicate keys (SEC-03), chart slugs that cannot leave the figures directory, including a Hypothesis property (SEC-04), environment secrets absent and never interpolated (SEC-05), URL schemes in path fields (SEC-06), `estimator: "os.system"` and registry import paths (SEC-07), Markdown and HTML injection with a Hypothesis property over the escaper (SEC-08), an XML-bomb and an external-entity `.xlsx` (SEC-09), edited embedded plugin source and disallowed plugin imports (SEC-10); a traceability test fails when a SEC requirement has no test.
* **Relations:** `specs/behavior/features/security.feature` covers the same requirements end to end.
* **Authority:** Derived.

### [tests/ai-evals/skill_evals.py](tests/ai-evals/skill_evals.py)
* **Purpose:** Agent evals for the skills: each case runs `claude -p` on a realistic task (add a warning code, write an ADR, register an estimator, convert an intake workbook) in a fresh worktree with the project's hooks active, then grades the result with deterministic checks (rows, fixtures, contract bump, links, spec-lint). `--dry-run` skips the agent and requires every check to fail on the untouched tree.
* **Relations:** Run by `.github/workflows/skill-evals.yml`.
* **Authority:** Governance.

## 8. Folders without files yet

`src/ml_cycle/generated/{clients,mocks,servers,types}/`, `tests/performance/` (planned by `specs/architecture/nfr/performance-and-operations.md`), `infra/**`, `tools/linters/` and `docs/**` contain only `.gitkeep` placeholders. Their intended contents are described in [STRUCTURE.md](STRUCTURE.md).
