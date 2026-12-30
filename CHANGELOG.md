# Changelog

All notable specification and implementation changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Specifications (`specs/`)
- Contract 2.7 (in development, additive): binary classification for `validate` and `train` (spec §3.1, FR-TSK-01 to FR-TSK-04, `binary-classification.feature`). New keys `project.task_type`, `variables[].positive_class` and `modeling.class_weight`; `stratified` split and `stratified_kfold` CV; ten binary metrics; eleven classifiers. New decision table `task-compatibility.csv` and a `tasks` column in `estimator-registry.csv` and `metric-direction.csv`. New codes `E-CFG-021`, `W-CFG-003`, `E-ING-014`, `E-ING-015` and `E-PRT-002`. A target type that does not fit the task is now `E-CFG-012`; until 2.6 the schema refused it with `E-CFG-002`. `eda`, `evaluate` and `predict` follow for binary before 2.7 is released.
- Model bundle `schema_version` 1.2: a classification bundle records `task_type`, `classes`, `positive_class` and `class_counts`. Bundles 1.0 and 1.1 stay readable.
- ADR-010 (classification task types): binary, multi-class and multi-target classification will join the engine through a declared `project.task_type`, in additive contract versions, with the decision threshold never chosen on Test. The specification's non-goals, index and glossary follow. Nothing is implemented yet and the contract stays 2.6.
- `classification-metric-definitions.md`: formulas, undefined cases and worked examples for the planned classification metrics, checked against scikit-learn by `tests/contract/test_classification_metrics.py`.
- FR-MOD-01: sparse target bins merge from the lowest up into as many filled bins as possible, and a stratum always has enough rows for both sides of the split. FR-VIS-02 and NFR-REPRO: strip jitter and regression confidence bands follow `random_state`. No contract change.
- `synthetic-dataset.md`: a classification variant of the synthetic data, implemented as `make_synthetic_classification`.
- SEC-04 (threat model): a path that resolves outside its configured directory is `E-IO-001` and nothing is written. `error-policy.csv`: `E-IO-001` also covers an artifact path outside its directory, is detected in any stage and cites SEC-04.
- `features/README.md`: the tag table lists `@NFR-<area>` and the topic tags, and every tag must match it (checked).
- ADR-004: `make architecture` enforces the package-layout rules.
- New decision table `specs/behavior/matrices/deprecated-keys.csv` (deprecated key path, replacement and the major version that removes it), copied into the engine by `make codegen`. ADR-008 §4 now names it. The table is empty: the current contract deprecates no key.

### Implementation (`src/ml_cycle/`)
- Binary task (`BinaryTask` in `core/domain/task.py`, metrics in `core/domain/classification_metrics.py`): label checks instead of silently dropped labels, class-stratified splits and folds, a check that every fold and Test hold both classes, probability-averaging voting, stacking on class-stratified inner folds, class weights per fold and at the refit, and class counts in the training report. Regression is unchanged: five full runs differ from the previous engine only in the contract and bundle versions and the two new default keys.
- Stratification on small datasets (FR-MOD-01): sparse target bins no longer collapse into one, which made the split random with `W-PRT-004` below about 100 rows although two or more bins were possible. A `test_size` or `validation_size` too small for one row per bin now gives fewer bins instead of a scikit-learn `ValueError`. Partitions change only for datasets where bins are merged; with 10 bins and 5 folds, 100 evenly spread rows per split or more are unaffected.
- `scatter_reg` and `boxplot_strip` charts are drawn with `random_state`, so identical runs give identical image files.
- Task interface (ADR-010 section 2): what depends on the kind of prediction moved from the stages into `core/domain/task.py`, with regression as its only implementation; residual diagnostics and their report sections are modules of their own. No behaviour change: five full runs give identical notices, scores, predictions, reports and bundles before and after.
- Every artifact write is checked against its configured directory (SEC-04): `atomic_write_bytes` and `atomic_write_parquet` take the directory as a required argument and refuse, with `E-IO-001` and nothing written, a path that resolves outside it, following symlinks. Reports, figures, model bundles and sidecars, Parquet files, manifests and the inference audit all name their directory; strict mypy makes a missing one a type error.
- Estimator-library lists come from `estimator-registry.csv` instead of hand-kept copies: the run manifest's tracked packages and the predict stage's library-version check (`W-PRD-006`) cover every registry library, and SHAP's tree explainer is used for the registry's tree-based scikit-learn estimators. The leakage audit lists every `I-LEAK-*` and `W-LEAK-*` code of `error-policy.csv`. EDA reuses the feature kinds of preprocessing (without `datetime`). No behaviour change: every derived list equals the one it replaces.
- The configuration loader reads its deprecation table from the generated `deprecated-keys.csv` and its output-directory keys from the configuration schema (`paths.output_root` and every `paths.*_dir`), instead of hard-coded copies. The train use case reuses the acquisition-time order from `config_rules`. No behaviour change.
- A key-function type error in `config_rules.py` is fixed so the package passes mypy.

### Tooling
- spec-lint checks the binary reference configuration, that every metric is defined for exactly the tasks `metric-direction.csv` gives it, and that `task-compatibility.csv` lists the schema's task types. The intake workbook has the new keys.
- `tools/scripts/regression_reference.py`: runs five regression cases with two versions of the engine and compares every result exactly, to prove that a refactoring changes nothing. All charts are compared by content.
- `make check` runs lint, typecheck, architecture, spec-lint and the test guard in one command.
- `tests/e2e/test_cli_e2e.py`: the engine run as a separate process (exit codes 0, 1 and 2, the manifest, artifacts and log) and a built wheel checked for every module and the generated specifications; part of `make coverage`, so CI runs it on Python 3.11 to 3.13. The wheel builds without build isolation when setuptools is installed and with it otherwise (Python 3.12+ environments do not ship setuptools).
- The tool scripts no longer change `sys.path`: `config_semantics.py` imports the installed engine, and `validate_specs.py` and `intake_to_config.py` load their sibling modules by path.
- CONTRIBUTING.md describes the Claude Code skills, hooks and settings; STRUCTURE.md and FILES.md describe `tests/e2e/`. `tests/performance/` stays as planned by the performance NFR.
- CI job 3 checks out the full history (`fetch-depth: 0`): `tests/contract/test_skills.py` checks that commits cited by skills exist, and the default depth-1 clone lacks them, so the job failed on every Python version.
- Acceptance tests split: pull requests run only the scenarios a change can affect (`make test-acceptance-affected`, `tools/ci/affected_acceptance.py`, using each scenario's stages and the engine's import graph); the full suite runs nightly (`.github/workflows/acceptance-nightly.yml`) and opens an issue when it fails. The test guard counts `make` steps across all workflows, so moving the full run is not a weakening.
- `tests/security/test_threat_model.py`: the threat model's verification list as fast tests for SEC-01 to SEC-10 (canaries prove hostile payloads never run), run in CI job 3 through `make coverage`; a traceability test fails when a requirement has no test.
- Skill checks: `tests/contract/test_skills.py` fails when a skill names a missing file, make target, error code, CLI flag, identifier, scenario or commit; agent evals in `tests/ai-evals/skill_evals.py` (four cases, started by hand in `.github/workflows/skill-evals.yml`) grade what Claude does with a skill.
- mypy runs in strict mode (`strict = true`); the engine is fixed for it (typed rule helpers instead of lambdas, explicit array and float returns), with no behaviour change. The test guard treats turning strict mode off as a weakening.
- Mutation testing of `core/domain` with mutmut (`make mutation`, weekly in `.github/workflows/mutation.yml`, report-only until a baseline score is agreed).
- `CLAUDE.md` and seven Claude Code skills in `.claude/skills/`: `spec-change` (the spec → codegen → test → code loop), `add-error-code`, `add-estimator`, `new-adr`, `add-plugin`, `run-pipeline` (a real end-to-end run on synthetic data) and `intake-to-config`.
- Enforced guardrails for Claude Code (`.claude/settings.json`, `.claude/hooks/`): edits to generated files are refused and edits to guardrail files (checks, CI, gates, hooks, instructions) need the user's approval, through file tools or the shell; force pushes, pushes to `main`, `--no-verify` and history rewrites are refused and every other push asks first; a Stop hook runs ruff, spec-lint, import-linter and the test guard on changed work before a turn ends.
- Test guard: `make test-guard` and the pull-request check `Test Guard` (`.github/workflows/test-guard.yml`) fail when a change removes tests or scenarios, adds skips, drops asserts, lowers the coverage floor or Hypothesis examples, or removes lint rules, spec-lint checks, import-linter contracts or CI steps. The maintainer's `allow-test-weakening` label turns a justified weakening into a report.
- Hypothesis property tests for partitioning and the leakage rules (`tests/unit/test_properties_*.py`); `hypothesis` joins the dev dependencies and the lock file.
- `.github/CODEOWNERS` names the maintainer as owner of every path, replacing the placeholder team handles; the `main` ruleset requires a code-owner approval.
- Lock file `constraints.txt`: every runtime and dev dependency pinned for Python 3.11–3.13, resolved by `make lock` (uv). `make install` and every CI job install with it, so CI no longer picks up new releases on its own. A contract test fails when a dependency of `pyproject.toml` is not pinned.
- Coverage floor: `make coverage` runs the unit, integration and contract suites with branch coverage of `ml_cycle` and fails under 75% (measured: 78%). CI job 3 runs it on every Python version, replacing the separate contract, unit and integration steps.
- New spec-lint check `feature-tags`: every feature and scenario tag matches the tag table of `features/README.md`, so a mistyped tag fails spec-lint.
- pytest runs with `--strict-markers`; `tests/conftest.py` registers every feature-file tag as a marker, replacing the blanket `ignore::pytest.PytestUnknownMarkWarning` filter.
- `make architecture` runs import-linter with two ADR-004 contracts (`core` and `shared` never import `adapters`; `core` imports no plotting library); CI runs it in the lint job.
- ruff checks more rule families (import order, bugbear, comprehensions, pyupgrade, performance, implicit string concatenation, unused `noqa`), and ruff is held below 0.18 so a new minor release is adopted on purpose. The code is fixed for the new rules; `noqa` comments for rules that are not enabled were removed, keeping their explanations as plain comments.
- spec-lint's text-hygiene check lists files with `git ls-files`, so files git ignores (for example local worktrees under `.claude/worktrees/`) no longer fail the check.
- New spec-lint check `scenario-bindings`: every scenario is bound exactly once by the `*_SCENARIOS` mappings in `tests/acceptance/`, and every binding names an existing scenario. A renamed scenario now fails spec-lint instead of a test run.
- New Makefile targets `lint` (ruff, with the rule set pinned in `pyproject.toml`), `typecheck` (mypy, configured in `pyproject.toml`) and `audit` (pip-audit on the project's runtime dependencies). `PYTEST_ALLOW_EMPTY` is removed, so an empty test folder now fails.
- CI runs lint, type-check and dependency audit in a new job, and the contract, unit and integration tests on Python 3.11, 3.12 and 3.13. The acceptance suite runs in its own job on Python 3.11.
- `.pre-commit-config.yaml` runs ruff, spec-lint and codegen before each commit. `pip-audit` and `pre-commit` are added to the `dev` extras.
- `tools/generators/make_intake_template.py` (`make intake-template`) generates `assets/pipeline_config_intake_template.xlsx`, an Excel intake questionnaire for a new dataset: instructions with live checks, a dataset profile, one sheet per top-level configuration section with one row per key (description, type, required, default, allowed values as dropdowns, constraints, rules), a column dictionary for `variables` and tables for derived features, charts, candidates, search spaces and custom metrics. `--check` verifies that every key of the configuration schema is covered and that the workbook matches the current schema.
- `tools/scripts/intake_to_config.py` converts a filled intake workbook into `pipeline_config.yaml`, reporting unreadable cells by sheet and cell and checking the result with the schema and every data-free rule; `--prefill` writes a workbook from an existing configuration.

### Tests (`tests/`)
- "Artifacts are written atomically": the step that simulates a kill mid-write accepts and passes on the `directory` argument that `atomic_write_bytes` now requires (SEC-04); without it the train stage failed with a `TypeError` before the simulated kill.
- `tests/acceptance/conftest.py` (about 4,000 lines) is split into `harness.py` (parsers, `Project`, spies, fixtures and shared helpers) and one step module per domain (`steps_config`, `steps_data`, `steps_outcomes`, `steps_train`, `steps_eda`, `steps_evaluate`, `steps_predict`, `steps_operations`). The conftest re-exports the same 394 step definitions under the same names.
- `tests/fixtures/generators/` is on pytest's `pythonpath`, replacing `sys.path.insert` calls in the test modules.
- Contract tests for the text-hygiene check skipping git-ignored files and for the scenario-bindings check reporting unbound and unknown scenarios.
- `tests/contract/test_intake_template.py`: the intake workbook covers every configuration schema key and was generated from the current schema; the reference configuration round-trips through the converter unchanged.

## [2.6.0] - 2026-11-25

Adds `CatBoostRegressor` and `NGBRegressor` to the estimator registry. Configuration contract 2.6 (additive, ADR-008 §3: decision-table rows that only allow more); the engine moves to 2.6.0 and still reads every 2.x contract up to 2.6.

### Specifications (`specs/`)
- `estimator-registry.csv`: `CatBoostRegressor` (catboost ≥ 1.2; candidate; seed `random_seed`; `task_type=CPU`, `thread_count=1`, `verbose=0`, `allow_writing_files=False`, so no `catboost_info/` is written to the working directory) and `NGBRegressor` (ngboost ≥ 0.6.1; candidate; seed `random_state`; `verbose=False`; point predictions only, never `pred_dist`). Both support sample weights and missing values. Neither is allowed as a stacking meta-estimator, like the other boosting libraries. `thread_count` can be raised in `params` for speed; one thread gives the same model on every machine.
- FR-EVL-03 and `W-EVL-002`: SHAP is computed natively for CatBoost champions; `NGBRegressor` champions skip it with `W-EVL-002` (its trees model distribution parameters).
- `model-bundle-schema.md`: `library_versions` also records `catboost` and `ngboost` when used.
- `model-training.feature`: new scenario outline "CatBoost and NGBoost train as candidates and inside a stacking ensemble, reproducibly" (two train runs per estimator, with a search space for each); three new catalogue steps.
- Contract version 2.6 in the specification header, the reference configuration, the invalid fixtures (`make fixtures`) and the `E-CFG-015` scenario.

### Engine (`src/ml_cycle/`)
- `adapters/outbound/ngboost_regressor.py`: the registry's `NGBRegressor` subclasses `ngboost.NGBRegressor` and tags it as a scikit-learn regressor (scikit-learn ≥ 1.6 otherwise rejects it in stacking and voting ensembles); `score` is R².
- `E-CFG-013` reads an estimator's parameters from its constructor signature as well as `get_params()`: CatBoost's `get_params()` lists only the parameters that were set, so every `params` and `search_spaces` key was rejected.
- The run manifest environment and the predict-stage library-version check (`W-PRD-006`) include `catboost` and `ngboost`.

### Dependencies
- `catboost>=1.2` and `ngboost>=0.6.1` are runtime dependencies, like `lightgbm` and `xgboost`.

### Tests
- `tests/unit/test_estimator_registry.py`: registry entries, seed and determinism settings, reproducible fits and cross-validated predictions with the same seed (different with another seed), no files in the working directory, stacking and voting ensembles, and `E-CFG-013` parameter discovery.

## [2.5.0] - 2026-11-24

First release with every stage implemented and all 252 acceptance scenarios bound. The engine version moves from 0.1.0 to 2.5.0: FR-VER-01 requires the engine major version to equal the configuration major version, and the engine reads configuration contract 2.5.

### Specifications (`specs/`)
- NFR-OPS-01: once an artifact is complete, temporary files that a killed process left for it are removed, so retrying a stage leaves none behind. NFR-OPS-03 now describes SIGKILL: the stage stays `running` and the next `--run-id` invocation reclaims the lock (`W-RUN-001`) and retries the stage. The "Artifacts are written atomically" scenario needed both rules.
- ADR-008 §4: the engine keeps a deprecation table that moves each deprecated key to its replacement before schema validation (`W-CFG-002`). When both keys are given, the replacement wins. Contract 2.5 deprecates no key.
- Step catalogue: meanings for the kill, retry and peak-memory steps.
- `report-structure.md`: the EDA Data Quality section also lists rare categorical labels. SEC-08 requires a category label to appear escaped in the EDA report, but no section showed category labels.
- Two EDA scenarios contradicted FR-VIS-02 and FR-EDA-03, which apply their row thresholds to the analysed rows (80% of the dataset). The large-data chart scenarios now use 70,000 rows instead of 60,000, so that Train+Val exceeds `max_plot_rows` = 50,000. The D'Agostino-Pearson example now uses 7,000 rows instead of 6,000, so that Train+Val exceeds 5,000.
- Lifecycle specification 2.5 (configuration contract `2.5`, additive): optional `exclude_from_training` on variables and derived features. FR-HITL-02 and FR-FE-05 let overrides exclude a feature, but the base schema had no such key, so the merged configuration failed with `E-CFG-002`. Fixtures and the `E-CFG-015` scenario now use 2.5.
- Initialized Spec-Driven Development directory hierarchy and governance templates.
- Lifecycle specification 2.1: run identity and manifest (§2.3), HITL overrides (§2.4), CLI stage precedence and exit codes (§2.2), primary-key integrity (`strict_pk`), general champion promotion rule (both metric directions, ties, zero baseline), configurable bootstrap, custom-metric failure policy, inference contract (§8.3), security requirements (§9.3) and a specification index (§9.4).
- Completed `pipeline_config.schema.json`; added `hitl_overrides.schema.json` and `run_manifest.schema.json`.
- Added ADR-003 (JSON Schema as config source of truth), ADR-004 (package layout), ADR-005 (run manifest), ADR-006 (HITL overrides).
- Added decision matrices: error policy, out-of-range actions, metric direction, split/CV compatibility, plot-type compatibility.
- Added data contracts for EDA summary, CV metrics, test residuals, predictions and the custom-metric plugin; extended the model bundle contract (integrity sidecar, input ranges, library versions).
- Added threat model for bundle and plugin loading (SEC-01 … SEC-07).
- Rewrote the pipeline lifecycle state machine (predict stage, run continuation, failure states).
- Added 10 feature files and extended `leakage-prevention.feature` and `cli-execution.feature`.

- Lifecycle specification 2.2 (robustness revision, configuration contract `2.2`):
  - Leakage: partitions are created in `validate` and EDA excludes the Test set by default (ADR-007, `W-LEAK-002`).
  - Modeling: final refit of persisted models on all Train+Val rows (FR-MOD-06); naive reference predictor (FR-MOD-07); warnings for lift within CV noise, constant features and Test degradation; documented tuning bias; non-finite predictions disqualify a model.
  - Data: boolean, infinite, undeclared-category and timezone handling; duplicate headers, empty files, constant or transform-incompatible targets, invalid sample weights, incomplete split keys and high-cardinality onehot variables are caught in `validate`; stratification bin merging with random fallback.
  - Configuration: `config_version`, YAML 1.2 with duplicate keys rejected, paths relative to the config file, writable-output check, variable type/option compatibility matrix with defaults, estimator parameter validation, at-least-one-feature rule.
  - Operations: UTC run IDs with collision handling, run locks, artifact hash verification, atomic writes, interruption (exit 130) and internal-error codes, JSON Lines logging, performance envelope (new NFR).
  - Inference: PSI drift checks against a training profile stored in the bundle, unseen-category counts, extrapolation share, non-finite prediction and empty-input errors, library-version warnings.
  - Security: SEC-08 report escaping and SEC-09 safe spreadsheet parsing.
  - Error catalogue grows from 56 to 92 codes. Added glossary, synthetic-dataset contract, feature conventions README and `security.feature`; 220 scenarios in total, every requirement traced to at least one.

- Lifecycle specification 2.4 (configuration contract `2.4`, additive: new optional `feature_engineering` section):
  - Feature-engineering extension point (ADR-009; FR-FE-01…06): declarative derived features from a catalogue of 14 operations and plugin transformers, computed inside the model pipeline and fitted on training rows only; leakage inherited from inputs (`E-LEAK-002`); plugin checks in `validate` and `train`; plugin code embedded in bundles (SEC-10).
  - Bundle and manifest schema versions 1.1 (embedded plugins; feature-plugin hash).
  - New codes `E-CFG-019`, `E-CFG-020`, `E-LEAK-002`, `E-PLG-005…007`, `E-FE-001…003`, `W-FE-001`; catalogue at 109 codes; 251 scenarios.
- Lifecycle specification 2.3 (configuration contract `2.3`, additive: new optional `evaluation.huber_delta`):
  - Estimator registry (`estimator-registry.csv`) with roles, sample-weight support, seed injection and determinism settings (FR-CFG-05; `E-CFG-017`, `E-CFG-018`).
  - Exact metric definitions with weighting, undefined cases and a worked example verified against scikit-learn (FR-EVL-04; `W-EVL-006`, `E-TRN-002`).
  - Report structure contract for the three reports (FR-RPT-01).
  - Versioning and compatibility policy (ADR-008; FR-VER-01…03; `W-CFG-002`, `E-PRD-006`, `E-RUN-007`).
  - Error catalogue grows to 99 codes.

- Hyperparameter tuning is disabled in the Background of every feature that trains models but does not test tuning (as `model-training.feature` already did); `config-validation.feature` disables it in its two train scenarios, and `hitl-overrides.feature` and `reproducibility.feature` are unchanged. Tuning was 80% of each train run; the acceptance suite now takes about 37 min.
- Fixed three train-stage scenarios that contradicted the specification: "Stateless operations follow their definitions" and "Invalid derived values are counted" now give their `near_target`-derived feature its own `allow_near_target_in_training` opt-in (FR-FE-03); the latter writes its zeros into Train+Val rows through a new catalogue step, and FR-FE-02 now says `W-FE-001` counts the rows each stage computes (Train+Val in `train`). "Too few rows for the requested folds fails clearly" asks for 10 folds, which 8 rows cannot fill (E-PRT-001).
- Step catalogue (`specs/behavior/features/steps.md`): every concrete step matches exactly one of 391 typed patterns; feature files rewritten to it, and setup-order defects fixed along the way (runs created before configuration or data changes in `evaluation.feature` and `prediction.feature`; HITL path set after run creation; leakage scenario using a `string` feature that the type rules forbid; a fixture value that also violated the schema).
- Requirement tags moved from features to scenarios; every requirement is tagged on at least one scenario and every error code is positively asserted (new `W-PRT-001` scenario).
- Invalid-fixture catalogue: 30 configurations under `tests/fixtures/invalid/config/`, one per configuration-only error code, each failing for exactly its code.
- FR-HITL-01 and ADR-006 state that the overrides path is fixed at run creation; `E-CFG-002` and `E-ING-001` now reference SEC-06 and SEC-09.

### Tooling
- `make test-acceptance` runs the scenarios in parallel (pytest-xdist, `PYTEST_WORKERS=auto`), and `tests/conftest.py` limits native thread pools to one thread per process (single-threaded train runs on the small test datasets are faster: 300 s against 385 s). The acceptance suite takes about 2 h 15 min instead of about 6.5 h.
- `make spec-lint` replaces the partial reference checks with the data-free rule oracle (`tools/validators/config_semantics.py`) and adds step-catalogue, invalid-fixture, scenario-level traceability and code-assertion checks (15 checks); `make fixtures` regenerates the invalid fixtures.
- `make spec-lint` gains a derived-feature check (14 checks); contract tests now total 69, including the reference plugins run against their contracts.
- `make spec-diff` runs `tools/validators/spec_diff.py`, which fails on schema changes without the required version bump; CI runs it against the pull request's base branch.
- `make spec-lint` gains checks for the estimator registry, contract-version consistency and metric lists (13 checks); contract tests now total 60.
- `make spec-lint` now runs `tools/validators/validate_specs.py` (10 consistency checks) and `make test-contract` runs `tests/contract/` (35 tests); other test targets run pytest. Unimplemented targets say so explicitly.
- `pyproject.toml` declares runtime dependencies and the build system; `.gitignore` ignores root-level pipeline outputs.

### Implementation (`src/`)
- Engine version 2.5.0 (`pyproject.toml`, `ml_cycle.__version__`).
- Deprecated configuration keys (FR-VER-02): `loader.DEPRECATED_KEYS` maps each deprecated key to its replacement. The loader rewrites the key and records `W-CFG-002` naming both keys and the version that removes the old one. The table is empty in contract 2.5.
- SIGTERM is handled like SIGINT while stages run: the stage fails with `E-RUN-005` and the process exits with code 130 (NFR-OPS-03).
- Atomic writes remove leftover `.<name>.tmp-<pid>` files of the same target once it is complete (NFR-OPS-01).
- `--help` returns exit code 0 from `main()` instead of raising `SystemExit`, so `main` always returns an exit code.
- Ingestion parses numeric text with correct rounding. pandas' string parser returned about one value in four of a 17-digit text one ulp off, so the same text could give different floats in training and inference.
- **Predict stage** (§8.3, FR-PRD-01…05, SEC-01, SEC-10, FR-VER-03):
  - `--stage predict` creates an inference run (`kind: inference`) whose manifest records the bundle path, its SHA-256 and the source run. The bundle comes from `--model` or `prediction.model_bundle`, the data from `--input` or `prediction.input_data`; neither given is `E-CLI-001`. Configuration notices concern training and are not carried into the run, and the feature plugin module is not required: the bundle embeds it.
  - The bundle is loaded through the same checks as `evaluate` (`E-PRD-001`, `E-SEC-002`, `E-PRD-006`). The inference data is read and ingested with the rules frozen in the bundle (sentinels, coercion, timezone, declared categories). Missing inputs are `E-PRD-002`, no rows `E-PRD-005`, the target is ignored (`W-PRD-002`) and other columns follow `prediction.unknown_columns` (`W-PRD-001` / `E-PRD-003`).
  - Every row is scored in input order. Out-of-range values follow `out_of_range_action`, with `drop_row` applied as `coerce_to_nan` (`W-PRD-003`, `had_out_of_range`). Non-finite predictions are `E-PRD-004` with their `row_index`.
  - Audit: unseen categories (`W-PRD-005`), PSI against the bundle's training profiles for every input and derived feature (`W-PRD-004`), the share of predictions outside the training target range (`I-PRD-001`), scikit-learn and estimator library versions (`W-PRD-006`) and the leakage audit.
  - Outputs: `<run_id>-predictions.parquet` and `<run_id>-inference-audit.json`.
- **Evaluate stage** (§7, FR-EVL-01…04, SEC-01, SEC-10, FR-VER-03):
  - Bundles are loaded only after their `.sha256` sidecar matches (`E-PRD-001`, `E-SEC-002`). A probe unpickle reads the schema version (`E-PRD-006` outside ADR-008), then embedded plugin sources are registered after their own SHA-256 check, so edited plugin code never runs. The manifest hash is checked too (`E-RUN-006`).
  - The configuration comes from the champion bundle's `config_snapshot`, so HITL overrides apply. Baseline and champion (or one `baseline_champion`) are scored on the refitted Train+Val rows, CV means and Test, with undefined metrics (`W-EVL-005`, `W-EVL-006`), MAPE zero targets (`W-EVL-001`) and custom-metric failures (`W-PLG-001`).
  - Seeded percentile bootstrap intervals on the champion Test score, skipped below 30 rows (`W-EVL-004`); Test degradation against the selection score (`W-EVL-003`).
  - Outputs: `<run_id>-test-residuals.parquet` (id columns, Train+Val quantile bins, extrapolation and composite-outlier flags), four diagnostic plots and `<run_id>-evaluation-report.md` with the worst errors, permutation importance on raw input columns, native SHAP for LightGBM/XGBoost (optional `shap` for other tree models, else `W-EVL-002`) and the extrapolation share.
- The EDA report lists rare categorical labels, escaped, in its Data Quality section.
- **EDA stage** (§5, FR-EDA-01…05, FR-VIS-01…03, FR-FE-05, ADR-007):
  - `eda` analyses the Train+Val partitions, plus Test with `include_test_rows` (`W-LEAK-002`). Derived features are fitted on the analysed rows.
  - It writes `<run_id>-eda-summary.parquet` (one row per declared variable, then per derived output), one figure per declared chart and `<run_id>-eda-report.md` with the eight sections of the report contract.
  - Analytics: missingness triage; composite outlier scores, whose flags match the Winsorizer bounds used in training; target skewness, kurtosis, zero inflation, Shapiro-Wilk or D'Agostino-Pearson, quantile-bin shares and a transform recommendation; Pearson, Spearman and seeded mutual information; correlation pairs and VIF.
  - Charts: type checks against the compatibility matrix (`W-VIS-001`), the 3-point minimum (`W-VIS-002`), large-data fallbacks on a deterministic subsample (`I-VIS-001`), at most 12 categories plus `other`, sanitized slugs, and the configured format, size and dpi. Figures carry no timestamps.
  - `validate` now stores data-quality counts and per-partition out-of-range counts as Parquet file metadata, so the EDA report shows them without reading the raw data or the Test partition.
- **HITL overrides** (FR-HITL-01…03, ADR-006): `train` reads `paths.hitl_overrides` when it starts. A missing, unparseable or empty file is `E-HITL-001`. Any key outside the allow-list, or an invalid value, is `E-HITL-002`, naming each key as `variables[name].field`. Variables, derived features and candidates are matched by name (`E-HITL-003`). The merged configuration is re-validated with the full rule set (including `E-CFG-014`, which now counts excluded features), and only new notices are added to the stage. Applied overrides are recorded as key / before / after rows in the manifest `hitl` block and the training report, and the bundle freezes the merged configuration and the overrides SHA-256.
- **`train` stage** (FR-MOD-02…07, FR-FE-01…06, FR-EVL-02/04, ADR-001, ADR-009):
  - Every model pipeline is `DerivedFeatures → FeatureBuilder → estimator`. `DerivedFeatures` covers all 14 catalogue operations and plugin transformers, with the plugin output and determinism checks (`E-FE-001`, `E-FE-002`). `FeatureBuilder` builds a `ColumnTransformer` from the training rows of each fit: per-feature imputers, scalers and encoders (one-hot, ordinal, target, frequency, rare-category grouping), datetime parts, `<feature>__missing` indicators, constant-feature dropping (`W-TRN-005`) and winsorizing.
  - Preprocessing is fitted once per fold and shared by all models. The naive reference, baseline and candidates (single, voting, stacking) are scored on identical folds or the validation set. Time-series CV uses expanding windows. Fit failures and non-finite predictions give `W-TRN-001`, or `E-TRN-001` for the baseline.
  - The metrics follow `metric-definitions.md` exactly, with weights and undefined cases. An undefined selection metric is `E-TRN-002`; a failing custom selection metric is `E-PLG-004`; other undefined metrics give `W-EVL-006` / `W-PLG-001`.
  - Optuna tuning uses a seeded sampler, a pruner and the timeout (`I-TRN-001`). Tuned parameters carry into ensembles.
  - Ranking and promotion follow the rubric (ties, inclusive threshold, undefined lift), with `W-TRN-003` and `W-TRN-004`.
  - The models are refitted on Train+Val, and the plugin joblib round trip is checked (`E-FE-003`).
  - Outputs: `cv-metrics.parquet`, joblib bundles (schema 1.1, embedded plugin source) with `.sha256` sidecars, the training report and the manifest `promotion` block.
  - The Test partition is never read.
- Run continuation (`--run-id`, FR-RUN-02…04, FR-VER-03): the run is resolved before any work: manifest schema version (`E-RUN-007`), lock (`E-RUN-004` / `W-RUN-001`), base config hash (`E-RUN-003`), completed or skipped target stage (`E-RUN-001`), prerequisite stage and malformed or unknown run IDs (`E-RUN-002`). A resolution failure leaves the run untouched. Failed stages can be retried. Continuing `train` records a missing `eda` as `skipped`. Only invocation notices (`W-CLI-001`, `W-RUN-001`) carry into the continued stage.
- New and continued runs share one stage executor. Each stage now gets a manifest entry before it runs. Entering `eda`, `train` or `evaluate` verifies the SHA-256 of its upstream artifacts (`E-RUN-006`, naming each artifact). The Test partition is read only by `evaluate`, or by `eda` with `include_test_rows`. Unimplemented stages are now recorded as `failed` with `E-INT-001` instead of being left out of the manifest.
- Engine 0.1.0 implements the `validate` stage end to end: CLI with exit codes and stage precedence, configuration loading (YAML 1.2, schema with readable key paths, every data-free rule shared with `make spec-lint`, plugin imports, estimator parameter introspection, writable outputs), UTC run IDs, manifest, run lock, JSON Lines log, atomic artifacts, ingestion (FR-ING-01…09) and partitioning (FR-MOD-01). Later stages stop with `E-INT-001`.
- `make codegen` ships the schemas and decision tables inside the package; `make verify-drift` now detects untracked or stale generated files.
- Scaffolded hexagonal source layout (`core`, `adapters`, `generated`, `shared`).
- Moved the layout into the `ml_cycle` package (`src/ml_cycle/`) and renamed `use-cases` to `use_cases` (ADR-004).

### Tests (`tests/`)
- Bound the last 10 scenarios; all 252 are bound. In `test_validate_scenarios.py`: the daily log across runs, the CLI module contract, deprecated keys and the SEC-09 XML-bomb spreadsheet. In `test_train_scenarios.py`: atomic writes after a kill, documented defaults, registry determinism settings, HITL overrides and leakage governance, the manifest never left `running`, and SIGINT (exit 130). Added `tests/unit/test_operations.py` (deprecation table, cleanup of leftover temporary files).
- The harness records the estimators each run builds, the run's standard output and, on request, its peak traced memory. It simulates a kill mid-write with an exception the engine does not catch, and a SIGINT with a real signal.
- Bound 25 scenarios in `tests/acceptance/test_predict_scenarios.py`: `prediction`, plus the feature-engineering and security scenarios that score with a bundle (SEC-01, SEC-10). Added `tests/unit/test_prediction_domain.py` (PSI, version comparison, row handling with a stub bundle).
- Bound 74 scenarios in `tests/acceptance/test_evaluate_scenarios.py`: `evaluation`, plus the run-lifecycle, CLI, model-training, EDA, leakage, feature-engineering, artifact-output, reproducibility and security scenarios that run the full pipeline. Added `tests/unit/test_evaluation_domain.py` (bootstrap, degradation, bins, residuals, permutation importance, safe bundle loading).
- Bound 37 scenarios in `tests/acceptance/test_eda_scenarios.py`: `eda-analysis`, `visual-eda` and `hitl-overrides`, plus the run-lifecycle, CLI, leakage and SEC-04 scenarios that need only `validate`, `eda` and `train`. Added `tests/unit/test_eda_domain.py`.
- Added `tests/integration/test_hitl_overrides.py` (22 tests) covering every `hitl-overrides.feature` scenario through a validate run continued by `train`. The scenarios themselves start from a completed `eda` stage and are bound when it lands.
- Added the reference configuration and HITL overrides fixtures; made `bad_leakage_config.yaml` a complete configuration whose only defect is the leakage rule.
- Added the reference custom-metric plugin fixture and the specification contract tests.
- Added the reference feature-plugin fixture (`GroupDeviation`).
- Bound 54 train-stage scenarios in `tests/acceptance/test_train_scenarios.py`. The harness now records training results, file reads and feature-plugin calls during runs, and picks edited rows deterministically. Added unit tests for the metric worked example, the rubric examples, derived operations and outlier bounds.
- Bound 6 more scenarios (9 cases) for run continuation and tampered partitions, with run-alias step definitions. Added `tests/integration/test_run_continuation.py` for the resolution guards whose scenarios also need `train` to succeed.
- Added the synthetic-data generator, pytest-bdd step definitions (153 validate-stage acceptance cases passing), an integration test of a real validate run and generator unit tests.
- Running the scenarios exposed and fixed two specification bugs: a stale contract version in `config-validation.feature` and an `E-CFG-014` scenario that left derived features in place.
