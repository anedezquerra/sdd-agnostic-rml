# sdd-ml-regression

A **Spec-Driven Development (SDD)** repository where formal, machine-readable specifications in `specs/` serve as the single source of truth from which code, types, tests, infrastructure policies, and documentation are derived and verified.

## Quickstart

```bash
# Install the engine with its development tools, at the versions pinned in constraints.txt
pip install -c constraints.txt -e ".[dev]"

# View all available SDD workflow commands
make help

# 1. Check that the specifications are consistent
make spec-lint

# 2. Copy schemas and decision tables into the engine package
make codegen

# 3. Run all verification suites (unit, integration, contract, acceptance)
make test-all
```

## Running the engine

Engine 2.6.0 implements the `validate` stage: configuration checks, data ingestion, the validated snapshot and the Train/Validation/Test partitions, with a run manifest and a daily JSON Lines log. It also resolves `--run-id` continuations: it checks the run and verifies upstream artifact hashes. The `train` stage applies HITL overrides, benchmarks the models, tunes them, promotes a champion and writes bundles, CV metrics and the training report. The `eda` stage analyses the Train+Val rows (missingness triage, composite outliers, target diagnostics, association and collinearity), renders the declared charts and writes the EDA summary and report. The `evaluate` stage loads the bundles after their SHA-256 check, scores both models on Train+Val, CV and Test with seeded bootstrap intervals, and writes the test residuals, four diagnostic plots and the evaluation report (worst errors, permutation importance, optional SHAP, extrapolation). The `predict` stage scores a new dataset with a verified bundle (`--model`, `--input`) in its own inference run: it applies the training-time ingestion rules, keeps every row in input order, checks drift (PSI), unseen categories, out-of-range values, extrapolation and library versions, and writes the predictions and the inference audit.

```bash
python -m ml_cycle.cli --config path/to/pipeline_config.yaml --stage validate
```

Exit codes: `0` success (warnings allowed), `1` error, `2` usage error, `130` interrupted. Every error and warning has a stable code listed in `specs/behavior/matrices/error-policy.csv`.

## Configuring a new dataset

Fill in [`assets/pipeline_config_intake_template.xlsx`](./assets/pipeline_config_intake_template.xlsx) first: it asks for the dataset profile, one row per column and every configuration key with its default and allowed values, then convert it with `python tools/scripts/intake_to_config.py filled.xlsx -o pipeline_config.yaml`, which also checks the result against every configuration rule (`--prefill pipeline_config.yaml -o filled.xlsx` goes the other way). The workbook is generated from the configuration schema; regenerate it with `make intake-template` after a schema change.

## Key Documents
* **[STRUCTURE.md](./STRUCTURE.md)**: Complete directory-by-directory architecture guide (every folder explained).
* **[FILES.md](./FILES.md)**: File-by-file reference: what each file defines, how it relates to the others, and whether it is a source of truth.
* **[CONTRIBUTING.md](./CONTRIBUTING.md)**: Spec-first contribution rules and pull request checklist.
* **[CHANGELOG.md](./CHANGELOG.md)**: Version history tracking specification and implementation changes.
