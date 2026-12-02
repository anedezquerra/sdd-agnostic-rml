---
name: intake-to-config
description: Turn a filled configuration intake workbook (from assets/pipeline_config_intake_template.xlsx) into a validated pipeline_config.yaml with tools/scripts/intake_to_config.py, explain any cell or rule errors in plain words, and help fix them; or prefill a workbook from an existing YAML. Use when a user has filled in the Excel intake template, wants to edit a configuration in Excel, or asks how to start a new project's configuration.
---

# Intake workbook → pipeline_config.yaml

The workbook `assets/pipeline_config_intake_template.xlsx` is generated from the configuration schema (`make intake-template`); every configuration key has a row, with its default and allowed values. `tools/scripts/intake_to_config.py` converts it and validates the result. Never hand-edit the template in `assets/`; users fill in a copy.

## 1. Convert
```
python tools/scripts/intake_to_config.py <filled.xlsx> -o <project folder>/pipeline_config.yaml
```
Write the YAML into the user's project folder: relative paths in it (`paths.input_data`, plugin modules) resolve against the YAML's folder, so a YAML written elsewhere reports plugin files as missing (`E-PLG-001`, `E-PLG-005`).

## 2. Read the result
- **Cell errors** (a word in a number cell, an unparseable mapping, a table row without a name): reported with sheet and cell, and **nothing is written**. Tell the user exactly which cells to fix.
- **Rule findings**: the YAML is written, then checked against the schema and every data-free rule; findings are printed and the exit code is 1. Explain each code from `specs/behavior/matrices/error-policy.csv` (`condition` and `behavior` columns) in plain words, and say which sheet and row to change. `E-CFG-002 … is a required property` means a required key was left blank.
- **Notices** (`W-`/`I-`) do not fail the conversion but are worth reading, for example `W-LEAK-001` (a `near_target` feature included by opt-in).
- Blank cells are omitted, so schema defaults apply.

## 3. Iterate
Fix in the workbook, not in the YAML, while the workbook is the user's source; convert again until it exits 0. Once the user maintains the YAML directly, prefill a fresh workbook from it to go back to Excel:
```
python tools/scripts/intake_to_config.py --prefill pipeline_config.yaml -o filled.xlsx
```
`--no-validate` skips the checks (only for debugging the converter).

## 4. Next step
Run `python -m ml_cycle.cli --config pipeline_config.yaml --stage validate` from the project folder with the real dataset at `paths.input_data`: it adds the data checks (`E-ING-*`, `E-PRT-*`) the converter cannot do. HITL overrides are not in the workbook; they live in their own file (ADR-006).

## When the converter itself is wrong
If a valid workbook converts wrongly, or a schema change is not reflected, it is a tooling bug: reproduce it with `tests/contract/test_intake_template.py` (round-trip of the reference configuration) and fix it through `spec-change`; regenerate the template with `python tools/generators/make_intake_template.py`.
