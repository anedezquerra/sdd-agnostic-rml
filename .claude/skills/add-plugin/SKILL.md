---
name: add-plugin
description: Write a custom metric or a feature-transformer plugin for an ml_cycle project, following the plugin contracts and their security limits, declare it in pipeline_config.yaml, and check it with validate and a real run. Use when a user needs a business-specific metric or a project-specific derived feature that the built-in operations do not cover. This is project code, not an engine change.
---

# Write a plugin

Plugins let a project add metrics and features without changing the engine (ADR-009). They are project files next to `pipeline_config.yaml`, never files under `src/ml_cycle/`. Read the contract before writing: `specs/data/contracts/custom-metric-plugin.md` or `specs/data/contracts/feature-plugin.md`, and the limits in `specs/security/threat-models/model-bundle-and-plugin-loading.md`.

## 0. Is a plugin needed?
- A feature: check the declarative operations first, `specs/behavior/matrices/derived-feature-operations.csv` (`ratio`, `product`, `log1p`, `bin`, `group_mean`, …). Use `operation: plugin` only when none fits.
- A metric: check the built-in metrics in `specs/behavior/matrices/metric-direction.csv`.
- Features that need row order (lags, rolling windows, cumulative sums) are out of scope (ADR-009 §6); say so instead of writing a plugin.

## 1. Security and purity limits (both kinds)
- One Python file, at a relative path that resolves **inside the project root** after symlinks (`E-SEC-001`).
- Imports only the standard library, numpy, pandas, scipy and scikit-learn (feature plugins; bundles must load in a standard engine environment).
- No file, network, environment or global-state access; no side effects at import; deterministic (any randomness takes a seed from `params`/`kwargs`).
- The file's SHA-256 goes into the run manifest, and feature plugins are embedded in every model bundle, so a later edit does not change an existing model.

## 2a. Custom metric
Module-level function `name(y_true, y_pred, *, <kwargs>) -> float` on the original target scale; returns a finite float; never negates its result (direction is declared). Declare it:
```yaml
paths:
  custom_metrics_module: "plugins/custom_metrics.py"
evaluation:
  custom_metrics:
    - name: "business_asymmetric_loss"            # used as custom:business_asymmetric_loss
      function: "asymmetric_underprediction_penalty"
      greater_is_better: false
      kwargs: {under_weight: 2.5, over_weight: 1.0}
```
It can be `modeling.primary_metric` or `tie_breaker_metric` as `custom:<name>` (`E-CFG-009` if undeclared). Validate-time failures: `E-PLG-001` (missing file / import error), `E-PLG-002` (no such function), `E-PLG-003` (signature does not bind). At run time a failure is `W-PLG-001` (reported as NaN) or `E-PLG-004` when it selects the model.

## 2b. Feature transformer
A scikit-learn style class (`BaseEstimator, TransformerMixin`): constructor stores `params` unchanged; `fit(X, y=None)` learns from training rows only (state in attributes ending in `_`); `transform(X)` never sees the target and returns one column per declared output, same rows, same order; output survives `joblib` round-trips. It receives `y` in `fit` only with `uses_target: true`. Declare it:
```yaml
feature_engineering:
  plugins_module: "plugins/feature_transformers.py"
  derived_features:
    - name: "temp_vs_tier"
      operation: "plugin"
      plugin_class: "GroupDeviation"
      inputs: ["sensor_temp_c", "service_tier"]
      params: {min_count: 5}
      outputs: [{name: "deviation", type: "numerical"}]   # feature name: temp_vs_tier__deviation
```
Leakage rules are inherited: an input that is the target or `after_target` is `E-LEAK-002`; a `near_target` input needs the opt-in (`E-LEAK-001`/`W-LEAK-001`). Validate checks `E-PLG-005` (module not set or import error), `E-PLG-006` (class missing), `E-PLG-007` (params do not bind); training checks shape and types (`E-FE-001`), determinism (`E-FE-002`) and serialization (`E-FE-003`).

The reference plugins `tests/fixtures/valid/plugins/custom_metrics.py` and `feature_transformers.py` are working examples to copy from.

## 3. Check it
- Unit-test the function or class directly first (edge cases: empty groups, NaN inputs, a single row).
- `python -m ml_cycle.cli --config pipeline_config.yaml --stage validate` must exit 0 with no `E-PLG-*`.
- A full run with the `run-pipeline` skill shows the metric in the reports or the feature in the training report, and repeated runs give identical CV metrics.

## 4. If the engine needs to change
A plugin that the contract cannot express (a new hook, a new argument) is an engine change: use `spec-change`, update the contract file first, and add the rule to the threat model if it widens what plugins can do.
