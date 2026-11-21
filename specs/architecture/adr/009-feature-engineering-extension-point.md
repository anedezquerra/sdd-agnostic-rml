# ADR 009: Feature-Engineering Extension Point

## Status
Accepted

## Context
The engine only offered built-in transformations (imputation, scaling, encoding, datetime extraction). Every real project needs some project-specific features (ratios, interactions, group statistics, domain formulas). Without an extension point, the only option was to fork the engine and edit `src/ml_cycle/`, which breaks principle 1.2.1, makes forks drift apart, and lets each fork silently weaken the leakage and reproducibility guarantees.

Feature engineering is also one of the easiest places to introduce leakage: a feature computed from a post-target variable, from the target itself, or from statistics over all rows (including Test) can make a model look far better than it is.

## Decision
1. **Two levels, both declared in `feature_engineering` in the configuration:**
   * **Declarative derived features**: a fixed catalogue of operations (`specs/behavior/matrices/derived-feature-operations.csv`) such as `ratio`, `product`, `log1p`, `bin`, `group_mean`, configured by name, inputs and parameters, with no code.
   * **Plugin transformers**: scikit-learn-compatible classes in one project module (`feature_engineering.plugins_module`), following `specs/data/contracts/feature-plugin.md`.
2. **Inside the pipeline.** All derived features are computed by the first step of the model `Pipeline`, so stateful operations (bin edges, group means, anything a plugin learns in `fit`) are fitted on the training rows of each fold and on Train+Val for the final refit, exactly like imputers and encoders (ADR-001). Raw inputs are the only inputs at inference; derived features are recomputed.
3. **Leakage rules are inherited, never relaxed.** A derived feature's acquisition time is the latest of its inputs (`long_before_target` < `near_target` < `after_target`). An input that is the target or `after_target` is a hard error (`E-LEAK-002`), not a silent strip, because deriving a feature from such data is always a mistake. A `near_target` input makes the derived feature `near_target`, which needs its own explicit opt-in (`E-LEAK-001` / `W-LEAK-001`). Plugins never receive the target in `transform`, and receive it in `fit` only when declared `uses_target: true`.
4. **Self-contained bundles.** The plugin module's source code and SHA-256 are embedded in every bundle; at load time (after the bundle integrity check, SEC-01) the engine registers the module from the embedded source before unpickling. Prediction never depends on the project's plugin file still existing or being unchanged.
5. **Verified behavior.** At `validate` the engine imports the plugin module (inside the project root, SEC-02) and checks the declared classes; during `train` it checks each plugin's output shape and type, that `transform` is deterministic, and that the fitted transformer can be serialized.
6. **Out of scope for now:** features that need row order across time or groups (lags, rolling windows, cumulative sums). They need time-aware fold construction and inference-time history, which deserve their own ADR.

## Consequences
* Projects customize features in configuration and their own plugin module; the engine stays generic and upgradable (ADR-008).
* Derived features get the same imputation, scaling, encoding, EDA, HITL and drift-check treatment as declared variables.
* Bundles grow by the size of the plugin source and contain project code, which is already the case for any pickle (threat model T10).
