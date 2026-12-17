# ADR 010: Classification Task Types

## Status
Accepted. The task interface of section 2 exists with regression as its only implementation; classification is not implemented yet: contract 2.6 supports regression only, and a configuration cannot request classification until the version named in section 10 is released.

## Context
The engine supports supervised regression with exactly one numerical target. Most of it does not depend on that: ingestion, variable governance, the leakage firewall, derived features (ADR-009), run identity (ADR-005), HITL overrides (ADR-006) and the security rules apply to any supervised tabular problem. Projects that need to predict a class have to fork the engine, which is what principle 1.2.1 exists to prevent.

The parts that do depend on regression are spread over the stages: the target is cast to floating point, partitions are stratified on target quantiles, target encoding assumes a continuous target, the naive reference is a mean, and evaluation is built on residuals. Classification also brings risks that regression does not have:
* a decision threshold tuned on the wrong rows leaks, exactly like a hyperparameter;
* a rare class can be absent from a fold, which makes metrics undefined or silently misleading;
* accuracy looks good on imbalanced data while the model finds no positive case;
* with several targets, one target used as a feature for another is leakage.

Three kinds of classification were requested: binary, multi-class (one target, three or more classes) and multi-target (several target columns predicted in one run).

Alternatives considered:
* **A separate classification engine.** Rejected: it would duplicate the parts that do not depend on the task, and the leakage and security guarantees would drift apart.
* **Inferring the task from the target column.** Rejected: an integer target with few values is ambiguous (`W-ING-007` exists for that reason), and a wrong guess would be silent.

## Decision
1. **The task is declared, never inferred.** `project.task_type` is `regression` (the default), `binary` or `multiclass`. A configuration without the key behaves exactly as before.
2. **One place per task.** Everything that depends on the task (label handling, stratification, ensembles, target encoding, naive reference, prediction columns) sits behind one task interface, `src/ml_cycle/core/domain/task.py`. Evaluation diagnostics and report sections are one module per task, looked up by task name. Metrics need no interface, because a metric name already identifies its formula. The stages call the interface and do not test `task_type` themselves. The interface is introduced first, with regression as its only implementation and no change in results.
3. **Target and classes.**
   * A classification target is a `boolean` or `categorical` variable. A numerical or ordinal target, or a `target_transform`, is a configuration error for a classification task.
   * The class order is the declared `categories`, otherwise the labels observed in the validated dataset in sorted order. It is fixed in `validate`, before partitioning, and stored in the manifest and the bundle.
   * A label outside the declared `categories` is an error, not a missing value: dropping it would change the problem without saying so. Rows with a missing target are dropped and counted, as today (`W-ING-004`).
   * `binary` needs exactly two classes and `multiclass` at least three. A binary `categorical` target must declare its `positive_class`; for a `boolean` target it is `true`.
4. **Partitioning.** The split strategy `stratified` and the CV method `stratified_kfold` stratify on the class. The `stratified_binned` variants stay regression-only and the new ones are classification-only; `random`, `group` and `temporal` work for both. At the end of `validate`, every training fold and the Test partition must contain every class. Otherwise the run stops with an error that names the class and its row count; classes are never merged or dropped automatically.
5. **Models.** The estimator registry gains the tasks each estimator supports. A classifier is registered only if it provides class probabilities. Voting averages probabilities and stacking feeds probabilities to its meta-estimator, with class-stratified inner folds. Target encoding uses the encoder's binary or multi-class mode. The naive reference predicts the class shares of the training rows.
6. **Imbalanced data** is handled by class weights, computed from the training rows of each fold and multiplied with any declared `sample_weight`. Metrics use only the declared `sample_weight`. Class weights distort probabilities, so the training report says when they were used. Synthetic oversampling is out of scope.
7. **Metrics and selection.** Metrics are defined in `specs/ai/evals/classification-metric-definitions.md`. The promotion rule (FR-MOD-05) is unchanged. `primary_metric` stays a required choice; the documentation recommends `pr_auc` for binary and `log_loss` for multi-class tasks, and choosing `accuracy` as primary metric raises a warning.
8. **Decision threshold (binary only).** The threshold is 0.5 unless the configuration fixes another value or asks for tuning. Candidates are ranked at the fixed value. Tuning happens after selection, for the baseline and the champion, on out-of-fold predictions within Train+Val (on the Validation partition when CV is disabled). **Test is never used to choose a threshold.** The threshold is stored in the bundle and applied by `predict`. Multi-class predictions are the class with the highest probability, ties going to the first class in class order.
9. **Outputs.** The target-dependent artifacts differ by task; regression artifacts do not change.
   * `predict` writes the class label in `prediction`, plus one probability column per class.
   * Classification writes its Test predictions with probabilities to an artifact of its own instead of reusing the test-residuals file. Residual diagnostics and the extrapolation check do not apply; the report has a confusion matrix, per-class scores, ROC and precision-recall curves and a calibration curve instead.
   * Bundles and manifests record `task_type`, the classes, the positive class and the threshold. A document without `task_type` is read as regression.
   * Probabilities are reported as the model gives them. Recalibrating them is out of scope.
10. **Versions (ADR-008).** Every step is additive: new optional keys, new enum values and new table rows. Contract 2.7 adds `binary`, 2.8 `multiclass` and 2.9 several targets. Bundle and manifest `schema_version` get a minor bump when their contents grow, so an older engine refuses a classification bundle (`E-PRD-006`) instead of misreading it. Any step that turns out to be breaking stops and comes back to this ADR.
11. **Several targets (multi-target).**
    * Two or more `dependent` variables are allowed for classification tasks only, all with the same `task_type`. Mixing regression and classification targets, and multi-output regression, stay out of scope.
    * Every target gets its own models, selection, champion, threshold and bundle. All targets share the partitions, so their scores describe the same rows. Links between targets are not modelled.
    * **A target is never a feature of another target**, directly or through a derived feature (`E-LEAK-002`), even when it would be known earlier.
    * A row with some targets missing is used only for the targets it has.
    * Stratification uses the combination of labels; rare combinations are pooled into one stratum.
    * `predict` accepts the bundles of several targets from the same training run and writes one predictions file.
12. **Order of delivery.** Binary, then multi-class, then several targets. Each is released on its own, and several targets start only when a project needs them.

Package, repository and specification names keep the word "regression" for now; renaming them is a breaking change for users and belongs in a major version.

## Consequences
* One engine serves both kinds of problem with the same leakage, reproducibility and security guarantees, and existing regression configurations keep their results. The refactoring in section 2 must prove this: `tools/scripts/regression_reference.py` runs the same cases with the engine before and after a change, on the same machine, and compares every result exactly. It is run for every step of this ADR.
* The target analysis in the `eda` stage (diagnostics, correlations, mutual information) is still regression-only. Its classification form must be specified in `specs/data/contracts/` before it moves behind the interface, with contract 2.7.
* The acceptance suite grows by a large fraction. The nightly run will need to be split into parallel jobs.
* Independent models per target are easy to explain and reuse the single-target code, but ignore correlation between targets, and training time grows with the number of targets.
* Stopping when a fold lacks a class makes very small or very imbalanced datasets unusable without fewer folds or more data. This is deliberate: the alternative is scores that mean nothing.
* With group or temporal splits, stratification cannot be guaranteed, so the class check of section 4 is more likely to stop a run.
* Custom metric plugins receive labels today. Metrics that need probabilities require an addition to `specs/data/contracts/custom-metric-plugin.md`, to be specified with contract 2.7.
* New error codes, schema keys, decision-table rows and scenarios are added by the pull request that implements them, not by this ADR.
* To check: `tests/contract/test_classification_metrics.py` keeps the metric document's worked examples equal to scikit-learn; a unit test must show that the threshold does not change when Test labels change.
