@P2 @stage-train
Feature: Model training, tuning and champion promotion
  Baseline and candidates are benchmarked on identical folds; the champion is
  promoted only by the rule in specs/ai/evals/regression-metrics-rubric.md.

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the synthetic regression dataset
    And the configuration key "hyperparameter_tuning.enabled" is set to false

  @FR-MOD-03
  Scenario: The baseline is trained before any candidate
    When the pipeline runs with stage "train"
    Then the training log shows "baseline_ridge" finished before any candidate started

  @FR-MOD-03
  Scenario: All models are scored on identical folds
    When the pipeline runs with stage "train"
    Then the cv metrics contain 5 folds for the baseline and every enabled candidate
    And every model was scored on the same row indices for each fold

  @FR-MOD-03
  Scenario: Disabled candidates are not trained
    Given the configuration key "modeling.candidates[xgboost_reg].enabled" is set to false
    When the pipeline runs with stage "train"
    Then the cv metrics contain no rows for "xgboost_reg"
    And "xgboost_reg" is not ranked for promotion

  @FR-MOD-02
  Scenario: Missing-value indicators are learned from training rows
    Given the column "sensor_temp_c" has missing values in the training rows
    And the column "service_tier" has no missing values in the training rows
    When the pipeline runs with stage "train"
    Then the fitted feature names include "sensor_temp_c__missing"
    And the fitted feature names do not include "service_tier__missing"

  @FR-MOD-02
  Scenario: Target transforms are inverted before scoring
    Given the configuration key "variables[target_yield].target_transform" is set to "log1p"
    When the pipeline runs with stage "all"
    Then the champion estimator is wrapped in a TransformedTargetRegressor
    And all reported predictions are on the original target scale

  @FR-MOD-02
  Scenario: Non-feature variables never enter X
    When the pipeline runs with stage "train"
    Then the fitted feature names contain no column derived from ["record_id", "entity_group_id", "post_inspection_notes"]

  @FR-MOD-04
  Scenario: Tuning runs one seeded study per candidate with a search space
    Given the configuration key "hyperparameter_tuning.enabled" is set to true
    And the configuration key "hyperparameter_tuning.n_trials" is set to 5
    When the pipeline runs with stage "train"
    Then an Optuna study ran for "lightgbm_reg" and "xgboost_reg" only
    And each study used a TPESampler seeded with 42
    And the training report lists the best parameters of each study

  @FR-MOD-04
  Scenario: Tuning stops at the timeout
    Given the configuration key "hyperparameter_tuning.enabled" is set to true
    And the configuration key "hyperparameter_tuning.n_trials" is set to 1000
    And the configuration key "hyperparameter_tuning.timeout_seconds" is set to 1
    When the pipeline runs with stage "train"
    Then the run records notice "I-TRN-001"
    And the best trial found so far is used

  @FR-MOD-03
  Scenario: A failing candidate is excluded, not fatal
    Given the candidate "random_forest" is configured with parameters that make fitting fail
    When the pipeline runs with stage "train"
    Then the exit code is 0
    And the run records warning "W-TRN-001" for "random_forest"
    And the cv metrics show fit_status "failed" for "random_forest"

  @FR-MOD-03
  Scenario: A failing baseline is fatal
    Given the baseline is configured with parameters that make fitting fail
    When the pipeline runs with stage "train"
    Then the pipeline fails with error "E-TRN-001"

  @FR-MOD-05
  Scenario Outline: Champion promotion follows the lift rule
    Given the configuration key "modeling.primary_metric" is set to "<metric>"
    And the configuration key "modeling.min_baseline_lift_pct" is set to 2.0
    And the baseline selection score is <base> and the top candidate selection score is <cand>
    When champion promotion is decided
    Then the lift is <lift>
    And the champion is the <champion>

    Examples:
      | metric | base  | cand  | lift      | champion  |
      | rmse   | 10.00 | 9.70  | 3.00      | candidate |
      | rmse   | 10.00 | 9.80  | 2.00      | candidate |
      | rmse   | 10.00 | 9.90  | 1.00      | baseline  |
      | rmse   | 10.00 | 10.50 | -5.00     | baseline  |
      | r2     | 0.50  | 0.52  | 4.00      | candidate |
      | r2     | 0.50  | 0.505 | 1.00      | baseline  |
      | r2     | -0.20 | -0.19 | 5.00      | candidate |
      | r2     | 0.00  | 0.01  | undefined | candidate |

  @FR-MOD-05
  Scenario: Ties on the primary metric are broken by the tie-breaker, then by order
    Given candidates "lightgbm_reg" and "xgboost_reg" have the same rmse to 6 decimals
    And "xgboost_reg" has the lower mae
    When champion promotion is decided
    Then "xgboost_reg" is the top-ranked candidate

  @FR-MOD-05
  Scenario: Remaining ties go to the candidate declared first
    Given candidates "lightgbm_reg" and "xgboost_reg" have the same rmse and mae to 6 decimals
    When champion promotion is decided
    Then "lightgbm_reg" is the top-ranked candidate

  @FR-MOD-05
  Scenario: Selection never uses the Test partition
    When the pipeline runs with stage "train"
    Then the promotion decision in the run manifest uses CV scores only
    And the test partition file is never opened for reading

  @FR-EVL-02
  Scenario: A failing custom selection metric stops training
    Given the configuration key "modeling.primary_metric" is set to "custom:business_asymmetric_loss"
    And the custom metric raises an exception at compute time
    When the pipeline runs with stage "train"
    Then the pipeline fails with error "E-PLG-004"

  @FR-MOD-06
  Scenario Outline: Persisted bundles depend on save_all_candidates and the decision
    Given the configuration key "modeling.save_all_candidates" is set to <save_all>
    And the champion is the <champion>
    When the pipeline runs with stage "train"
    Then the models_dir contains bundles with roles "<roles>"

    Examples:
      | save_all | champion  | roles                                     |
      | false    | candidate | baseline, champion                        |
      | false    | baseline  | baseline_champion                         |
      | true     | candidate | baseline, champion, candidate             |

  @FR-MOD-05 @FR-RPT-01
  Scenario: The training report documents the governance decision
    When the pipeline runs with stage "train"
    Then the training report states the baseline score, top candidate score, lift and threshold
    And the run manifest promotion block validates against the run manifest schema
    And the training report contains a Leakage Audit Warning block

  @FR-MOD-06
  Scenario: Persisted models are refitted on all Train+Val rows
    When the pipeline runs with stage "train"
    Then every persisted bundle's pipeline was fitted on exactly the Train+Val rows
    And the cv metrics still report the per-fold selection scores

  @FR-MOD-07
  Scenario: The naive reference is always scored
    When the pipeline runs with stage "train"
    Then the cv metrics contain rows with model_role "naive" for every fold
    And the run manifest promotion block records the naive score

  @FR-MOD-07
  Scenario: A champion that does not beat the naive reference is flagged
    Given "target_yield" is replaced by random noise independent of every feature
    When the pipeline runs with stage "train"
    Then the run records warning "W-TRN-003"

  @FR-MOD-05
  Scenario: A promotion within CV noise is flagged but kept
    Given the top candidate beats the baseline by 3% but its fold scores have a standard deviation larger than the difference
    When champion promotion is decided
    Then the champion is the candidate
    And the run records warning "W-TRN-004"

  @FR-MOD-02
  Scenario: Constant training features are dropped and reported
    Given every value of the column "near_event_pressure" is 250
    When the pipeline runs with stage "train"
    Then the fitted feature names do not include "near_event_pressure"
    And the run records warning "W-TRN-005" for "near_event_pressure"

  @FR-MOD-03
  Scenario: Non-finite predictions disqualify a candidate
    Given the candidate "random_forest" produces a NaN prediction on one fold
    When the pipeline runs with stage "train"
    Then the run records warning "W-TRN-001" for "random_forest"

  @FR-MOD-03 @FR-MOD-04
  Scenario: Ensembles reuse the tuned parameters of their base candidates
    Given the configuration key "hyperparameter_tuning.enabled" is set to true
    And the configuration key "hyperparameter_tuning.n_trials" is set to 5
    When the pipeline runs with stage "train"
    Then the "lightgbm_reg" estimator inside "stacked_ensemble" uses the best parameters of the "lightgbm_reg" study

  @FR-CFG-05 @FR-MOD-03
  Scenario Outline: CatBoost and NGBoost train as candidates and inside a stacking ensemble, reproducibly
    Given a candidate "<name>" with estimator "<estimator>" and a search space, added to the base estimators of "stacked_ensemble"
    When the pipeline runs with stage "train" twice
    Then both runs exit with code 0
    And the cv metrics contain 5 folds for the baseline and every enabled candidate
    And "stacked_ensemble" was trained with base estimators ["random_forest", "lightgbm_reg", "xgboost_reg", "<name>"]
    And the cv metrics of both runs are equal to 6 decimal places
    And every fitted estimator with a seed parameter has random_state 42
    And no "catboost_info" directory exists in the working directory

    Examples:
      | name         | estimator         |
      | catboost_reg | CatBoostRegressor |
      | ngboost_reg  | NGBRegressor      |

  @FR-EVL-04
  Scenario: Selection fails when the primary metric is undefined on a fold
    Given the configuration key "modeling.primary_metric" is set to "r2"
    And one CV fold contains a single distinct target value
    When the pipeline runs with stage "train"
    Then the pipeline fails with error "E-TRN-002"
    And the error message names the metric and the fold

  @FR-HITL-01
  Scenario: Without an overrides path the base configuration is used
    Given the pipeline ran with stage "train" and created run "R2"
    Then the manifest of "R2" has no hitl block
    And the training report states that no HITL overrides were applied
