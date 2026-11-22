@P2 @stage-evaluate
Feature: Evaluation, custom metrics and residual diagnostics
  Baseline and champion are evaluated on the isolated Test partition with
  bootstrap confidence intervals and residual forensics. Scenarios run the
  full pipeline so that every precondition is in place before the run starts.
  Contracts: specs/data/contracts/test-residuals-schema.md,
             specs/data/contracts/custom-metric-plugin.md

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    And the synthetic regression dataset
    And the custom metrics module "plugins/custom_metrics.py" defines "asymmetric_underprediction_penalty"

  @FR-EVL-01
  Scenario: Metrics are reported for every partition and both models
    When the pipeline runs with stage "all"
    Then the evaluation report has a metrics table for "baseline" and "champion"
    And the table covers the Train, CV and Test partitions for every builtin and custom metric

  @FR-EVL-01
  Scenario: Bootstrap confidence intervals are seeded and reproducible
    When the pipeline runs with stage "all"
    Then every Test metric has a 95% confidence interval from 1000 resamples
    And the lower bound is not greater than the upper bound
    And re-computing the intervals with the same random_state gives identical bounds

  @FR-EVL-01
  Scenario: Bootstrap can be disabled
    Given the configuration key "evaluation.bootstrap.enabled" is set to false
    When the pipeline runs with stage "all"
    Then the evaluation report shows no confidence intervals

  @FR-EVL-02
  Scenario: Custom metrics receive their configured kwargs
    When the pipeline runs with stage "all"
    Then "business_asymmetric_loss" was called with under_weight 2.5 and over_weight 1.0

  @FR-EVL-02 @SEC-02
  Scenario Outline: Invalid plugins fail in the validate stage
    Given <plugin_problem>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "<code>"

    Examples:
      | plugin_problem                                                                                     | code      |
      | the custom metrics module path is "../outside/custom_metrics.py"                                   | E-SEC-001 |
      | the custom metrics module path is a symlink inside the project pointing outside of it              | E-SEC-001 |
      | the custom metrics module does not exist                                                           | E-PLG-001 |
      | the custom metrics module raises ImportError on import                                             | E-PLG-001 |
      | the function "asymmetric_underprediction_penalty" is not defined in the custom metrics module      | E-PLG-002 |
      | the custom metric function accepts only y_true as a parameter                                      | E-PLG-003 |

  @FR-EVL-02
  Scenario: A failing report-only custom metric degrades to NaN
    Given the custom metric returns NaN at compute time
    And it is not the primary or tie-breaker metric
    When the pipeline runs with stage "all"
    Then the exit code is 0
    And the run records warning "W-PLG-001"
    And "business_asymmetric_loss" is reported as NaN

  @FR-EVL-01
  Scenario: MAPE excludes zero targets
    Given 4 Test rows have target value 0
    When the pipeline runs with stage "all"
    Then mape is computed on the other Test rows
    And the run records warning "W-EVL-001" with count 4

  @FR-EVL-03
  Scenario: Residuals follow their contract
    When the pipeline runs with stage "all"
    Then the file "<run_id>-test-residuals.parquet" conforms to "specs/data/contracts/test-residuals-schema.md"
    And for every row residual equals y_true minus y_pred
    And the file has one row per Test row for each evaluated model role

  @FR-EVL-03
  Scenario: Mandatory diagnostic plots are produced and linked
    When the pipeline runs with stage "all"
    Then the evaluation report links to existing figures for:
      | plot                             |
      | Actual vs. Predicted             |
      | Residuals vs. Predicted          |
      | Residual Distribution & Q-Q Plot |
      | Error Boxplot by Target Decile   |

  @FR-EVL-03
  Scenario: Worst errors are listed with identifiers
    When the pipeline runs with stage "all"
    Then the evaluation report has a worst-errors table with 25 rows
    And the table is sorted by absolute error descending
    And every row shows "record_id" and the 5 most important feature values

  @FR-EVL-03
  Scenario: Explainability follows the configuration
    Given the configuration key "evaluation.residual_diagnostics.compute_permutation_importance" is set to true
    And the configuration key "evaluation.residual_diagnostics.compute_shap" is set to true
    And the champion is the baseline
    When the pipeline runs with stage "all"
    Then the evaluation report contains permutation importances
    And the run records warning "W-EVL-002"

  @SEC-01
  Scenario: Evaluating a tampered bundle is refused
    Given the pipeline ran with stage "train" and created run "R1"
    And the champion bundle bytes were modified after training
    When the pipeline runs with stage "evaluate" and run id "R1"
    Then the pipeline fails with error "E-SEC-002"
    And the bundle is not unpickled

  @FR-ING-02
  Scenario: The evaluation report carries the leakage audit
    When the pipeline runs with stage "all"
    Then the evaluation report contains a Leakage Audit Warning block listing "near_event_pressure"

  @FR-EVL-01 @FR-MOD-06
  Scenario: Train+Val metrics come from the refitted model
    When the pipeline runs with stage "all"
    Then the Train+Val metrics are computed in-sample with the persisted bundles

  @FR-EVL-01
  Scenario: Test degradation is flagged
    Given the champion's Test rmse is 30% worse than its selection rmse
    When the pipeline runs with stage "all"
    Then the run records warning "W-EVL-003"

  @FR-EVL-01
  Scenario: Confidence intervals need enough Test rows
    Given the Test partition has 20 rows
    When the pipeline runs with stage "all"
    Then the evaluation report shows no confidence intervals
    And the run records warning "W-EVL-004"

  @FR-EVL-01
  Scenario: Adjusted R2 is undefined for tiny Test sets
    Given the Test partition has fewer rows than transformed features plus 2
    When the pipeline runs with stage "all"
    Then adjusted_r2 is reported as NaN
    And the run records warning "W-EVL-005"

  @FR-EVL-01
  Scenario: Extrapolation is reported
    When the pipeline runs with stage "all"
    Then the evaluation report states the share of Test predictions outside the training target range
    And the test residuals have an "outside_training_range" column

  @FR-EVL-03
  Scenario: Permutation importance is reported per raw input column
    When the pipeline runs with stage "all"
    Then permutation importances are listed for "region_code" and not for its onehot columns

  @FR-EVL-04
  Scenario Outline: Metrics match the worked example in metric-definitions.md
    Given y_true is [3, 0, 2, 7, 4] and y_pred is [2.5, 0.5, 2, 8, 3] with 2 transformed features and huber_delta 1.0
    And the sample weights are <weights>
    When the metric "<metric>" is computed
    Then the result equals <value> to 6 decimal places

    Examples:
      | weights         | metric             | value     |
      | "none"          | rmse               | 0.707107  |
      | "none"          | median_ae          | 0.500000  |
      | "none"          | r2                 | 0.906716  |
      | "none"          | adjusted_r2        | 0.813433  |
      | "none"          | mape               | 13.988095 |
      | "none"          | smape              | 52.017316 |
      | "none"          | explained_variance | 0.906716  |
      | "none"          | huber              | 0.250000  |
      | [1, 2, 1, 1, 1] | mse                | 0.458333  |
      | [1, 2, 1, 1, 1] | r2                 | 0.922170  |
      | [1, 2, 1, 1, 1] | explained_variance | 0.923349  |
      | [1, 2, 1, 1, 1] | smape              | 76.681097 |
      | [1, 2, 1, 1, 1] | huber              | 0.229167  |
      | [1, 2, 1, 1, 1] | max_error          | 1.000000  |

  @FR-EVL-04
  Scenario: Undefined report-only metrics are NaN with a reason
    Given every value of the column "target_yield" in the test partition is 100
    When the pipeline runs with stage "all"
    Then r2 and explained_variance on Test are reported as NaN
    And the run records warning "W-EVL-006"

  @FR-VER-03
  Scenario: An unreadable bundle version is refused
    Given the pipeline ran with stage "train" and created run "R1"
    And the champion bundle has schema_version "2.0" and the engine reads bundle version "1.x"
    When the pipeline runs with stage "evaluate" and run id "R1"
    Then the pipeline fails with error "E-PRD-006"
