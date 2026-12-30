@P2 @stage-train @spec-3.1
Feature: Binary classification
  A configuration that declares a binary task trains and compares classifiers with the same
  partitioning, leakage and promotion rules as regression. The task is never guessed, and a
  dataset that cannot support the task stops in validate.
  Decisions: specs/architecture/adr/010-classification-task-types.md

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config_binary.yaml"
    And the synthetic binary dataset

  @FR-TSK-01 @FR-TSK-04
  Scenario: A binary configuration trains classifiers and records the classes
    When the pipeline runs with stage "train"
    Then the exit code is 0
    And the cv metrics contain 5 folds for the baseline and every enabled candidate
    And the mean "roc_auc" of the champion in the cv metrics is at least 0.8
    And every persisted bundle gives probabilities between 0 and 1
    And every persisted bundle records the classes ["pass", "fail"] with positive class "fail"

  @FR-TSK-01
  Scenario Outline: Settings of another task are rejected
    Given the configuration key "<key>" is set to <value>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-021"

    Examples:
      | key                                          | value                     |
      | project.task_type                            | "regression"              |
      | modeling.primary_metric                      | "rmse"                    |
      | evaluation.builtin_metrics                   | ["r2"]                    |
      | modeling.candidates[forest].estimator        | "RandomForestRegressor"   |
      | partitioning.split_strategy                  | "stratified_binned"       |
      | partitioning.cv_strategy.method              | "stratified_binned_kfold" |
      | variables[inspection_result].positive_class  | "broken"                  |

  @FR-TSK-02
  Scenario: A class has no target transform
    Given the configuration key "variables[inspection_result].target_transform" is set to "log1p"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-012"

  @FR-TSK-02
  Scenario: The positive class must be declared
    Given the configuration key "variables[inspection_result].positive_class" is removed
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-021"

  @FR-TSK-01
  Scenario: Accuracy as primary metric raises a warning
    Given the configuration key "modeling.primary_metric" is set to "accuracy"
    When the pipeline runs with stage "validate"
    Then the run records warning "W-CFG-003"

  @FR-TSK-02
  Scenario: An undeclared label stops the run instead of becoming missing
    Given the column "inspection_result" contains the raw value "rework" in 3 rows
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-ING-014"
    And the error message names "rework"

  @FR-TSK-02
  Scenario: A third class is not a binary problem
    Given the configuration key "variables[inspection_result].categories" is removed
    And the column "inspection_result" contains the raw value "rework" in 30 rows
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-ING-015"

  @FR-TSK-02
  Scenario: Rows without a label are dropped and counted
    Given the column "inspection_result" is missing in 5 rows
    When the pipeline runs with stage "validate"
    Then the run records warning "W-ING-004" with count 5

  @FR-TSK-03
  Scenario: Every partition and fold keeps the class shares
    When the pipeline runs with stage "validate"
    Then the share of "fail" rows in the test partition and in every CV fold is within 2 percentage points of the full dataset

  @FR-TSK-03
  Scenario Outline: A class missing from Test or from training rows stops the run
    Given only 1 row has the "inspection_result" label "fail"
    And the split strategy is "<split>" and the CV method is "<method>" with 5 splits
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-PRT-002"
    And the error message names "fail"

    Examples:
      | split      | method            |
      | stratified | stratified_kfold  |
      | random     | kfold             |
      | temporal   | time_series_split |

  @FR-TSK-04
  Scenario: Balanced class weights find more positive rows and are reported
    Given the configuration key "modeling.class_weight" is set to "balanced"
    When the pipeline runs with stage "train"
    Then the mean "recall" of "baseline_logistic" in the cv metrics is at least 0.7
    And the training report says that class weights shift the probabilities
