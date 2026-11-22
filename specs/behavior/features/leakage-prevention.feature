@P1 @leakage @acceptance-9.2.2
Feature: Temporal Leakage Prevention
  Variables acquired after (or near) the target event must not reach the
  feature matrix X unless explicitly authorized.
  Policy: specs/data/governance/temporal-leakage-policy.md

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    And the synthetic regression dataset

  @FR-ING-02
  Scenario: Blocking after_target variables from training
    Given the dataset contains the column "inspection_score" equal to "sensor_temp_c"
    And the configuration declares a variable "inspection_score" of type "numerical" with dependency "independent" and acquisition_time "after_target"
    When the pipeline runs with stage "train"
    Then the variable "inspection_score" is excluded from X
    And the run records notice "I-LEAK-001" for "inspection_score"
    And the exclusion is listed in the Leakage Audit Warning of the training report

  @FR-ING-02
  Scenario: A perfectly correlated after_target feature never inflates R2
    Given the dataset contains the column "leaky_copy" equal to "target_yield"
    And the configuration declares a variable "leaky_copy" of type "numerical" with dependency "independent" and acquisition_time "after_target"
    And a control run on the same dataset without the column "leaky_copy"
    When the pipeline runs with stage "all" for both runs
    Then the variable "leaky_copy" is not in the bundle input_schema
    And the champion Test metrics of both runs are equal to 6 decimal places
    And the champion Test r2 is below 0.99

  Scenario: Stripped after_target variables remain available to EDA
    When the pipeline runs with stage "eda"
    Then the EDA summary row for "post_inspection_notes" has "leakage_flag" "after_target_stripped"

  @FR-ING-02
  Scenario: Requiring explicit opt-in for near_target variables
    Given the configuration key "variables[near_event_pressure].allow_near_target_in_training" is set to false
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-LEAK-001"
    And the exit code is 1
    And no validated snapshot is written

  @FR-ING-02 @SEC-06
  Scenario: The invalid leakage fixture fails on the leakage rule, not the schema
    Given the configuration "tests/fixtures/invalid/bad_leakage_config.yaml"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-LEAK-001"
    And the run records no error "E-CFG-002"

  @FR-ING-02
  Scenario: Opted-in near_target variables are included and audited in every report
    When the pipeline runs with stage "all"
    Then the variable "near_event_pressure" is in the bundle input_schema
    And the run records warning "W-LEAK-001" for "near_event_pressure"
    And the Leakage Audit Warning of every report lists "near_event_pressure"

  @FR-ING-02
  Scenario: near_target metadata needs no opt-in
    Given the configuration key "variables[near_event_pressure].dependency" is set to "metadata"
    And the configuration key "variables[near_event_pressure].allow_near_target_in_training" is set to false
    When the pipeline runs with stage "train"
    Then the exit code is 0
    And the variable "near_event_pressure" is excluded from X

  @FR-HITL-02
  Scenario: HITL overrides cannot relax leakage governance
    Given the HITL overrides "tests/fixtures/invalid/hitl_overrides_forbidden_key.yaml"
    When the pipeline runs with stage "train"
    Then the pipeline fails with error "E-HITL-002"

  @FR-ING-02
  Scenario: EDA does not see the Test partition by default
    When the pipeline runs with stage "eda"
    Then the EDA summary n_rows equals the number of Train+Val rows
    And the test partition file is never opened for reading

  Scenario: Including Test rows in EDA is audited
    Given the configuration key "analytic_eda.include_test_rows" is set to true
    When the pipeline runs with stage "eda"
    Then the EDA summary n_rows equals the number of validated rows
    And the run records warning "W-LEAK-002"
    And the Leakage Audit Warning of the EDA report mentions the Test rows
