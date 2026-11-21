@P2 @hitl
Feature: Human-in-the-loop overrides
  A reviewer adjusts allow-listed training choices after EDA, in a separate
  overrides file that is audited and frozen into the bundle (ADR-006).
  The overrides path is part of the base configuration from the start of the
  run; only the file's content is written after EDA.
  Schema: specs/data/schemas/hitl_overrides.schema.json

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "paths.hitl_overrides" is set to "hitl_overrides.yaml"
    And the synthetic regression dataset
    And the pipeline ran with stage "eda" and created run "R1"

  @FR-HITL-01
  Scenario: Overrides written after EDA are applied at training
    Given the HITL overrides "tests/fixtures/valid/hitl_overrides.yaml" are written after the eda stage finished
    When the pipeline runs with stage "train" and run id "R1"
    Then the fitted imputer for "sensor_temp_c" is a KNN imputer
    And "region_code" is excluded from X
    And the fitted pipeline contains a winsorizer
    And the cv metrics contain no rows for "xgboost_reg"
    And no Optuna study ran

  @FR-HITL-03
  Scenario: Applied overrides are audited
    Given the HITL overrides "tests/fixtures/valid/hitl_overrides.yaml"
    When the pipeline runs with stage "train" and run id "R1"
    Then the training report has an HITL Overrides table with 5 rows
    And the row for "variables[sensor_temp_c].imputation" shows before "median" and after "knn"
    And the manifest of "R1" records the overrides SHA-256 and the same 5 changes

  @FR-HITL-02
  Scenario Outline: Keys outside the allow-list are rejected
    Given the HITL overrides set "<key>" to <value>
    When the pipeline runs with stage "train" and run id "R1"
    Then the pipeline fails with error "E-HITL-002"
    And the error message names "<key>"

    Examples:
      | key                                                          | value                |
      | variables[near_event_pressure].acquisition_time              | "long_before_target" |
      | variables[near_event_pressure].allow_near_target_in_training | true                 |
      | variables[post_inspection_notes].dependency                  | "independent"        |
      | variables[sensor_temp_c].type                                | "categorical"        |
      | partitioning.test_size                                       | 0.1                  |
      | project.random_state                                         | 7                    |
      | modeling.min_baseline_lift_pct                               | 0.0                  |

  @FR-HITL-03
  Scenario Outline: Unknown names are rejected
    Given the HITL overrides set "<key>" to <value>
    When the pipeline runs with stage "train" and run id "R1"
    Then the pipeline fails with error "E-HITL-003"

    Examples:
      | key                                        | value    |
      | variables[not_a_variable].scaler           | "minmax" |
      | modeling.candidates[not_a_model].enabled   | false    |

  @FR-HITL-03
  Scenario: A missing overrides file is fatal
    When the pipeline runs with stage "train" and run id "R1"
    Then the pipeline fails with error "E-HITL-001"

  @FR-HITL-03
  Scenario: The merged configuration is re-validated
    Given the HITL overrides set "variables[region_code].imputation" to "constant"
    When the pipeline runs with stage "train" and run id "R1"
    Then the exit code is 0

  @FR-HITL-02 @FR-MOD-03
  Scenario: Disabled candidates remain usable inside ensembles
    Given the HITL overrides set "modeling.candidates[lightgbm_reg].enabled" to false
    When the pipeline runs with stage "train" and run id "R1"
    Then the cv metrics contain no rows for "lightgbm_reg"
    And "stacked_ensemble" was trained with base estimators ["random_forest", "lightgbm_reg", "xgboost_reg"]

  @FR-HITL-02 @FR-MOD-05
  Scenario: Disabling every candidate leaves the baseline as champion
    Given the HITL overrides disable every candidate
    When the pipeline runs with stage "train" and run id "R1"
    Then the exit code is 0
    And the champion is the baseline with role "baseline_champion"

  @FR-HITL-03 @FR-ING-02
  Scenario: Overrides that leave no feature are rejected after merging
    Given the HITL overrides exclude every feature from training
    When the pipeline runs with stage "train" and run id "R1"
    Then the pipeline fails with error "E-CFG-014"
