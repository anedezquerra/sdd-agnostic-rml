@P2 @stage-predict
Feature: Batch inference with a persisted bundle
  The predict stage scores every row of a new dataset with a verified bundle
  and writes an audit log.
  Contract: specs/data/contracts/predictions-schema.md

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    And the synthetic regression dataset
    And the pipeline ran with stage "train" and created run "R1"
    And an inference dataset of 200 rows without the target column

  @FR-PRD-03 @FR-PRD-05
  Scenario: Every input row receives one prediction in order
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the exit code is 0
    And the predictions file has 200 rows ordered by row_index
    And the file "<run_id>-predictions.parquet" conforms to "specs/data/contracts/predictions-schema.md"
    And the inference audit reports rows_in 200 and rows_scored 200

  @FR-PRD-05
  Scenario: Predictions match the training pipeline
    Given the inference dataset is the test partition of the training run without the target
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the predictions equal the champion y_pred of the test residuals

  @FR-PRD-02
  Scenario: Inference uses the training-time sentinel rules
    Given the inference dataset column "sensor_temp_c" contains the raw value "-999" in 2 rows
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the inference audit reports 2 missing values for "sensor_temp_c"

  @FR-PRD-02
  Scenario: A target column in the inference data is ignored
    Given the inference dataset contains the column "target_yield"
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the run records warning "W-PRD-002"
    And the predictions do not depend on "target_yield"

  @FR-PRD-02
  Scenario: Missing required columns are fatal
    Given the inference dataset has no column "sensor_temp_c"
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the pipeline fails with error "E-PRD-002"
    And the error message names "sensor_temp_c"

  @FR-PRD-02
  Scenario Outline: Unknown columns follow prediction.unknown_columns
    Given the inference dataset contains the column "post_inspection_notes"
    And the configuration key "prediction.unknown_columns" is set to "<policy>"
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then <outcome>

    Examples:
      | policy | outcome                                       |
      | ignore | the run records warning "W-PRD-001"           |
      | fail   | the pipeline fails with error "E-PRD-003"     |

  @FR-PRD-03
  Scenario Outline: Out-of-range values never drop inference rows
    Given the pipeline ran with stage "train" and created run "R2" with the configuration key "variables[<variable>].out_of_range_action" set to "<action>"
    And the inference dataset has out-of-range values for "<variable>" in 3 rows
    When the pipeline runs with stage "predict" using the champion bundle of run "R2" and the inference dataset
    Then the predictions file has 200 rows
    And those 3 rows have had_out_of_range true
    And the inference audit reports 3 out-of-range values for "<variable>" with action "<applied>"
    And the run records warning "W-PRD-003"

    Examples:
      | variable            | action         | applied        |
      | sensor_temp_c       | coerce_to_nan  | coerce_to_nan  |
      | near_event_pressure | clip_to_bounds | clip_to_bounds |
      | sensor_temp_c       | drop_row       | coerce_to_nan  |

  @FR-PRD-01
  Scenario: A missing bundle or sidecar is fatal
    Given the champion bundle's ".sha256" sidecar is deleted
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the pipeline fails with error "E-PRD-001"

  @SEC-01
  Scenario: A tampered bundle is never unpickled
    Given the champion bundle bytes were modified after training
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the pipeline fails with error "E-SEC-002"
    And the bundle is not unpickled

  @FR-PRD-05 @FR-RUN-02
  Scenario: Inference runs have their own manifest
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then a run manifest with kind "inference" is written
    And it records the bundle path, the bundle SHA-256 and the source run_id
    And the inference audit lists "near_event_pressure" in its leakage audit

  @FR-PRD-04
  Scenario: Drifted features are flagged with their PSI
    Given an inference dataset whose "sensor_temp_c" mean is shifted by 2 training standard deviations
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the run records warning "W-PRD-004" for "sensor_temp_c"
    And the inference audit reports a PSI of at least 0.25 for "sensor_temp_c"
    And the inference audit reports a PSI below 0.25 for "near_event_pressure"

  @FR-PRD-02
  Scenario: Unseen categories are counted, not fatal
    Given an inference dataset whose "region_code" is "R99" in 5 rows
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the exit code is 0
    And the run records warning "W-PRD-005"
    And the inference audit reports 5 unseen categories for "region_code"

  @FR-PRD-04
  Scenario: Extrapolated predictions are reported
    Given the inference dataset has "sensor_temp_c" and "near_event_pressure" at their maximum bounds in 10 rows
    When the pipeline runs with stage "predict" using the baseline bundle of run "R1" and the inference dataset
    Then the run records notice "I-PRD-001"
    And the inference audit reports the share of predictions outside the training target range

  @FR-PRD-03
  Scenario: Non-finite predictions are fatal
    Given the champion bundle returns a NaN prediction for one row
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the pipeline fails with error "E-PRD-004"
    And the error message lists the affected row_index

  @FR-PRD-02
  Scenario: Empty inference input is fatal
    Given an inference dataset with a header and no rows
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the pipeline fails with error "E-PRD-005"

  @FR-PRD-01
  Scenario: Library version differences are reported
    Given the bundle was created with a different scikit-learn minor version than the runtime
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the run records warning "W-PRD-006"
    And the inference audit lists both versions

  @FR-VER-03
  Scenario: Bundles from an incompatible schema version are refused
    Given the champion bundle has schema_version "2.0" and the engine reads bundle version "1.x"
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the pipeline fails with error "E-PRD-006"
    And the bundle pipeline is not used
