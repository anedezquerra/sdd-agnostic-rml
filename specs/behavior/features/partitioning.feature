@P1 @stage-train @acceptance-9.2.3
Feature: Isolated, leakage-safe partitioning
  Train, Validation and Test partitions never share rows, the Test partition is
  not read before the evaluate stage, and every learned preprocessing quantity
  is fitted on training rows only.
  Compatibility rules: specs/behavior/matrices/split-cv-compatibility.csv

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    And the synthetic regression dataset with 1000 rows and 50 groups in "entity_group_id"

  @FR-MOD-01
  Scenario Outline: Partitions are disjoint and complete for every split strategy
    Given the split strategy is "<split>" and CV is disabled
    When the pipeline runs with stage "train"
    Then the train, validation and test partitions share no "record_id"
    And the union of the partitions equals the validated snapshot
    And the test partition holds 20% of the <unit> within 1 <unit_singular>
    And the validation partition holds 20% of the remaining <unit> within 1 <unit_singular>

    Examples:
      | split             | unit   | unit_singular |
      | random            | rows   | row           |
      | stratified_binned | rows   | row           |
      | group             | groups | group         |
      | temporal          | rows   | row           |

  @FR-MOD-01
  Scenario: Group split keeps every group in a single partition
    Given the split strategy is "group" and CV is disabled
    When the pipeline runs with stage "train"
    Then no "entity_group_id" value appears in more than one partition

  @FR-MOD-01
  Scenario: Temporal split never trains on the future
    Given the split strategy is "temporal" and the CV method is "time_series_split"
    When the pipeline runs with stage "train"
    Then every "event_timestamp" in the train partition is earlier than every "event_timestamp" in the test partition
    And rows sharing an "event_timestamp" are in the same partition

  @FR-MOD-01
  Scenario: Stratified binned split preserves the target distribution
    Given the split strategy is "stratified_binned" and CV is disabled
    When the pipeline runs with stage "train"
    Then the share of each target decile in the test partition is within 2 percentage points of the full dataset

  @FR-MOD-01
  Scenario: With CV enabled, folds replace the validation partition
    Given the CV method is "stratified_binned_kfold" with 5 splits
    And the configuration key "partitioning.validation_size" is set to 0.2
    When the pipeline runs with stage "train"
    Then no validation partition file is written
    And the train partition has a "_cv_fold" column with values 0 to 4
    And the run records warning "W-PRT-002"

  @FR-MOD-01
  Scenario: Group k-fold keeps every group in a single fold
    Given the split strategy is "group" and the CV method is "group_kfold" with 5 splits
    When the pipeline runs with stage "train"
    Then no "entity_group_id" value appears in more than one "_cv_fold"

  @FR-MOD-01
  Scenario: The Test partition is not read before evaluation
    When the pipeline runs with stage "train"
    Then the test partition file is written but never opened for reading

  @FR-MOD-02
  Scenario Outline: Preprocessing is fitted on training rows only
    Given CV is disabled
    And the validation and test partitions contain extreme values for "sensor_temp_c"
    When the pipeline runs with stage "train"
    Then the fitted <component> parameter for "<variable>" equals "<statistic>" computed on the train partition only

    Examples:
      | component | variable      | statistic                      |
      | imputer   | sensor_temp_c | the median                     |
      | scaler    | sensor_temp_c | the median and IQR             |
      | encoder   | region_code   | the categories present         |

  @FR-MOD-02
  Scenario: Under CV, preprocessing is refitted inside every fold
    Given the CV method is "stratified_binned_kfold" with 5 splits
    When the pipeline runs with stage "train"
    Then for every fold the fitted imputer median equals the median of that fold's training rows

  @FR-MOD-01
  Scenario: Too few rows for the requested folds fails clearly
    Given the synthetic regression dataset with 8 rows
    And the CV method is "kfold" with 10 splits
    When the pipeline runs with stage "train"
    Then the pipeline fails with error "E-PRT-001"

  @FR-MOD-01
  Scenario: Partition files follow the naming contract
    When the pipeline runs with stage "train"
    Then the file "<run_id>-train.parquet" exists in temp_parquet_dir
    And the file "<run_id>-test.parquet" exists in temp_parquet_dir
    And both are Parquet files with Snappy compression

  @FR-MOD-01
  Scenario: Partition assignment is reproducible and seed-dependent
    When the pipeline runs with stage "train" twice with random_state 42
    And the pipeline runs with stage "train" once with random_state 7
    Then both runs with random_state 42 have identical partition assignments
    And the run with random_state 7 has different partition assignments

  @FR-MOD-01
  Scenario: Partitions are created by the validate stage
    When the pipeline runs with stage "validate"
    Then the file "<run_id>-train.parquet" exists in temp_parquet_dir
    And the file "<run_id>-test.parquet" exists in temp_parquet_dir
    And the run manifest lists them under stage "validate"

  @FR-MOD-01
  Scenario: Stratification falls back to random when bins cannot be formed
    Given 98% of the column "target_yield" values are 100
    And the split strategy is "stratified_binned" and CV is disabled
    When the pipeline runs with stage "validate"
    Then the run records warning "W-PRT-004"
    And the split was made at random

  @FR-MOD-01
  Scenario: Small datasets keep a stratified split
    Given the synthetic regression dataset with 80 rows
    And the split strategy is "stratified_binned" and CV is disabled
    When the pipeline runs with stage "validate"
    Then the run records no warning "W-PRT-004"

  @FR-MOD-01
  Scenario: Declared but unused groups are flagged
    Given the split strategy is "random" and the CV method is "kfold" with 5 splits
    When the pipeline runs with stage "validate"
    Then the run records warning "W-PRT-003"

  @FR-RUN-02
  Scenario: Tampered partitions are detected before use
    Given the pipeline ran with stage "validate" and created run "R1"
    And the train partition of "R1" was modified
    When the pipeline runs with stage "train" and run id "R1"
    Then the pipeline fails with error "E-RUN-006"

  @FR-MOD-01
  Scenario: Group k-fold after a random split is allowed with a warning
    Given the split strategy is "random" and the CV method is "group_kfold" with 5 splits
    When the pipeline runs with stage "validate"
    Then the exit code is 0
    And the run records warning "W-PRT-001"
