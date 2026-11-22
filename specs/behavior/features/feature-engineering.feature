@P2 @feature-engineering
Feature: Feature engineering with derived features and plugins
  Projects add features through configuration and their own plugin module, never
  by editing the engine. Derived features are computed inside the model pipeline,
  learn only from training rows and inherit the leakage rules of their inputs.
  Operations: specs/behavior/matrices/derived-feature-operations.csv
  Plugins: specs/data/contracts/feature-plugin.md

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    And the synthetic regression dataset

  @FR-FE-01 @FR-FE-02
  Scenario: The reference derived features are computed and used
    When the pipeline runs with stage "train"
    Then the fitted feature names include ["temp_x_pressure", "temp_squared", "temp_bin", "temp_by_region", "temp_vs_tier__deviation"]
    And the bundle input_schema lists only declared raw columns

  @FR-FE-01 @FR-FE-02
  Scenario Outline: Stateless operations follow their definitions
    Given a derived feature "f" with operation "<operation>" on inputs <inputs>
    And the configuration key "feature_engineering.derived_features[f].allow_near_target_in_training" is set to true
    And a row where <values>
    When the pipeline runs with stage "train"
    Then the value of "f" for that row before imputation is <result>

    Examples:
      | operation  | inputs                                    | values                                                  | result  |
      | product    | ["sensor_temp_c", "near_event_pressure"]  | "sensor_temp_c" is 2 and "near_event_pressure" is 3     | 6       |
      | difference | ["sensor_temp_c", "near_event_pressure"]  | "sensor_temp_c" is 2 and "near_event_pressure" is 3     | -1      |
      | ratio      | ["sensor_temp_c", "near_event_pressure"]  | "sensor_temp_c" is 2 and "near_event_pressure" is 0     | missing |
      | log1p      | ["sensor_temp_c"]                         | "sensor_temp_c" is -1                                   | missing |
      | square     | ["sensor_temp_c"]                         | "sensor_temp_c" is -3                                   | 9       |

  @FR-FE-02
  Scenario: Invalid derived values are counted
    Given a derived feature "f" with operation "ratio" on inputs ["sensor_temp_c", "near_event_pressure"]
    And the configuration key "feature_engineering.derived_features[f].allow_near_target_in_training" is set to true
    And the column "near_event_pressure" contains the raw value 0 in 4 Train+Val rows
    When the pipeline runs with stage "train"
    Then the run records warning "W-FE-001" with count 4 for "f"

  @FR-FE-02
  Scenario Outline: Stateful operations learn from training rows only
    Given the validation and test partitions contain extreme values for "sensor_temp_c"
    And CV is disabled
    When the pipeline runs with stage "train"
    Then the fitted <state> of "<feature>" equals the value computed on the train partition only

    Examples:
      | feature        | state                   |
      | temp_bin       | bin edges               |
      | temp_by_region | group means             |
      | temp_vs_tier   | plugin group means      |

  @FR-FE-02
  Scenario: Under CV, stateful features are refitted inside every fold
    Given the CV method is "stratified_binned_kfold" with 5 splits
    When the pipeline runs with stage "train"
    Then for every fold the fitted bin edges of "temp_bin" equal those computed on that fold's training rows

  @FR-FE-02
  Scenario: Unseen groups fall back to the overall training mean
    Given the pipeline ran with stage "train" and created run "R1"
    And an inference dataset whose "region_code" is "R99" in 3 rows
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then "temp_by_region" for those rows equals the overall training mean of "sensor_temp_c"

  @FR-FE-03 @FR-ING-02
  Scenario Outline: Derived features inherit leakage rules
    Given a derived feature "f" with operation "<operation>" on inputs <inputs>
    When the pipeline runs with stage "validate"
    Then <outcome>

    Examples:
      | operation  | inputs                                        | outcome                                                     |
      | product    | ["sensor_temp_c", "target_yield"]             | the pipeline fails with error "E-LEAK-002"                  |
      | square     | ["target_yield"]                              | the pipeline fails with error "E-LEAK-002"                  |
      | square     | ["near_event_pressure"]                       | the pipeline fails with error "E-LEAK-001"                  |

  @FR-FE-03
  Scenario: Leakage is inherited through chains of derived features
    Given the dataset contains the column "inspection_score" equal to "sensor_temp_c"
    And the configuration declares a variable "inspection_score" of type "numerical" with dependency "metadata" and acquisition_time "after_target"
    And a derived feature "a" with operation "square" on inputs ["inspection_score"]
    And a derived feature "b" with operation "abs" on inputs ["a"]
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-LEAK-002"
    And the error message names "a" and "b"

  @FR-FE-03 @FR-ING-02
  Scenario: An opted-in near_target derived feature is audited
    When the pipeline runs with stage "all"
    Then the run records warning "W-LEAK-001" for "temp_x_pressure"
    And the Leakage Audit Warning of every report lists "temp_x_pressure"

  @FR-FE-01 @FR-MOD-02 @FR-MOD-03 @FR-VIS-01
  Scenario Outline: Derived feature declarations are validated
    Given <declaration>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "<code>"

    Examples:
      | declaration                                                                                     | code      |
      | a derived feature "f" with operation "ratio" on inputs ["sensor_temp_c"]                        | E-CFG-019 |
      | a derived feature "f" with operation "log1p" on inputs ["region_code"]                          | E-CFG-019 |
      | a derived feature "f" with operation "bin" on inputs ["sensor_temp_c"] and params {n_bins: 1}  | E-CFG-019 |
      | a derived feature "f" with operation "square" on inputs ["not_declared"]                        | E-CFG-007 |
      | a derived feature "f" with operation "abs" on inputs ["g"] declared before derived feature "g"  | E-CFG-020 |
      | a derived feature "sensor_temp_c" with operation "square" on inputs ["sensor_temp_c"]          | E-CFG-007 |

  @FR-FE-04
  Scenario: Plugins see training rows in fit and never the target in transform
    When the pipeline runs with stage "train"
    Then every call to "GroupDeviation.fit" received only training rows and y None
    And no call to "GroupDeviation.transform" received a target column

  @FR-FE-04
  Scenario: Target-aware plugins receive the training target in fit only
    Given the configuration key "feature_engineering.derived_features[temp_vs_tier].uses_target" is set to true
    When the pipeline runs with stage "train"
    Then every call to "GroupDeviation.fit" received the target of exactly its training rows

  @FR-FE-04 @SEC-02 @SEC-10
  Scenario Outline: Plugin problems found in validate
    Given <problem>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "<code>"

    Examples:
      | problem                                                                         | code      |
      | the configuration key "feature_engineering.plugins_module" is removed           | E-PLG-005 |
      | the feature plugin module raises ImportError on import                          | E-PLG-005 |
      | the configuration key "feature_engineering.plugins_module" is set to "../x.py"  | E-SEC-001 |
      | the configuration key "feature_engineering.derived_features[temp_vs_tier].plugin_class" is set to "Missing" | E-PLG-006 |
      | the configuration key "feature_engineering.derived_features[temp_vs_tier].params" is set to {unknown_param: 1} | E-PLG-007 |
      | the feature plugin module imports "requests"                                    | E-PLG-007 |

  @FR-FE-04
  Scenario Outline: Plugin contract violations found in train
    Given the "GroupDeviation" plugin <misbehavior>
    When the pipeline runs with stage "train"
    Then the pipeline fails with error "<code>"

    Examples:
      | misbehavior                                     | code     |
      | returns two columns while one output is declared | E-FE-001 |
      | returns one row fewer than it received          | E-FE-001 |
      | returns text for a numerical output             | E-FE-001 |
      | adds random noise in transform                  | E-FE-002 |
      | stores an open file handle when fitted          | E-FE-003 |

  @FR-FE-06
  Scenario: Bundles carry their plugin code
    Given the pipeline ran with stage "train" and created run "R1"
    And the feature plugin module is deleted from the project
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the exit code is 0
    And the bundle's plugins entry has the SHA-256 recorded in the run manifest

  @FR-FE-05
  Scenario: Derived features appear in EDA, reports, HITL and drift checks
    Given the HITL overrides set "variables[temp_squared].exclude_from_training" to true
    When the pipeline runs with stage "all"
    Then the EDA summary has a row for "temp_by_region"
    And the training report Preprocessing section lists every derived feature with its operation and inputs
    And "temp_squared" is excluded from X
    And the champion bundle input_schema has no entry for "temp_by_region"
    And the champion bundle has a training profile for "temp_by_region"

  @FR-FE-02
  Scenario: Derived features are deterministic
    When the pipeline runs with stage "train" twice
    Then the derived feature values of both runs are identical
