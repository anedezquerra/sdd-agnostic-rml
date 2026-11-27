@P1 @stage-validate @spec-2.5 @acceptance-9.2.1
Feature: Configuration validation
  The validate stage rejects an invalid configuration before any data is read,
  reports every violation at once with its YAML key path, and uses the stable
  error codes in specs/behavior/matrices/error-policy.csv.

  Key paths use dots; list entries are selected by name, e.g.
  "variables[sensor_temp_c].scaler" or "modeling.candidates[random_forest].name".

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the synthetic regression dataset

  @FR-CFG-04 @FR-CFG-05
  Scenario: The reference configuration passes validation
    When the pipeline runs with stage "validate"
    Then the exit code is 0
    And the run manifest records stage "validate" as "completed"

  @FR-CFG-02 @SEC-03
  Scenario: Malformed YAML fails fast
    Given the configuration file contains invalid YAML syntax
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-001"
    And the exit code is 1
    And no file is written outside logs_dir

  @FR-CFG-02 @SEC-03
  Scenario: Python-specific YAML tags are rejected
    Given the configuration file contains the tag "!!python/object/apply:os.system"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-001"
    And no code from the configuration is executed

  @SEC-06
  Scenario Outline: Structural violations name the offending key
    Given the configuration key "<key>" is set to <value>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-002"
    And the error message names "<key>"

    Examples:
      | key                                                       | value             |
      | visual_eda.layout.dpi                                     | -300              |
      | partitioning.test_size                                    | 1.5               |
      | partitioning.split_strategy                               | "shuffle"         |
      | project.random_state                                      | "forty-two"       |
      | variables[sensor_temp_c].type                             | "float"           |
      | analytic_eda.outlier_detection.methods.modified_z_score.weight | -0.1         |
      | modeling.candidates[random_forest].name                   | "../evil"         |
      | paths.input_data                                          | "https://x/y.csv" |

  @SEC-06
  Scenario Outline: Missing required keys are reported
    Given the configuration key "<key>" is removed
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-002"
    And the error message names "<key>"

    Examples:
      | key                               |
      | project                           |
      | paths.input_data                  |
      | modeling.baseline                 |
      | variables[service_tier].categories |
      | variables[region_code].fill_value |

  @SEC-06
  Scenario: Misspelled keys are rejected instead of silently ignored
    Given the configuration key "modeling.primary_metrc" is set to "rmse"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-002"

  Scenario: All violations are reported in a single run
    Given the configuration key "visual_eda.layout.dpi" is set to -300
    And the configuration key "partitioning.test_size" is set to 1.5
    When the pipeline runs with stage "validate"
    Then the error output lists 2 violations

  @FR-EDA-02
  Scenario: Enabled outlier weights must sum to 1.0
    Given the configuration key "analytic_eda.outlier_detection.methods.tail_percentile.weight" is set to 0.30
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-005"
    And the error message reports the actual sum 0.95

  Scenario: Disabled outlier methods are excluded from the weight sum
    Given the configuration key "analytic_eda.outlier_detection.methods.tail_percentile.enabled" is set to false
    And the configuration key "analytic_eda.outlier_detection.methods.tail_percentile.weight" is set to 0.35
    And the configuration key "analytic_eda.outlier_detection.methods.modified_z_score.weight" is set to 0.60
    And the configuration key "analytic_eda.outlier_detection.methods.mean_std_z_score.weight" is set to 0.40
    When the pipeline runs with stage "validate"
    Then the exit code is 0

  @FR-EDA-01 @FR-ING-03 @FR-MOD-04
  Scenario Outline: Inconsistent thresholds are rejected
    Given the configuration key "<key>" is set to <value>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-006"

    Examples:
      | key                                       | value |
      | analytic_eda.missingness.keep_max_pct     | 50.0  |
      | variables[sensor_temp_c].min_value        | 200.0 |

  Scenario Outline: Exactly one dependent variable is required
    Given the configuration declares <count> variables with dependency "dependent"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-003"

    Examples:
      | count |
      | 0     |
      | 2     |

  Scenario: Duplicate variable names are rejected
    Given the configuration declares the variable "sensor_temp_c" twice
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-004"

  @FR-MOD-02 @FR-MOD-03 @FR-VIS-01
  Scenario Outline: References must point to declared variables and candidates
    Given the configuration key "<key>" is set to <value>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-007"
    And the error message names "<named>"

    Examples:
      | key                                                       | value                                          | named             |
      | visual_eda.combinations.bivariate[0].x                    | "undeclared_column"                            | undeclared_column |
      | partitioning.group_column                                 | "undeclared_column"                            | undeclared_column |
      | modeling.candidates[stacked_ensemble].base_estimators[0]  | "undeclared_model"                             | undeclared_model  |
      | hyperparameter_tuning.search_spaces.undeclared_model      | {alpha: {type: "float", low: 0.1, high: 1.0}}  | undeclared_model  |

  @FR-MOD-01
  Scenario Outline: Incompatible split and CV strategies are rejected
    Given the split strategy is "<split>" and the CV method is "<cv>"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-008"

    Examples:
      | split    | cv                      |
      | group    | kfold                   |
      | temporal | stratified_binned_kfold |
      | random   | time_series_split       |

  @FR-EVL-02
  Scenario: A selection metric must reference a declared custom metric
    Given the configuration key "modeling.primary_metric" is set to "custom:not_declared"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-009"

  @FR-CFG-05 @SEC-07
  Scenario: Estimators resolve only through the allow-listed registry
    Given the configuration key "modeling.candidates[random_forest].estimator" is set to "system"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-011"
    And the error message lists the supported estimators

  @FR-CFG-02 @SEC-03
  Scenario: Duplicate YAML keys are rejected instead of silently overwritten
    Given the configuration file contains the key "test_size" twice under "partitioning"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-001"

  @FR-CFG-03
  Scenario Outline: Unsupported configuration versions are rejected
    Given the configuration key "project.config_version" is set to "<version>"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-015"
    And the error message names "2.6"

    Examples:
      | version |
      | 3.0     |
      | 2.9     |
      | 1.0     |

  @FR-CFG-03 @FR-VER-01
  Scenario: Older minor contract versions are accepted
    Given the configuration key "project.config_version" is set to "2.0"
    When the pipeline runs with stage "validate"
    Then the run records no error "E-CFG-015"

  @FR-CFG-04
  Scenario Outline: Options a variable type does not support are rejected
    Given the configuration key "<key>" is set to <value>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-012"
    And the error message names the variable and the option

    Examples:
      | key                                         | value         |
      | variables[region_code].scaler               | "standard"    |
      | variables[sensor_temp_c].encoding           | "onehot"      |
      | variables[post_inspection_notes].dependency | "independent" |
      | variables[record_id].dependency             | "independent" |
      | variables[service_tier].imputation          | "median"      |

  @FR-CFG-04
  Scenario: Omitted options take the documented defaults
    Given the configuration key "variables[sensor_temp_c].imputation" is removed
    And the column "sensor_temp_c" has missing values in the training rows
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    When the pipeline runs with stage "train"
    Then the fitted imputer for "sensor_temp_c" uses the median

  @FR-CFG-05
  Scenario Outline: Estimator parameters must exist
    Given the configuration key "<key>" is set to <value>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-013"

    Examples:
      | key                                                        | value                          |
      | modeling.candidates[random_forest].params.n_estimatorz     | 100                            |
      | hyperparameter_tuning.search_spaces.lightgbm_reg.depth_max | {type: "int", low: 2, high: 8} |

  @FR-EDA-01 @FR-ING-03 @FR-MOD-04
  Scenario Outline: Invalid search spaces are rejected
    Given the configuration key "<key>" is set to <value>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-006"

    Examples:
      | key                                                            | value                                                    |
      | hyperparameter_tuning.search_spaces.lightgbm_reg.learning_rate | {type: "float", low: 0.0, high: 0.2, log: true}          |
      | hyperparameter_tuning.search_spaces.lightgbm_reg.num_leaves    | {type: "int", low: 127, high: 15}                        |
      | hyperparameter_tuning.search_spaces.xgboost_reg.n_estimators   | {type: "int", low: 100, high: 1000, step: 50, log: true} |

  @FR-HITL-03 @FR-ING-02
  Scenario: At least one feature must remain
    Given every independent variable is declared with dependency "metadata"
    And the configuration key "feature_engineering" is removed
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-014"

  @FR-CFG-04
  Scenario: At most one sample weight variable
    Given the configuration declares two variables of type "sample_weight"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-016"

  @FR-MOD-02 @FR-MOD-03 @FR-VIS-01
  Scenario: Generated feature names must not collide with declared variables
    Given the dataset contains the column "event_timestamp__year" equal to "sensor_temp_c"
    And the configuration declares a variable "event_timestamp__year" of type "numerical" with dependency "independent"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-007"

  @FR-CFG-04
  Scenario: A tie-breaker equal to the primary metric is flagged
    Given the configuration key "modeling.tie_breaker_metric" is set to "rmse"
    When the pipeline runs with stage "validate"
    Then the exit code is 0
    And the run records warning "W-CFG-001"

  @FR-CFG-01
  Scenario: Relative paths resolve against the configuration file directory
    Given the working directory is different from the configuration file directory
    When the pipeline runs with stage "validate"
    Then the exit code is 0
    And every artifact is written under the configuration file directory

  @FR-CFG-01
  Scenario: Unwritable output directories fail before any work
    Given the directory configured as "paths.models_dir" is read-only
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-IO-001"
    And the error message names "paths.models_dir"

  @FR-CFG-05
  Scenario: The seed is always taken from project.random_state
    Given the configuration key "modeling.candidates[random_forest].params.random_state" is set to 7
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-017"

  @FR-CFG-05
  Scenario Outline: Estimators must be used in roles and settings the registry allows
    Given <setup>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-018"

    Examples:
      | setup                                                                                                  |
      | the configuration key "modeling.candidates[stacked_ensemble].meta_estimator.estimator" is set to "LGBMRegressor" |
      | a candidate "knn" with estimator "KNeighborsRegressor" and a declared variable of type "sample_weight" |

  @FR-CFG-05
  Scenario: Registry determinism settings are applied
    Given the configuration key "hyperparameter_tuning.enabled" is set to false
    When the pipeline runs with stage "train"
    Then the fitted "lightgbm_reg" estimator has deterministic=True and force_row_wise=True
    And every fitted estimator with a seed parameter has random_state 42

  @FR-VER-02
  Scenario: Deprecated keys keep working with a warning
    Given the configuration uses a key that the current contract marks as deprecated
    When the pipeline runs with stage "validate"
    Then the exit code is 0
    And the run records warning "W-CFG-002"
    And the warning message names the replacement key
