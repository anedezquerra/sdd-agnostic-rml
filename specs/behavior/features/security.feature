@P2 @security
Feature: Security requirements
  One scenario group per requirement in
  specs/security/threat-models/model-bundle-and-plugin-loading.md.

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    And the synthetic regression dataset

  @SEC-01
  Scenario: SEC-01 tampered bundles are never unpickled
    Given the pipeline ran with stage "train" and created run "R1"
    And the champion bundle bytes were modified after training
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the pipeline fails with error "E-SEC-002"
    And the bundle is not unpickled

  @SEC-02
  Scenario Outline: SEC-02 plugins must live inside the project root
    Given the custom metrics module path is <path>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-SEC-001"
    And the module is not imported

    Examples:
      | path                                                      |
      | "../outside/custom_metrics.py"                            |
      | an absolute path outside the project root                 |
      | a symlink inside the project pointing outside of it       |

  @FR-CFG-02 @SEC-03
  Scenario Outline: SEC-03 unsafe or ambiguous YAML is rejected
    Given the configuration file contains <content>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-001"
    And no code from the configuration is executed

    Examples:
      | content                                          |
      | the tag "!!python/object/apply:os.system"        |
      | the key "random_state" twice under "project"     |

  @FR-CFG-02 @SEC-03
  Scenario: SEC-03 YAML 1.2 number and boolean semantics apply
    Given the configuration key "hyperparameter_tuning.search_spaces.xgboost_reg.reg_alpha.low" is written as the unquoted literal 1e-8
    When the pipeline runs with stage "validate"
    Then the exit code is 0
    And the parsed value is the number 1e-8

  @SEC-04
  Scenario: SEC-04 dataset column names cannot escape artifact directories
    Given the dataset contains the column "../../escape" equal to "sensor_temp_c"
    And the configuration declares a variable "../../escape" of type "numerical" with dependency "independent"
    And a univariate chart "hist_kde" for "../../escape"
    When the pipeline runs with stage "eda"
    Then every file the run wrote is inside its configured directory

  @SEC-05
  Scenario: SEC-05 environment secrets never reach artifacts
    Given the environment variable "SECRET_TOKEN" is set to "do-not-leak-123"
    When the pipeline runs with stage "all"
    Then no artifact of the run contains the text "do-not-leak-123"

  @SEC-06
  Scenario: SEC-06 remote paths are rejected
    Given the configuration key "paths.input_data" is set to "https://example.com/data.csv"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-002"
    And no network connection is attempted

  @FR-CFG-05 @SEC-07
  Scenario: SEC-07 estimators cannot name arbitrary callables
    Given the configuration key "modeling.baseline.estimator" is set to "system"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-CFG-011"

  @SEC-08
  Scenario Outline: SEC-08 data-derived text is escaped in reports
    Given the column "region_code" contains the raw value <payload> in 1 row
    And the configuration key "variables[region_code].categories" is removed
    When the pipeline runs with stage "all"
    Then no report contains raw HTML
    And no report contains a link that does not point to a file of the run
    And the category appears escaped in the EDA report

    Examples:
      | payload                          |
      | "<img src=x onerror=alert(1)>"   |
      | "[click](javascript:alert(1))"   |
      | "a\|b"                           |

  @FR-ING-01 @SEC-09
  Scenario: SEC-09 hostile spreadsheets are rejected safely
    Given the input file is an ".xlsx" whose XML expands to more than 20 times its size
    And the configuration key "ingestion.file_format" is set to "xlsx"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-ING-001"
    And peak memory stays below 512 MB

  @SEC-01
  Scenario: SEC-10 edited embedded plugin code is never executed
    Given the pipeline ran with stage "train" and created run "R1"
    And the embedded plugin source was edited without updating its recorded SHA-256, and the bundle sidecar was recomputed
    When the pipeline runs with stage "predict" using the champion bundle of run "R1" and the inference dataset
    Then the pipeline fails with error "E-SEC-002"
    And the embedded plugin source is not executed
