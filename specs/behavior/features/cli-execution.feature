@P3 @cli @spec-2.1
Feature: CLI Execution Modes
  The CLI runs the stages required by the selected mode, in order, and maps
  outcomes to exit codes (0 success, 1 stage error, 2 usage error, 130 interrupted).
  Lifecycle: specs/behavior/state-machines/pipeline-lifecycle.md

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    And the synthetic regression dataset

  Scenario: Running the EDA stage independently
    Given the configuration key "project.execution_mode" is set to "eda"
    When the pipeline is executed
    Then the validate stage completes successfully
    And the eda stage generates yyyy-mm-dd-HHMMSS-eda-report.md
    And the pipeline halts without entering the train stage
    And the exit code is 0

  @FR-CLI-02
  Scenario Outline: Each mode executes its stages for a new run
    When the pipeline runs with stage "<mode>"
    Then the exit code is 0
    And the run manifest records stage statuses "<statuses>"

    Examples:
      | mode     | statuses                                                                 |
      | validate | validate=completed                                                       |
      | eda      | validate=completed, eda=completed                                        |
      | train    | validate=completed, eda=skipped, train=completed                         |
      | all      | validate=completed, eda=completed, train=completed, evaluate=completed   |

  @FR-CLI-01
  Scenario: --stage overrides execution_mode with a warning
    Given the configuration key "project.execution_mode" is set to "all"
    When the pipeline runs with stage "validate"
    Then only the validate stage runs
    And the run records warning "W-CLI-001"
    And the warning message names "all" and "validate"

  @FR-CLI-01
  Scenario: execution_mode is used when --stage is absent
    Given the configuration key "project.execution_mode" is set to "validate"
    When the pipeline is executed
    Then only the validate stage runs
    And the run records no warning "W-CLI-001"

  @FR-CLI-02
  Scenario Outline: Usage errors exit with code 2
    When the CLI is invoked with arguments "<arguments>"
    Then the pipeline fails with error "E-CLI-001"
    And the exit code is 2
    And no run manifest is created

    Examples:
      | arguments                                         |
      | --config cfg.yaml --stage deploy                  |
      | --stage all                                       |
      | --config cfg.yaml --stage evaluate                |
      | --config cfg.yaml --stage all --run-id 2026-11-13-183500 |
      | --config cfg.yaml --stage validate --run-id 2026-11-13-183500 |
      | --config cfg.yaml --stage predict --run-id 2026-11-13-183500 |

  @FR-CLI-03 @FR-ING-01
  Scenario: A hard error stops the run with exit code 1
    Given the dataset has no column "target_yield"
    When the pipeline runs with stage "all"
    Then the exit code is 1
    And the run manifest records stage "validate" as "failed" with error "E-ING-002"
    And the eda, train and evaluate stages are not started

  @FR-CLI-03
  Scenario: Warnings do not change the exit code
    Given the dataset contains an undeclared column "extra_col"
    And the configuration key "ingestion.strict_schema" is set to false
    When the pipeline runs with stage "all"
    Then the exit code is 0
    And the run records warning "W-ING-001"

  Scenario: The CLI module contract
    When the CLI is invoked with arguments "--help"
    Then the output documents --config, --stage, --run-id, --model and --input
    And the output warns that model bundles must come from trusted sources
