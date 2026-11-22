@P2 @run-lifecycle @NFR-OPS
Feature: Run identity and multi-invocation runs
  A run spans one or more CLI invocations, shares one run_id prefix, and finds
  upstream artifacts only through its manifest (ADR-005).

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    And the synthetic regression dataset

  @FR-RUN-01 @FR-RUN-02 @FR-RUN-03
  Scenario: Continuing a run reuses its run_id and artifacts
    Given the pipeline ran with stage "eda" and created run "R1"
    When the pipeline runs with stage "train" and run id "R1"
    Then the exit code is 0
    And the train stage read the train partition listed in the manifest of "R1"
    And every training artifact is prefixed with the run_id of "R1"
    And the manifest of "R1" records stage "validate" as "completed"
    And the manifest of "R1" records stage "eda" as "completed"
    And the manifest of "R1" records stage "train" as "completed"

  @FR-RUN-02
  Scenario: Evaluating a trained run
    Given the pipeline ran with stage "train" and created run "R1"
    When the pipeline runs with stage "evaluate" and run id "R1"
    Then the evaluate stage read the test partition and bundles listed in the manifest of "R1"
    And the manifest of "R1" records stage "evaluate" as "completed"

  @FR-RUN-01 @FR-RUN-03
  Scenario: Completed stages are immutable
    Given the pipeline ran with stage "train" and created run "R1"
    When the pipeline runs with stage "train" and run id "R1"
    Then the pipeline fails with error "E-RUN-001"
    And no artifact of "R1" is modified

  @FR-RUN-03
  Scenario: Failed stages can be retried
    Given run "R1" has stage "validate" completed and stage "train" failed
    When the pipeline runs with stage "train" and run id "R1"
    Then the exit code is 0
    And the manifest of "R1" records stage "train" as "completed"

  @FR-RUN-03
  Scenario Outline: Continuation requires an existing run and its prerequisite
    Given <run_state>
    When the pipeline runs with stage "<stage>" and run id "R1"
    Then the pipeline fails with error "E-RUN-002"

    Examples:
      | run_state                                          | stage    |
      | no run "R1" exists                                 | train    |
      | run "R1" has only stage "validate" completed       | evaluate |
      | run "R1" has stage "validate" failed               | eda      |

  @FR-RUN-03
  Scenario: The base configuration cannot change within a run
    Given the pipeline ran with stage "eda" and created run "R1"
    And the configuration key "partitioning.test_size" is set to 0.3
    When the pipeline runs with stage "train" and run id "R1"
    Then the pipeline fails with error "E-RUN-003"

  Scenario: Training-time changes go through HITL overrides
    Given the pipeline ran with stage "eda" and created run "R1"
    And the HITL overrides "tests/fixtures/valid/hitl_overrides.yaml"
    When the pipeline runs with stage "train" and run id "R1"
    Then the exit code is 0

  @FR-RUN-05
  Scenario: The manifest is never left in a running state
    Given the train stage will be interrupted by an unexpected exception
    When the pipeline runs with stage "all"
    Then the exit code is 1
    And the run manifest records stage "train" as "failed"
    And no stage in the run manifest has status "running"

  @FR-CLI-02
  Scenario: Downstream stages never guess the latest run
    Given two completed runs "R1" and "R2" exist
    When the CLI is invoked with arguments "--config cfg.yaml --stage evaluate"
    Then the pipeline fails with error "E-CLI-001"

  @FR-RUN-01
  Scenario: Run IDs use UTC
    Given the local timezone is "America/New_York"
    When the pipeline runs with stage "validate"
    Then the run_id equals the UTC start time formatted as "yyyy-mm-dd-HHMMSS"

  @FR-RUN-01
  Scenario: Simultaneous runs get distinct run IDs
    When two new runs start within the same second
    Then both runs exit with code 0
    And their run_ids differ by at least one second

  @FR-RUN-04
  Scenario: A run cannot be driven by two invocations at once
    Given run "R1" has stage "validate" completed
    And another live process holds the lock of "R1"
    When the pipeline runs with stage "train" and run id "R1"
    Then the pipeline fails with error "E-RUN-004"
    And the error message names the lock owner

  @FR-RUN-04
  Scenario: Stale locks from dead processes are reclaimed
    Given run "R1" has stage "validate" completed
    And the lock of "R1" belongs to a process on this host that no longer exists
    When the pipeline runs with stage "train" and run id "R1"
    Then the exit code is 0
    And the run records warning "W-RUN-001"

  @FR-RUN-05
  Scenario: Interruptions are recorded and exit with code 130
    Given the train stage receives SIGINT while fitting
    When the pipeline runs with stage "all"
    Then the exit code is 130
    And the run manifest records stage "train" as "failed" with error "E-RUN-005"
    And the lock of the run is released

  @FR-RUN-05
  Scenario: Unexpected exceptions are internal errors
    Given an estimator raises an unexpected exception outside the fitting guard
    When the pipeline runs with stage "train"
    Then the pipeline fails with error "E-INT-001"
    And the daily log contains the traceback
    And the console output contains no traceback

  @FR-VER-03
  Scenario: Runs created by an incompatible engine cannot be continued
    Given run "R1" has stage "validate" completed
    And the manifest of "R1" has schema_version "2.0" and the engine reads manifest version "1.x"
    When the pipeline runs with stage "train" and run id "R1"
    Then the pipeline fails with error "E-RUN-007"
