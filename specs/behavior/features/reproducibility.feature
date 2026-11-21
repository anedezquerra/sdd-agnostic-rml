@P1 @e2e @NFR-REPRO @acceptance-9.2.4
Feature: End-to-end smoke test and determinism
  Two runs with identical configuration, data, seed and environment produce
  identical results, and every run leaves enough metadata to be reproduced.
  NFR: specs/architecture/nfr/reproducibility-and-determinism.md

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the synthetic regression dataset
    And the configuration key "hyperparameter_tuning.enabled" is set to true
    And the configuration key "hyperparameter_tuning.n_trials" is set to 5

  @FR-EVL-01 @FR-MOD-04
  Scenario: Two identical runs give identical results
    When the pipeline runs with stage "all" twice
    Then both runs exit with code 0
    And both runs select the same champion
    And the champion Test metrics of both runs are equal to 6 decimal places
    And the test residuals of both runs are equal to 6 decimal places
    And the best Optuna parameters of both runs are identical
    And the bootstrap confidence intervals of both runs are identical

  @FR-RUN-02
  Scenario: The run manifest records what is needed to reproduce the run
    When the pipeline runs with stage "all"
    Then the run manifest validates against "specs/data/schemas/run_manifest.schema.json"
    And the manifest dataset_sha256 equals the SHA-256 of the input file bytes
    And the manifest config_sha256 equals the SHA-256 of the configuration file bytes
    And the manifest environment lists the versions of python, scikit-learn, numpy, pandas, lightgbm, xgboost and optuna

  @FR-HITL-03
  Scenario: Bundles freeze the configuration they were trained with
    Given the HITL overrides "tests/fixtures/valid/hitl_overrides.yaml"
    When the pipeline runs with stage "all"
    Then the champion bundle config_snapshot equals the base configuration merged with the overrides
    And the champion bundle metadata hitl_overrides_sha256 equals the SHA-256 of the overrides file

  @FR-RPT-01
  Scenario: Reports are valid and their image links resolve
    When the pipeline runs with stage "all"
    Then the EDA, training and evaluation reports exist in reports_dir
    And every image link in every report is relative and points to an existing file

  @FR-PRD-05
  Scenario: Bundles are loadable and reproduce the evaluated predictions
    When the pipeline runs with stage "all"
    Then every bundle in the run manifest loads after its SHA-256 check
    And predicting the test partition with the champion bundle reproduces the champion y_pred in the test residuals exactly

  @SEC-05
  Scenario: Environment variables are never captured
    Given the environment variable "SECRET_TOKEN" is set to "do-not-leak-123"
    When the pipeline runs with stage "all"
    Then no artifact of the run contains the text "do-not-leak-123"
