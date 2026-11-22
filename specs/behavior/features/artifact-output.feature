@P3 @artifacts @spec-8.1 @spec-8.2 @NFR-OPS
Feature: Artifact naming, logging and bundle structure
  Every artifact of a run is prefixed with its run_id and lands in its
  configured directory.
  Contract: specs/data/contracts/model-bundle-schema.md

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    And the synthetic regression dataset

  @FR-RUN-01
  Scenario Outline: Artifacts follow the naming table
    When the pipeline runs with stage "all"
    Then the file "<filename>" exists in <directory>

    Examples:
      | directory        | filename                                |
      | manifests_dir    | <run_id>-run-manifest.json              |
      | reports_dir      | <run_id>-eda-report.md                  |
      | reports_dir      | <run_id>-training-report.md             |
      | reports_dir      | <run_id>-evaluation-report.md           |
      | temp_parquet_dir | <run_id>-validated-data.parquet         |
      | temp_parquet_dir | <run_id>-eda-summary.parquet            |
      | temp_parquet_dir | <run_id>-train.parquet                  |
      | temp_parquet_dir | <run_id>-test.parquet                   |
      | temp_parquet_dir | <run_id>-cv-metrics.parquet             |
      | temp_parquet_dir | <run_id>-test-residuals.parquet         |
      | models_dir       | <run_id>-baseline_ridge.pkl             |
      | models_dir       | <run_id>-baseline_ridge.pkl.sha256      |

  @FR-RUN-01
  Scenario: The run_id has the required format
    When the pipeline runs with stage "all"
    Then the run_id matches "yyyy-mm-dd-HHMMSS" with a 24-hour clock
    And every file the run created starts with the run_id, except the daily log

  @FR-RUN-02
  Scenario: Every manifest artifact hash matches the file
    When the pipeline runs with stage "all"
    Then every artifact listed in the run manifest exists
    And its SHA-256 equals the recorded sha256

  Scenario: The daily log appends across runs
    When the pipeline runs with stage "validate" twice on the same day
    Then logs_dir contains a single "yyyy-mm-dd.log" for that day
    And it contains events from both run_ids
    And every event line has a timestamp, run_id, stage, level and message

  @FR-PRD-01
  Scenario: Bundles have the required structure
    When the pipeline runs with stage "train"
    Then every bundle deserializes into a dictionary with keys ["schema_version", "pipeline", "input_schema", "metadata", "plugins"]
    And metadata contains run_id, model_name, role, timestamp, config_snapshot, dataset_sha256, target, library_versions and metrics
    And input_schema lists "sensor_temp_c" with min_value -50.0, max_value 150.0 and out_of_range_action "coerce_to_nan"
    And input_schema lists "service_tier" with categories ["basic", "standard", "premium", "enterprise"]

  @SEC-01
  Scenario: Every bundle has a matching integrity sidecar
    When the pipeline runs with stage "train"
    Then every ".pkl" in models_dir has a ".pkl.sha256" sidecar
    And the sidecar contains the SHA-256 of the bundle bytes

  Scenario: Intermediate datasets use Parquet with Snappy compression
    When the pipeline runs with stage "all"
    Then every ".parquet" file of the run uses Snappy compression

  Scenario: Artifacts are written atomically
    Given the process is killed while a bundle is being written
    Then no file named "<run_id>-baseline_ridge.pkl" exists unless it is complete
    And no temporary file remains after the stage is retried

  Scenario: The daily log is JSON Lines with the required fields
    When the pipeline runs with stage "validate"
    Then every line of the daily log parses as a JSON object
    And every object has the fields ts, level, run_id, stage, code and message

  @FR-RPT-01
  Scenario Outline: Reports follow the report structure contract
    When the pipeline runs with stage "all"
    Then the "<report>" report starts with the title and header table defined in "specs/data/contracts/report-structure.md"
    And its level-2 headings are exactly, in order: "<headings>"

    Examples:
      | report     | headings                                                                                                                                                                                            |
      | eda        | 1. Summary, 2. Data Quality, 3. Missingness Triage, 4. Outliers, 5. Target Diagnostics, 6. Feature–Target Association, 7. Collinearity, 8. Charts, Leakage Audit Warning, Run Notices             |
      | training   | 1. Decision, 2. HITL Overrides, 3. Partitioning, 4. Preprocessing, 5. Leaderboard, 6. Tuning, 7. Persisted Models, Leakage Audit Warning, Run Notices                                               |
      | evaluation | 1. Summary, 2. Metrics, 3. Diagnostic Plots, 4. Worst Errors, 5. Feature Importance, 6. Extrapolation, Leakage Audit Warning, Run Notices                                                           |

  @FR-RPT-01
  Scenario: Report numbers match the run's artifacts
    When the pipeline runs with stage "all"
    Then every metric in the training Leaderboard equals the fold mean in the cv metrics file, rounded to 4 decimals
    And every Test metric in the evaluation Metrics table equals the value recomputed from the test residuals, rounded to 4 decimals
