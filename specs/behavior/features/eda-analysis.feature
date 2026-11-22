@P2 @stage-eda
Feature: Analytic EDA
  The eda stage produces deterministic, descriptive diagnostics. Nothing it
  computes is reused by training.
  Decision table: specs/behavior/matrices/missingness-triage.csv
  Output contract: specs/data/contracts/eda-summary-schema.md

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the configuration key "hyperparameter_tuning.enabled" is set to false
    And the synthetic regression dataset with 1000 rows

  @FR-EDA-01
  Scenario Outline: Missingness triage at and around the thresholds
    Given the column "sensor_temp_c" is missing in <pct>% of rows
    When the pipeline runs with stage "eda"
    Then the EDA summary row for "sensor_temp_c" has "missingness_recommendation" "<recommendation>"

    Examples:
      | pct   | recommendation     |
      | 0.0   | keep_variable      |
      | 5.0   | keep_variable      |
      | 5.1   | analyze_imputation |
      | 40.0  | analyze_imputation |
      | 40.1  | drop_variable      |
      | 100.0 | drop_variable      |

  @FR-EDA-02
  Scenario Outline: Composite outlier score combines enabled methods by weight
    Given a value of "sensor_temp_c" is flagged only by "<methods>"
    When the pipeline runs with stage "eda"
    Then its composite score is <score>
    And it is <flagged> as a composite outlier with cutoff 0.60

    Examples:
      | methods                                              | score | flagged     |
      | modified_z_score                                     | 0.40  | not flagged |
      | modified_z_score and tail_percentile                 | 0.75  | flagged     |
      | mean_std_z_score and tail_percentile                 | 0.60  | flagged     |
      | modified_z_score, mean_std_z_score, tail_percentile  | 1.00  | flagged     |

  @FR-EDA-02
  Scenario: Constant features never produce outliers
    Given every value of the column "sensor_temp_c" is 40
    When the pipeline runs with stage "eda"
    Then the EDA summary row for "sensor_temp_c" has "n_outliers_composite" 0

  @FR-EDA-02 @FR-MOD-02
  Scenario: Winsorization bounds are learned from training rows only
    Given the configuration key "analytic_eda.outlier_detection.training_action" is set to "winsorize"
    And the test partition contains the value 149 for "sensor_temp_c" which is an outlier relative to the training rows
    When the pipeline runs with stage "train"
    Then the fitted winsorizer bounds equal the outlier thresholds computed on the training rows
    And the fitted pipeline clips test values with those bounds

  @FR-EDA-02
  Scenario: drop_from_train removes outliers from training rows only
    Given the configuration key "analytic_eda.outlier_detection.training_action" is set to "drop_from_train"
    When the pipeline runs with stage "all"
    Then the training rows used for fitting exclude composite outliers
    And the test residuals contain one row per Test row

  @FR-EDA-03
  Scenario Outline: Target diagnostics recommend a transform for skewed targets
    Given the target "target_yield" has skewness 2.5 and all values are <sign>
    And the configuration key "variables[target_yield].target_transform" is set to "none"
    When the pipeline runs with stage "eda"
    Then the EDA report recommends the target transform "<transform>"

    Examples:
      | sign                 | transform   |
      | strictly positive    | log1p       |
      | including zero       | yeo-johnson |

  @FR-EDA-03
  Scenario: No transform recommendation when a transform is configured
    Given the target "target_yield" has skewness 2.5
    And the configuration key "variables[target_yield].target_transform" is set to "yeo-johnson"
    When the pipeline runs with stage "eda"
    Then the EDA report contains no target transform recommendation

  @FR-EDA-03
  Scenario: Zero inflation and sparse target bins are reported
    Given 25% of the column "target_yield" values are 0
    When the pipeline runs with stage "eda"
    Then the EDA report Target Diagnostics section contains a zero-inflation warning
    And the EDA report lists every target decile holding less than 3% of rows

  @FR-EDA-03
  Scenario: Normality test depends on sample size
    Given the synthetic regression dataset with <rows> rows
    When the pipeline runs with stage "eda"
    Then the EDA report shows a "<test>" p-value for the target

    Examples:
      | rows  | test               |
      | 1000  | Shapiro-Wilk       |
      | 6000  | D'Agostino-Pearson |

  @FR-EDA-04
  Scenario: Highly correlated pairs and high VIF are flagged
    Given the dataset contains the column "sensor_temp_c_copy" equal to "sensor_temp_c" plus small noise
    And the configuration declares a variable "sensor_temp_c_copy" of type "numerical" with dependency "independent"
    When the pipeline runs with stage "eda"
    Then the EDA summary row for "sensor_temp_c" lists "sensor_temp_c_copy" in high_corr_partners
    And the EDA summary row for "sensor_temp_c" has vif above 10.0

  @FR-EDA-04
  Scenario: VIF is omitted when disabled
    Given the configuration key "analytic_eda.collinearity.compute_vif" is set to false
    When the pipeline runs with stage "eda"
    Then the vif column of the EDA summary is null for every row

  @FR-EDA-05
  Scenario: EDA outputs follow their contracts
    When the pipeline runs with stage "eda"
    Then the file "<run_id>-eda-report.md" exists in reports_dir
    And the file "<run_id>-eda-summary.parquet" conforms to "specs/data/contracts/eda-summary-schema.md"
    And the EDA report contains a feature-to-target ranking by Pearson, Spearman and mutual information
    And the EDA report contains a Leakage Audit Warning block
