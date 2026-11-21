@P2 @stage-validate
Feature: Data ingestion and variable governance
  Raw data is normalized, type-checked, range-checked and de-duplicated
  before a validated Parquet snapshot is written.
  Out-of-range semantics: specs/behavior/matrices/out-of-range-actions.csv

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the synthetic regression dataset

  @FR-ING-01
  Scenario Outline: Missing sentinels become missing values
    Given the column "<column>" contains the raw value <token> in 3 rows
    When the pipeline runs with stage "validate"
    Then those 3 values are missing in the validated snapshot

    Examples:
      | column        | token  |
      | sensor_temp_c | "-999" |
      | sensor_temp_c | "9999" |
      | region_code   | "N/A"  |
      | region_code   | ""     |
      | service_tier  | "None" |

  @FR-ING-01 @FR-ING-03
  Scenario: Sentinels are normalized before range checks
    Given the column "sensor_temp_c" contains the raw value -999 in 3 rows
    When the pipeline runs with stage "validate"
    Then "sensor_temp_c" reports 3 more missing values
    And "sensor_temp_c" reports 0 out-of-range values for those rows

  @FR-ING-03
  Scenario Outline: Out-of-range values follow out_of_range_action
    Given the configuration key "variables[sensor_temp_c].out_of_range_action" is set to "<action>"
    And the column "sensor_temp_c" contains the raw value 200 in 4 rows
    When the pipeline runs with stage "validate"
    Then "sensor_temp_c" reports 4 out-of-range values
    And in the validated snapshot those rows are <outcome>

    Examples:
      | action         | outcome                              |
      | report_only    | kept with value 200                  |
      | coerce_to_nan  | kept with a missing value            |
      | clip_to_bounds | kept with value 150                  |
      | drop_row       | removed                              |

  @FR-ING-03
  Scenario: Out-of-range targets with drop_row are removed
    Given the column "target_yield" contains the raw value 20000 in 2 rows
    When the pipeline runs with stage "validate"
    Then those 2 rows are absent from the validated snapshot

  @FR-ING-06
  Scenario: Rows with a missing target are dropped and counted
    Given the column "target_yield" is missing in 5 rows
    When the pipeline runs with stage "validate"
    Then those 5 rows are absent from the validated snapshot
    And the run records warning "W-ING-004" with count 5

  @FR-ING-05
  Scenario: Exact duplicates are removed before primary-key checks
    Given one row appears 3 times as exact duplicates
    And the configuration key "ingestion.drop_exact_duplicates" is set to true
    When the pipeline runs with stage "validate"
    Then the exit code is 0
    And the validated snapshot contains 1 copy of that row

  @FR-ING-05
  Scenario: Kept exact duplicates are caught by the primary-key check
    Given one row appears 3 times as exact duplicates
    And the configuration key "ingestion.drop_exact_duplicates" is set to false
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-ING-005"

  @FR-ING-05
  Scenario: Duplicate primary keys fail when strict_pk is true
    Given two different rows share the "record_id" value "R-001"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-ING-005"

  @FR-ING-05
  Scenario: Null primary keys fail when strict_pk is true
    Given the column "record_id" is missing in 1 row
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-ING-005"

  @FR-ING-05
  Scenario: Duplicate primary keys are tolerated when strict_pk is false
    Given two different rows share the "record_id" value "R-001"
    And the configuration key "ingestion.strict_pk" is set to false
    When the pipeline runs with stage "validate"
    Then the exit code is 0
    And the run records warning "W-ING-002"
    And only the first row with "record_id" "R-001" is in the validated snapshot

  @FR-ING-05
  Scenario: Primary-key checks are skipped without id variables
    Given the configuration key "variables[record_id].type" is set to "string"
    When the pipeline runs with stage "validate"
    Then the run records notice "I-ING-001"

  @FR-ING-01 @SEC-09
  Scenario Outline: Dataset and declaration mismatches
    Given <dataset_change>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "<code>"

    Examples:
      | dataset_change                                         | code      |
      | the input file does not exist                          | E-ING-001 |
      | the dataset has no column "target_yield"               | E-ING-002 |
      | the dataset has no column "service_tier"               | E-ING-003 |
      | the dataset contains an undeclared column "extra_col"  | E-ING-004 |

  Scenario: Undeclared columns are dropped when strict_schema is false
    Given the dataset contains an undeclared column "extra_col"
    And the configuration key "ingestion.strict_schema" is set to false
    When the pipeline runs with stage "validate"
    Then the exit code is 0
    And the run records warning "W-ING-001"
    And the validated snapshot has no column "extra_col"

  @FR-ING-04
  Scenario: Unparseable values are coerced to missing and counted
    Given the column "sensor_temp_c" contains the raw value "abc" in 2 rows
    When the pipeline runs with stage "validate"
    Then those 2 values are missing in the validated snapshot
    And the run records warning "W-ING-003" with count 2 for "sensor_temp_c"

  @FR-ING-01 @FR-ING-06
  Scenario: No rows left after cleaning is a hard error
    Given every value of the column "target_yield" is 20000
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-ING-007"

  @FR-ING-09
  Scenario Outline: Every supported file format yields the same snapshot
    Given the synthetic regression dataset saved as "<format>"
    And the configuration key "ingestion.file_format" is set to "<format>"
    When the pipeline runs with stage "validate"
    Then the validated snapshot equals the one produced from csv

    Examples:
      | format  |
      | parquet |
      | xlsx    |

  @FR-ING-09
  Scenario: The validated snapshot uses declared dtypes
    When the pipeline runs with stage "validate"
    Then the file "<run_id>-validated-data.parquet" exists in temp_parquet_dir
    And "event_timestamp" has a datetime dtype
    And "region_code" has a categorical dtype
    And "service_tier" is an ordered categorical with categories ["basic", "standard", "premium", "enterprise"]
    And "sensor_temp_c" has a float64 dtype

  @FR-ING-04
  Scenario: Infinite numerical values become missing and are counted
    Given the column "sensor_temp_c" contains the raw value "inf" in 4 rows
    When the pipeline runs with stage "validate"
    Then those 4 values are missing in the validated snapshot
    And the run records warning "W-ING-005" with count 4 for "sensor_temp_c"

  @FR-ING-04
  Scenario Outline: Boolean tokens are parsed case-insensitively
    Given the configuration declares a variable "is_priority" of type "boolean" with dependency "independent"
    And the column "is_priority" contains the raw value <token> in 1 row
    When the pipeline runs with stage "validate"
    Then the validated value is <parsed>

    Examples:
      | token   | parsed  |
      | "TRUE"  | true    |
      | "f"     | false   |
      | "Yes"   | true    |
      | "n"     | false   |
      | "1"     | true    |
      | "maybe" | missing |

  @FR-ING-04
  Scenario: Values outside declared categories become missing
    Given the column "service_tier" contains the raw value "platinum" in 3 rows
    When the pipeline runs with stage "validate"
    Then those 3 values are missing in the validated snapshot
    And the run records warning "W-ING-006" with count 3 for "service_tier"

  @FR-ING-04
  Scenario Outline: Datetimes are normalized to the configured timezone
    Given the configuration key "ingestion.timezone" is set to "UTC"
    And the configuration key "ingestion.datetime_format" is removed
    And the column "event_timestamp" contains the raw value "<raw>" in 1 row
    When the pipeline runs with stage "validate"
    Then the validated value is "<utc>"

    Examples:
      | raw                       | utc                  |
      | 2024-03-10T12:00:00       | 2024-03-10T12:00:00Z |
      | 2024-03-10T12:00:00+02:00 | 2024-03-10T10:00:00Z |

  @FR-ING-04
  Scenario: A variable's datetime_format overrides the global one
    Given the configuration key "variables[event_timestamp].datetime_format" is set to "%d/%m/%Y %H:%M"
    And the column "event_timestamp" uses the format "%d/%m/%Y %H:%M"
    When the pipeline runs with stage "validate"
    Then the run records no warning "W-ING-003"

  @FR-ING-01
  Scenario: Header whitespace is trimmed before matching
    Given the dataset header of "sensor_temp_c" is " sensor_temp_c "
    When the pipeline runs with stage "validate"
    Then the exit code is 0

  @FR-ING-01 @FR-ING-06
  Scenario Outline: Structural file defects are fatal
    Given <defect>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "<code>"

    Examples:
      | defect                                             | code      |
      | the input file has two columns named "region_code" | E-ING-008 |
      | the input file has a header row and no data rows   | E-ING-007 |

  @FR-ING-06
  Scenario Outline: Targets unusable for regression are rejected
    Given <target_condition>
    And the configuration key "variables[target_yield].target_transform" is set to "<transform>"
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "<code>"

    Examples:
      | target_condition                                             | transform   | code      |
      | every value of the column "target_yield" is 100              | yeo-johnson | E-ING-009 |
      | the column "target_yield" contains the raw value 0 in 1 row  | box-cox     | E-ING-011 |

  @FR-ING-06
  Scenario: Nearly discrete targets are flagged
    Given the column "target_yield" has 5 distinct values
    When the pipeline runs with stage "validate"
    Then the run records warning "W-ING-007"

  @FR-ING-07
  Scenario Outline: Invalid sample weights are fatal
    Given the configuration declares a variable "row_weight" of type "sample_weight" with dependency "metadata"
    And <problem>
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-ING-010"

    Examples:
      | problem                                                     |
      | the column "row_weight" contains the raw value -1 in 1 row |
      | the column "row_weight" is missing in 1 row                |
      | every value of the column "row_weight" is 0                |

  @FR-ING-07
  Scenario: Split keys must be complete
    Given the split strategy is "group" and the CV method is "group_kfold" with 5 splits
    And the column "entity_group_id" is missing in 2 rows
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-ING-013"

  @FR-ING-08
  Scenario: High-cardinality onehot variables are rejected before training
    Given the column "region_code" has 300 distinct values
    And the configuration key "variables[region_code].rare_category_min_freq" is set to 0.0
    When the pipeline runs with stage "validate"
    Then the pipeline fails with error "E-ING-012"
    And the error message suggests rare_category_min_freq or frequency encoding
