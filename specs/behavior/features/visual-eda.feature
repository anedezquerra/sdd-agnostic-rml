@P3 @stage-eda
Feature: Visual EDA
  Only declared charts are rendered, with type checks, large-data fallbacks and
  a uniform layout.
  Compatibility and fallbacks: specs/behavior/matrices/plot-type-compatibility.csv

  Background:
    Given the reference configuration "tests/fixtures/valid/pipeline_config.yaml"
    And the synthetic regression dataset with 1000 rows

  @FR-VIS-01
  Scenario: Only declared charts are rendered
    When the pipeline runs with stage "eda"
    Then figures_dir contains exactly one figure per declared chart of the run
    And each figure is embedded in the EDA report through a relative link

  @FR-VIS-02
  Scenario: Incompatible chart types are skipped with a warning
    Given a bivariate chart "scatter_reg" with x "region_code" and y "service_tier"
    When the pipeline runs with stage "eda"
    Then the exit code is 0
    And the run records warning "W-VIS-001"
    And every other declared chart is rendered

  @FR-VIS-02
  Scenario: Charts without enough data are skipped with a warning
    Given the column "near_event_pressure" has only 2 non-missing values
    And a univariate chart "hist_kde" for "near_event_pressure"
    When the pipeline runs with stage "eda"
    Then the run records warning "W-VIS-002"

  @FR-VIS-02
  Scenario Outline: Large datasets switch to the declared fallback
    Given the synthetic regression dataset with 60000 rows
    And the configuration key "visual_eda.layout.max_plot_rows" is set to 50000
    When the pipeline runs with stage "eda"
    Then the "<plot_type>" chart is rendered as <fallback>
    And the run records notice "I-VIS-001"

    Examples:
      | plot_type       | fallback                                      |
      | scatter_reg     | a hexbin with a regression line              |
      | boxplot_strip   | a boxplot with a subsampled strip layer       |
      | faceted_scatter | a hexbin per facet                            |

  @FR-VIS-02
  Scenario: Fallback subsamples are deterministic
    Given the synthetic regression dataset with 60000 rows
    When the pipeline runs with stage "eda" twice
    Then the subsampled rows used for every fallback chart are identical in both runs

  @FR-VIS-03
  Scenario Outline: The layout contract is enforced
    Given the configuration key "visual_eda.layout.format" is set to "<format>"
    And the configuration key "visual_eda.layout.dpi" is set to 150
    When the pipeline runs with stage "eda"
    Then every figure is a "<format>" file of 10.0 by 6.0 inches
    And every raster figure has 150 dpi

    Examples:
      | format |
      | png    |
      | svg    |
      | pdf    |

  @FR-VIS-03 @SEC-04
  Scenario: Chart filenames are sanitized
    Given the dataset contains the column "Temp (°C)/raw" equal to "sensor_temp_c"
    And the configuration declares a variable "Temp (°C)/raw" of type "numerical" with dependency "independent"
    And a univariate chart "hist_kde" for "Temp (°C)/raw"
    When the pipeline runs with stage "eda"
    Then the figure is named "<run_id>-hist_kde-temp___c__raw.png"
    And the figure is inside figures_dir

  @FR-VIS-02
  Scenario: Category axes are capped at the 12 most frequent values
    Given the column "region_code" has 30 distinct values
    And a univariate chart "bar_count" for "region_code"
    When the pipeline runs with stage "eda"
    Then the chart shows 12 categories and one "other" bar
