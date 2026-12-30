# Step Catalogue

Every step in `specs/behavior/features/*.feature`, after Scenario Outline values are substituted, must match exactly one pattern below; `make spec-lint` enforces this and also rejects patterns no scenario uses. Each pattern maps to one pytest-bdd step definition in `tests/acceptance/`. Add a pattern here before using new wording in a feature.

## Pattern syntax

| Token | Matches | Example |
| :--- | :--- | :--- |
| `{string}` | a double-quoted string | `"sensor_temp_c"` |
| `{int}` | an integer | `5`, `-1` |
| `{number}` | an integer or decimal, optional exponent or `%` | `0.25`, `1e-8`, `30%` |
| `{list}` | a bracketed list | `["a", "b"]`, `[1, 2]` |
| `{mapping}` | a braced mapping | `{n_bins: 5}` |
| `{value}` | any YAML literal: `{string}`, `{number}`, `true`, `false`, `null`, `{list}` or `{mapping}` | `false` |
| `{dir}` | a configured directory name | `reports_dir` |
| `(a\|b)` | one of the alternatives | `(warning\|notice)` |

Run aliases such as `"R1"` name runs created earlier in the same scenario or its Background. `<run_id>` inside a filename stands for that run's actual `run_id`.

## Setup: configuration

| Pattern | Meaning |
| :--- | :--- |
| `the reference configuration {string}` | Copy the fixture into a fresh project root; all later edits apply to the copy. |
| `the configuration {string}` | Use another fixture instead of the reference configuration. |
| `the configuration key {string} is set to {value}` | Set a key path (dots; list entries by name or index) in the copy. |
| `the configuration key {string} is removed` | Delete a key path from the copy. |
| `the configuration key {string} is written as the unquoted literal {number}` | Write the raw YAML text without quotes. |
| `the configuration file contains invalid YAML syntax` | |
| `the configuration file contains the tag {string}` | |
| `the configuration file contains the key {string} twice under {string}` | |
| `the configuration uses a key that the current contract marks as deprecated` | Uses the test-only deprecated alias registered by the harness. |
| `the configuration declares {int} variables with dependency {string}` | |
| `the configuration declares the variable {string} twice` | |
| `the configuration declares two variables of type {string}` | |
| `the configuration declares a variable {string} of type {string} with dependency {string}` | Acquisition time `long_before_target`. |
| `the configuration declares a variable {string} of type {string} with dependency {string} and acquisition_time {string}` | |
| `every independent variable is declared with dependency {string}` | |
| `a candidate {string} with estimator {string} and a declared variable of type {string}` | |
| `a candidate {string} with estimator {string} and a search space, added to the base estimators of {string}` | Small static params and a per-estimator search space (`CatBoostRegressor`, `NGBRegressor`), so `E-CFG-013` checks both. |
| `a derived feature {string} with operation {string} on inputs {list}` | Appended to `feature_engineering.derived_features`. |
| `a derived feature {string} with operation {string} on inputs {list} and params {mapping}` | |
| `a derived feature {string} with operation {string} on inputs {list} declared before derived feature {string}` | |
| `the split strategy is {string} and CV is disabled` | |
| `the split strategy is {string} and the CV method is {string}` | |
| `the split strategy is {string} and the CV method is {string} with {int} splits` | |
| `the CV method is {string} with {int} splits` | |
| `CV is disabled` | |
| `a univariate chart {string} for {string}` | |
| `a bivariate chart {string} with x {string} and y {string}` | |
| `the custom metrics module {string} defines {string}` | |
| `the custom metrics module path is {string}` | |
| `the custom metrics module path is (an absolute path outside the project root\|a symlink inside the project pointing outside of it)` | |
| `the (custom metrics\|feature plugin) module (does not exist\|raises ImportError on import)` | |
| `the feature plugin module imports {string}` | |
| `the function {string} is not defined in the custom metrics module` | |
| `the custom metric function accepts only y_true as a parameter` | |
| `the working directory is different from the configuration file directory` | |
| `the directory configured as {string} is read-only` | |
| `the local timezone is {string}` | |
| `the environment variable {string} is set to {string}` | |

## Setup: data

| Pattern | Meaning |
| :--- | :--- |
| `the synthetic regression dataset` | Generator defaults (1000 rows, 50 groups, seed 42). |
| `the synthetic regression dataset with {int} rows` | |
| `the synthetic binary dataset` | `make_synthetic_classification` without `quality_grade`. |
| `only {int} row has the {string} label {string}` | Every other row gets the other label. |
| `the synthetic regression dataset with {int} rows and {int} groups in {string}` | |
| `the synthetic regression dataset saved as {string}` | File format `csv`, `parquet` or `xlsx`. |
| `the column {string} contains the raw value {value} in {int} (row\|rows)` | Writes raw values into the input file, adding the column if absent; `"inf"` writes alternating `inf`/`-inf`. |
| `the column {string} contains the raw value {value} in {int} Train+Val rows` | As above, in rows that the validate stage assigns to Train+Val. |
| `the column {string} is missing in {int} (row\|rows)` | |
| `the column {string} is missing in {number} of rows` | |
| `the column {string} (has\|has no) missing values in the training rows` | |
| `the column {string} has {int} distinct values` | |
| `the column {string} has only {int} non-missing values` | |
| `the column {string} uses the format {string}` | |
| `every value of the column {string} is {value}` | |
| `every value of the column {string} in the test partition is {value}` | |
| `{number} of the column {string} values are {value}` | |
| `the dataset contains the column {string} equal to {string}` | |
| `the dataset contains the column {string} equal to {string} plus small noise` | |
| `the dataset contains an undeclared column {string}` | |
| `the dataset has no column {string}` | |
| `the dataset header of {string} is {string}` | |
| `the input file has two columns named {string}` | |
| `the input file has a header row and no data rows` | |
| `the input file does not exist` | |
| `the input file is an {string} whose XML expands to more than {int} times its size` | |
| `one row appears {int} times as exact duplicates` | |
| `two different rows share the {string} value {string}` | |
| `the target {string} has skewness {number}` | |
| `the target {string} has skewness {number} and all values are (strictly positive\|including zero)` | |
| `{string} is replaced by random noise independent of every feature` | |
| `the validation and test partitions contain extreme values for {string}` | |
| `the test partition contains the value {number} for {string} which is an outlier relative to the training rows` | |
| `the Test partition has {int} rows` | |
| `the Test partition has fewer rows than transformed features plus {int}` | |
| `{int} Test rows have target value {number}` | |
| `one CV fold contains a single distinct target value` | |
| `a row where {string} is {number} and {string} is {number}` | |
| `a row where {string} is {number}` | |
| `a value of {string} is flagged only by {string}` | |
| `y_true is {list} and y_pred is {list} with {int} transformed features and huber_delta {number}` | |
| `the sample weights are {value}` | `"none"` means unweighted. |
| `a control run on the same dataset without the column {string}` | |
| `an inference dataset of {int} rows without the target column` | |
| `an inference dataset whose {string} is {value} in {int} rows` | |
| `an inference dataset whose {string} mean is shifted by {number} training standard deviations` | |
| `an inference dataset with a header and no rows` | |
| `the inference dataset is the test partition of the training run without the target` | |
| `the inference dataset (contains the column\|has no column) {string}` | |
| `the inference dataset column {string} contains the raw value {value} in {int} (row\|rows)` | |
| `the inference dataset has out-of-range values for {string} in {int} rows` | |
| `the inference dataset has {string} and {string} at their maximum bounds in {int} rows` | |

## Setup: runs, overrides and faults

| Pattern | Meaning |
| :--- | :--- |
| `the pipeline ran with stage {string} and created run {string}` | Runs a new run to completion and binds its `run_id` to the alias. |
| `the pipeline ran with stage {string} and created run {string} with the configuration key {string} set to {value}` | The key is set before the run is created. |
| `run {string} has stage {string} completed` | |
| `run {string} has stage {string} completed and stage {string} failed` | |
| `run {string} has only stage {string} completed` | |
| `run {string} has stage {string} failed` | |
| `no run {string} exists` | |
| `two completed runs {string} and {string} exist` | |
| `another live process holds the lock of {string}` | |
| `the lock of {string} belongs to a process on this host that no longer exists` | |
| `the train partition of {string} was modified` | |
| `the manifest of {string} has schema_version {string} and the engine reads manifest version {string}` | |
| `the HITL overrides {string}` | Writes the fixture to `paths.hitl_overrides`; when no run exists yet in the scenario, first sets `paths.hitl_overrides` to `"hitl_overrides.yaml"`. |
| `the HITL overrides {string} are written after the eda stage finished` | |
| `the HITL overrides set {string} to {value}` | Same location rule as above. |
| `the HITL overrides (disable every candidate\|exclude every feature from training)` | |
| `the baseline selection score is {number} and the top candidate selection score is {number}` | |
| `candidates {string} and {string} have the same rmse to 6 decimals` | |
| `candidates {string} and {string} have the same rmse and mae to 6 decimals` | |
| `{string} has the lower mae` | |
| `the top candidate beats the baseline by {number} but its fold scores have a standard deviation larger than the difference` | |
| `the champion's Test rmse is {number} worse than its selection rmse` | |
| `the (candidate {string}\|baseline) is configured with parameters that make fitting fail` | |
| `the candidate {string} produces a NaN prediction on one fold` | |
| `the {string} plugin (returns two columns while one output is declared\|returns one row fewer than it received\|returns text for a numerical output\|adds random noise in transform\|stores an open file handle when fitted)` | |
| `the custom metric (raises an exception\|returns NaN) at compute time` | |
| `it is not the primary or tie-breaker metric` | |
| `the champion bundle bytes were modified after training` | |
| `the champion bundle's {string} sidecar is deleted` | |
| `the champion bundle returns a NaN prediction for one row` | |
| `the champion bundle has schema_version {string} and the engine reads bundle version {string}` | |
| `the bundle was created with a different scikit-learn minor version than the runtime` | |
| `the embedded plugin source was edited without updating its recorded SHA-256, and the bundle sidecar was recomputed` | |
| `the feature plugin module is deleted from the project` | |
| `the train stage receives SIGINT while fitting` | |
| `the train stage will be interrupted by an unexpected exception` | |
| `an estimator raises an unexpected exception outside the fitting guard` | |
| `the process is killed while a bundle is being written` | Runs `train` and stops it half-way through writing the baseline bundle, as SIGKILL would: no bookkeeping, and the lock is left to a dead process. |

## Actions

| Pattern | Meaning |
| :--- | :--- |
| `the pipeline runs with stage {string}` | A new run. |
| `the pipeline runs with stage {string} and run id {string}` | Continues the aliased run. |
| `the pipeline runs with stage {string} twice` | Two independent new runs. |
| `the pipeline runs with stage {string} twice on the same day` | |
| `the pipeline runs with stage {string} twice with random_state {int}` | |
| `the pipeline runs with stage {string} once with random_state {int}` | |
| `the pipeline runs with stage {string} for both runs` | The scenario run and its control run. |
| `the pipeline runs with stage "predict" using the (champion\|baseline) bundle of run {string} and the inference dataset` | |
| `the pipeline is executed` | No `--stage`; `project.execution_mode` decides. |
| `the CLI is invoked with arguments {string}` | |
| `two new runs start within the same second` | |
| `champion promotion is decided` | |
| `the metric {string} is computed` | |

## Outcomes: status, codes and messages

| Pattern | Meaning |
| :--- | :--- |
| `the exit code is {int}` | |
| `both runs exit with code {int}` | |
| `the pipeline fails with error {string}` | Exit code per FR-CLI-03; the code is in the manifest (if any) and the daily log. |
| `the run records (warning\|notice) {string}` | The code is in the stage's manifest entry and the report's Run Notices. |
| `the run records (warning\|notice) {string} for {string}` | |
| `the run records warning {string} with count {int}` | |
| `the run records warning {string} with count {int} for {string}` | |
| `the run records no (error\|warning) {string}` | |
| `the (error\|warning) message names {string}` | |
| `the (error\|warning) message names {string} and {string}` | |
| `the error message names the variable and the option` | |
| `the error message names the lock owner` | |
| `the error message names the metric and the fold` | |
| `the error message reports the actual sum {number}` | |
| `the error message lists the supported estimators` | |
| `the error message lists the affected row_index` | |
| `the error message suggests rare_category_min_freq or frequency encoding` | |
| `the warning message names the replacement key` | |
| `the error output lists {int} violations` | |
| `the console output contains no traceback` | |
| `the daily log contains the traceback` | |
| `the output documents --config, --stage, --run-id, --model and --input` | |
| `the output warns that model bundles must come from trusted sources` | |

## Outcomes: runs, manifests and files

| Pattern | Meaning |
| :--- | :--- |
| `the run manifest records stage {string} as {string}` | |
| `the run manifest records stage {string} as {string} with error {string}` | |
| `the manifest of {string} records stage {string} as {string}` | |
| `the run manifest records stage statuses {string}` | Comma-separated `stage=status` pairs. |
| `only the validate stage runs` | |
| `the validate stage completes successfully` | |
| `the eda stage generates yyyy-mm-dd-HHMMSS-eda-report.md` | |
| `the pipeline halts without entering the train stage` | |
| `the eda, train and evaluate stages are not started` | |
| `no stage in the run manifest has status {string}` | |
| `no run manifest is created` | |
| `a run manifest with kind {string} is written` | |
| `it records the bundle path, the bundle SHA-256 and the source run_id` | |
| `the run manifest lists them under stage {string}` | |
| `the run manifest validates against {string}` | |
| `the run manifest promotion block records the naive score` | |
| `the run manifest promotion block validates against the run manifest schema` | |
| `the promotion decision in the run manifest uses CV scores only` | |
| `the manifest dataset_sha256 equals the SHA-256 of the input file bytes` | |
| `the manifest config_sha256 equals the SHA-256 of the configuration file bytes` | |
| `the manifest environment lists the versions of python, scikit-learn, numpy, pandas, lightgbm, xgboost and optuna` | |
| `the manifest of {string} has no hitl block` | |
| `the manifest of {string} records the overrides SHA-256 and the same {int} changes` | |
| `the train stage read the train partition listed in the manifest of {string}` | |
| `the evaluate stage read the test partition and bundles listed in the manifest of {string}` | |
| `every training artifact is prefixed with the run_id of {string}` | |
| `no artifact of {string} is modified` | |
| `the lock of the run is released` | |
| `the run_id equals the UTC start time formatted as {string}` | |
| `the run_id matches {string} with a 24-hour clock` | |
| `their run_ids differ by at least one second` | |
| `the file {string} exists in {dir}` | |
| `the file {string} conforms to {string}` | |
| `both are Parquet files with Snappy compression` | |
| `every {string} file of the run uses Snappy compression` | |
| `every file the run created starts with the run_id, except the daily log` | |
| `every artifact listed in the run manifest exists` | |
| `its SHA-256 equals the recorded sha256` | |
| `every artifact is written under the configuration file directory` | |
| `every file the run wrote is inside its configured directory` | |
| `no file is written outside logs_dir` | |
| `no file named {string} exists unless it is complete` | |
| `no temporary file remains after the stage is retried` | Retries `train` with `--run-id`, then checks the project tree. |
| `logs_dir contains a single {string} for that day` | |
| `it contains events from both run_ids` | |
| `every event line has a timestamp, run_id, stage, level and message` | |
| `every line of the daily log parses as a JSON object` | |
| `every object has the fields ts, level, run_id, stage, code and message` | |
| `no artifact of the run contains the text {string}` | |
| `no code from the configuration is executed` | |
| `the module is not imported` | |
| `no network connection is attempted` | |
| `peak memory stays below {int} MB` | Peak Python allocation traced during the run (`tracemalloc`). |
| `the parsed value is the number {number}` | |

## Outcomes: data, partitions and preprocessing

| Pattern | Meaning |
| :--- | :--- |
| `those {int} values are missing in the validated snapshot` | |
| `those {int} rows are absent from the validated snapshot` | |
| `in the validated snapshot those rows are (kept with value {number}\|kept with a missing value\|removed)` | |
| `the validated value is ({value}\|missing)` | |
| `the validated snapshot contains 1 copy of that row` | |
| `only the first row with {string} {string} is in the validated snapshot` | |
| `the validated snapshot has no column {string}` | |
| `the validated snapshot equals the one produced from csv` | |
| `no validated snapshot is written` | |
| `{string} reports {int} more missing values` | |
| `{string} reports {int} out-of-range values` | |
| `{string} reports {int} out-of-range values for those rows` | |
| `{string} has a (datetime\|categorical\|float64) dtype` | |
| `{string} is an ordered categorical with categories {list}` | |
| `the train, validation and test partitions share no {string}` | |
| `the union of the partitions equals the validated snapshot` | |
| `the test partition holds {number} of the (rows\|groups) within 1 (row\|group)` | |
| `the validation partition holds {number} of the remaining (rows\|groups) within 1 (row\|group)` | |
| `no {string} value appears in more than one partition` | |
| `no {string} value appears in more than one {string}` | |
| `every {string} in the train partition is earlier than every {string} in the test partition` | |
| `rows sharing an {string} are in the same partition` | |
| `the share of each target decile in the test partition is within {int} percentage points of the full dataset` | |
| `no validation partition file is written` | |
| `the train partition has a {string} column with values {int} to {int}` | |
| `the test partition file is never opened for reading` | Verified by instrumenting file access. |
| `the test partition file is written but never opened for reading` | |
| `both runs with random_state {int} have identical partition assignments` | |
| `the run with random_state {int} has different partition assignments` | |
| `the split was made at random` | |
| `the fitted (imputer\|scaler\|encoder) parameter for {string} equals {string} computed on the train partition only` | |
| `the fitted (bin edges\|group means\|plugin group means) of {string} equals the value computed on the train partition only` | |
| `for every fold the fitted imputer median equals the median of that fold's training rows` | |
| `for every fold the fitted bin edges of {string} equal those computed on that fold's training rows` | |
| `the fitted imputer for {string} (uses the median\|is a KNN imputer)` | |
| `the fitted pipeline contains a winsorizer` | |
| `the fitted winsorizer bounds equal the outlier thresholds computed on the training rows` | |
| `the fitted pipeline clips test values with those bounds` | |
| `the training rows used for fitting exclude composite outliers` | |
| `the fitted feature names (include\|do not include) ({string}\|{list})` | |
| `the fitted feature names contain no column derived from {list}` | |
| `{string} is excluded from X` | |
| `the variable {string} is excluded from X` | |
| `the variable {string} (is\|is not) in the bundle input_schema` | |
| `the value of {string} for that row before imputation is ({number}\|missing)` | |
| `{string} for those rows equals the overall training mean of {string}` | |
| `the derived feature values of both runs are identical` | |
| `every call to {string} received only training rows and y None` | |
| `every call to {string} received the target of exactly its training rows` | |
| `no call to {string} received a target column` | |
| `the subsampled rows used for every fallback chart are identical in both runs` | |

## Outcomes: EDA

| Pattern | Meaning |
| :--- | :--- |
| `the EDA summary row for {string} has {string} {value}` | Column name, then expected value. |
| `the EDA summary row for {string} has vif above {number}` | |
| `the EDA summary row for {string} lists {string} in high_corr_partners` | |
| `the EDA summary has a row for {string}` | |
| `the EDA summary n_rows equals the number of (Train+Val\|validated) rows` | |
| `the vif column of the EDA summary is null for every row` | |
| `its composite score is {number}` | |
| `it is (flagged\|not flagged) as a composite outlier with cutoff {number}` | |
| `the EDA report recommends the target transform {string}` | |
| `the EDA report contains no target transform recommendation` | |
| `the EDA report Target Diagnostics section contains a zero-inflation warning` | |
| `the EDA report lists every target decile holding less than {number} of rows` | |
| `the EDA report shows a {string} p-value for the target` | |
| `the EDA report contains a feature-to-target ranking by Pearson, Spearman and mutual information` | |
| `figures_dir contains exactly one figure per declared chart of the run` | |
| `each figure is embedded in the EDA report through a relative link` | |
| `every other declared chart is rendered` | |
| `the {string} chart is rendered as (a hexbin with a regression line\|a boxplot with a subsampled strip layer\|a hexbin per facet)` | |
| `every figure is a {string} file of {number} by {number} inches` | |
| `every raster figure has {int} dpi` | |
| `the figure is named {string}` | |
| `the figure is inside figures_dir` | |
| `the chart shows {int} categories and one {string} bar` | |

## Outcomes: models, metrics and reports

| Pattern | Meaning |
| :--- | :--- |
| `the training log shows {string} finished before any candidate started` | |
| `the cv metrics contain {int} folds for the baseline and every enabled candidate` | |
| `every model was scored on the same row indices for each fold` | |
| `the cv metrics contain no rows for {string}` | |
| `the cv metrics contain rows with model_role {string} for every fold` | |
| `the cv metrics show fit_status {string} for {string}` | |
| `the cv metrics still report the per-fold selection scores` | |
| `the mean {string} of the champion in the cv metrics is at least {number}` | |
| `the mean {string} of {string} in the cv metrics is at least {number}` | |
| `every persisted bundle gives probabilities between 0 and 1` | On the Test partition's rows. |
| `every persisted bundle records the classes {list} with positive class {string}` | |
| `the share of {string} rows in the test partition and in every CV fold is within {int} percentage points of the full dataset` | |
| `the training report says that class weights shift the probabilities` | |
| `{string} is not ranked for promotion` | |
| `{string} is the top-ranked candidate` | |
| `the lift is ({number}\|undefined)` | |
| `the champion is the (candidate\|baseline)` | |
| `the champion is the baseline with role {string}` | |
| `the models_dir contains bundles with roles {string}` | |
| `every persisted bundle's pipeline was fitted on exactly the Train+Val rows` | |
| `the champion estimator is wrapped in a TransformedTargetRegressor` | |
| `all reported predictions are on the original target scale` | |
| `an Optuna study ran for {string} and {string} only` | |
| `no Optuna study ran` | |
| `each study used a TPESampler seeded with {int}` | |
| `the best trial found so far is used` | |
| `the {string} estimator inside {string} uses the best parameters of the {string} study` | |
| `{string} was trained with base estimators {list}` | |
| `the fitted {string} estimator has deterministic=True and force_row_wise=True` | |
| `every fitted estimator with a seed parameter has random_state {int}` | The registry seed parameter (`random_seed` for CatBoost). |
| `the cv metrics of both runs are equal to 6 decimal places` | Every model, fold and metric of the two runs of the scenario. |
| `no {string} directory exists in the working directory` | |
| `the result equals {number} to 6 decimal places` | |
| `{string} was called with under_weight {number} and over_weight {number}` | |
| `{string} is reported as NaN` | |
| `(adjusted_r2\|r2 and explained_variance on Test) (is\|are) reported as NaN` | |
| `mape is computed on the other Test rows` | |
| `both runs select the same champion` | |
| `the champion Test metrics of both runs are equal to 6 decimal places` | |
| `the test residuals of both runs are equal to 6 decimal places` | |
| `the best Optuna parameters of both runs are identical` | |
| `the bootstrap confidence intervals of both runs are identical` | |
| `the champion Test r2 is below {number}` | |
| `every Test metric has a {number} confidence interval from {int} resamples` | |
| `the lower bound is not greater than the upper bound` | |
| `re-computing the intervals with the same random_state gives identical bounds` | |
| `the evaluation report shows no confidence intervals` | |
| `the evaluation report has a metrics table for {string} and {string}` | |
| `the table covers the Train, CV and Test partitions for every builtin and custom metric` | |
| `the Train+Val metrics are computed in-sample with the persisted bundles` | |
| `for every row residual equals y_true minus y_pred` | |
| `the file has one row per Test row for each evaluated model role` | |
| `the test residuals contain one row per Test row` | |
| `the test residuals have an {string} column` | |
| `the evaluation report links to existing figures for:` | Followed by a one-column table of plot names. |
| `the evaluation report has a worst-errors table with {int} rows` | |
| `the table is sorted by absolute error descending` | |
| `every row shows {string} and the {int} most important feature values` | |
| `the evaluation report contains permutation importances` | |
| `permutation importances are listed for {string} and not for its onehot columns` | |
| `the evaluation report states the share of Test predictions outside the training target range` | |
| `the (EDA\|training\|evaluation) report contains a Leakage Audit Warning block` | |
| `the evaluation report contains a Leakage Audit Warning block listing {string}` | |
| `the Leakage Audit Warning of every report lists {string}` | |
| `the Leakage Audit Warning of the EDA report mentions the Test rows` | |
| `the exclusion is listed in the Leakage Audit Warning of the training report` | |
| `the EDA, training and evaluation reports exist in reports_dir` | |
| `every image link in every report is relative and points to an existing file` | |
| `the {string} report starts with the title and header table defined in {string}` | |
| `its level-2 headings are exactly, in order: {string}` | |
| `every metric in the training Leaderboard equals the fold mean in the cv metrics file, rounded to {int} decimals` | |
| `every Test metric in the evaluation Metrics table equals the value recomputed from the test residuals, rounded to {int} decimals` | |
| `the training report lists the best parameters of each study` | |
| `the training report states the baseline score, top candidate score, lift and threshold` | |
| `the training report has an HITL Overrides table with {int} rows` | |
| `the row for {string} shows before {string} and after {string}` | |
| `the training report states that no HITL overrides were applied` | |
| `the training report Preprocessing section lists every derived feature with its operation and inputs` | |
| `no report contains raw HTML` | |
| `no report contains a link that does not point to a file of the run` | |
| `the category appears escaped in the EDA report` | |

## Outcomes: bundles and inference

| Pattern | Meaning |
| :--- | :--- |
| `the bundle is not unpickled` | |
| `the bundle pipeline is not used` | |
| `the embedded plugin source is not executed` | |
| `every bundle in the run manifest loads after its SHA-256 check` | |
| `predicting the test partition with the champion bundle reproduces the champion y_pred in the test residuals exactly` | |
| `every bundle deserializes into a dictionary with keys {list}` | |
| `metadata contains run_id, model_name, role, timestamp, config_snapshot, dataset_sha256, target, library_versions and metrics` | |
| `input_schema lists {string} with min_value {number}, max_value {number} and out_of_range_action {string}` | |
| `input_schema lists {string} with categories {list}` | |
| `every {string} in models_dir has a {string} sidecar` | |
| `the sidecar contains the SHA-256 of the bundle bytes` | |
| `the champion bundle config_snapshot equals the base configuration merged with the overrides` | |
| `the champion bundle metadata hitl_overrides_sha256 equals the SHA-256 of the overrides file` | |
| `the champion bundle input_schema has no entry for {string}` | |
| `the champion bundle has a training profile for {string}` | |
| `the bundle input_schema lists only declared raw columns` | |
| `the bundle's plugins entry has the SHA-256 recorded in the run manifest` | |
| `the predictions file has {int} rows` | |
| `the predictions file has {int} rows ordered by row_index` | |
| `the predictions equal the champion y_pred of the test residuals` | |
| `the predictions do not depend on {string}` | |
| `those {int} rows have had_out_of_range true` | |
| `the inference audit reports rows_in {int} and rows_scored {int}` | |
| `the inference audit reports {int} missing values for {string}` | |
| `the inference audit reports {int} out-of-range values for {string} with action {string}` | |
| `the inference audit reports {int} unseen categories for {string}` | |
| `the inference audit reports a PSI (of at least\|below) {number} for {string}` | |
| `the inference audit reports the share of predictions outside the training target range` | |
| `the inference audit lists {string} in its leakage audit` | |
| `the inference audit lists both versions` | |
