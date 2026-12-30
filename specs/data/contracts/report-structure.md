# Report Structure Contract

The three Markdown reports (FR-RPT-01) have fixed sections, in a fixed order, with fixed headings, so readers always find the same information in the same place and tests can check them. Headings below are exact text; numbered sections may not be omitted (a section with nothing to show says so in one sentence).

## Rules common to all reports
* **Format:** GitHub-Flavored Markdown, UTF-8, LF line endings.
* **Title:** `# <Report name> — <project.name>`.
* **Header table** directly under the title, two columns (`Field`, `Value`), rows in this order: `Run ID`, `Stage`, `Generated (UTC)`, `Engine version`, `Config version`, `Config SHA-256`, `Dataset SHA-256`, `HITL overrides SHA-256` (or `none`), `Rows analysed` (EDA) / `Rows used` (training, evaluation).
* **Numbers:** metric values with 4 decimals; percentages with 1 decimal and a `%` sign; counts as integers with thousands separators; `NaN` written as `n/a` with the reason in a footnote.
* **Links:** relative links only, to files of the same run (SEC-08); images use `![<escaped alt text>](<relative path>)`.
* **Escaping:** all data-derived text is escaped (SEC-08).
* **Closing sections**, in this order, at the end of every report:
  * `## Leakage Audit Warning`: one row per leakage notice (`Code`, `Variable`, `Acquisition time`, `Effect`), or "No leakage notices."
  * `## Run Notices`: one row per warning or info code raised by this stage (`Code`, `Severity`, `Count`, `Message`), sorted by severity then code, or "No notices."

## EDA report (`<run_id>-eda-report.md`)
1. `## 1. Summary`: partitions analysed, row and variable counts, the three most important findings.
2. `## 2. Data Quality`: per-variable counts of sentinels, unparseable, infinite, undeclared-category and out-of-range values and the action taken; duplicate and primary-key results; for each categorical variable with labels below `rare_category_min_freq` in the analysed rows, a row `Variable`, `Rare categories`, `Labels` (at most 10, escaped) and `Training action`.
3. `## 3. Missingness Triage`: table `Variable`, `Missing`, `Missing %`, `Recommendation`, sorted by `Missing %` descending.
4. `## 4. Outliers`: table `Variable`, `Composite outliers`, `Outlier %`, `Training action`.
5. `## 5. Target Diagnostics`: skewness, excess kurtosis, zero inflation, normality test and p-value, quantile-bin shares, transform recommendation if any.
6. `## 6. Feature–Target Association`: table `Variable`, `Pearson`, `Spearman`, `Mutual information`, sorted by mutual information descending.
7. `## 7. Collinearity`: flagged pairs (`Variable A`, `Variable B`, `Correlation`) and VIF table, or a statement that VIF was disabled.
8. `## 8. Charts`: one sub-heading per declared chart (`### <chart_slug>`) with the image, or the skip reason.

## Training report (`<run_id>-training-report.md`)
1. `## 1. Decision`: champion name and role, primary metric, baseline score, top-candidate score, lift and threshold, naive score, the promotion sentence.
2. `## 2. HITL Overrides`: table `Key`, `Before`, `After`, or "No HITL overrides were applied."
3. `## 3. Partitioning`: strategy, CV method, row counts per partition or fold, merged bins or fallbacks; for a classification task also the Train+Val rows per class, the positive class and the class weighting, with a sentence that class weights shift the probabilities when they are used.
4. `## 4. Preprocessing`: derived features (name, operation, inputs, inherited acquisition time, invalid values counted), then per variable or derived feature the imputer, scaler or encoder used (including defaults), generated features count, dropped constant features.
5. `## 5. Leaderboard`: table `Rank`, `Model`, `Role`, then mean and std of each metric across folds (or validation score), `Fit status`; naive reference and baseline included; sorted by primary metric.
6. `## 6. Tuning`: per study the trials run, stop reason, best parameters and best score, or "Tuning disabled."
7. `## 7. Persisted Models`: table `File`, `Role`, `SHA-256`.

## Evaluation report (`<run_id>-evaluation-report.md`)
1. `## 1. Summary`: champion, Test primary metric with confidence interval, comparison with the selection score, degradation warning if any.
2. `## 2. Metrics`: table with rows = metric, columns = `Baseline Train+Val`, `Baseline CV`, `Baseline Test`, `Champion Train+Val`, `Champion CV`, `Champion Test`, `Champion Test 95% CI` (confidence level as configured).
3. `## 3. Diagnostic Plots`: the four mandatory plots, in the order of FR-EVL-03.
4. `## 4. Worst Errors`: the `top_n_worst_errors` table.
5. `## 5. Feature Importance`: permutation importance per raw input column (mean ± std), and SHAP summary when enabled.
6. `## 6. Extrapolation`: share of Test predictions outside the training target range.

## Traceability of numbers
Every number in a report is derived from an artifact listed in the run manifest (EDA summary, CV metrics, test residuals, manifest fields). Reports are a view, never the only record. Tests check reports by heading order and by comparing table values with those artifacts.
