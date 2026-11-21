# ADR 007: Fix the Holdout Partition Before EDA

## Status
Accepted (supersedes the "EDA on the full dataset" scope of specification 2.1)

## Context
In specification 2.1 the `eda` stage analysed the full validated dataset, and partitions were created later in `train`. A reviewer therefore saw the Test set's target distribution, outliers and feature–target associations before choosing HITL overrides (imputation, exclusions, outlier treatment). That is a human leakage channel: decisions tuned on what the Test set looks like make the Test estimate optimistic, even though no statistic is passed to the code.

Late partitioning had a second weakness: data-dependent checks that need the training rows (categorical cardinality for onehot encoding, stratification bins) could only fail deep inside `train`, after EDA and review time had been spent.

## Decision
1. Partitions (Train, Validation or CV folds, Test) are created at the **end of `validate`**, immediately after the validated snapshot, and persisted with the run's `run_id`.
2. `eda` analyses **Train+Val rows only** by default. `analytic_eda.include_test_rows: true` restores full-dataset EDA and raises `W-LEAK-002`, which appears in every report's Leakage Audit Warning.
3. The Test partition is never read again until `evaluate`.
4. Checks that depend on Train+Val rows (for example `E-ING-012` cardinality, `E-PRT-001` empty partitions, `W-PRT-004` bin fallback) run in `validate`, so they fail before any EDA or review work.
5. Partitioning settings remain outside the HITL allow-list, and the base configuration cannot change within a run (ADR-005), so partitions are immutable for the life of a run.

## Consequences
* The Test estimate is protected from both code-level and reviewer-level leakage.
* `validate` now writes partition files and takes slightly longer.
* EDA statistics describe 80% (by default) of the data; for small datasets the report states the analysed row count so reviewers can judge stability.
* Feature scenarios that run `train` still see the same partitions, because a new `train` run executes `validate` first.
