# Regression Evaluation Rubric

## Standard Metrics
Models are evaluated on the metrics listed in `evaluation.builtin_metrics` (any of: RMSE, MSE, MAE, Median AE, $R^2$, Adjusted $R^2$, MAPE, sMAPE, Explained Variance, Max Error, Huber) plus any declared custom metrics. Each metric's direction is defined in `specs/behavior/matrices/metric-direction.csv` and its exact formula in `specs/ai/evals/metric-definitions.md`.

## Selection scores
* CV enabled: the mean of the metric across the `n_splits` held-out folds within Train+Val.
* CV disabled: the metric on the Validation partition.
* Test scores are **never** used for ranking or promotion.

## Ranking
1. Rank enabled candidates that fitted successfully by the primary metric, best first, according to its direction.
2. Scores equal after rounding to 6 decimal places are tied; ties are broken by `tie_breaker_metric` with the same rule, and any remaining tie by order of appearance in `modeling.candidates`.

## Champion Promotion Rule
Let $M_{base}$ be the baseline's selection score and $M_{cand}$ the top-ranked candidate's score on the primary metric.

$$
\text{lift\_pct} =
\begin{cases}
100 \cdot \dfrac{M_{base} - M_{cand}}{|M_{base}|} & \text{lower is better} \\[2ex]
100 \cdot \dfrac{M_{cand} - M_{base}}{|M_{base}|} & \text{higher is better}
\end{cases}
$$

The candidate is promoted to champion **only if** `lift_pct >= min_baseline_lift_pct`. The comparison is inclusive.

If $|M_{base}| < 10^{-12}$, the lift is undefined (`lift_pct: null`) and the candidate is promoted only if it is strictly better than the baseline.

Otherwise, or when no candidate fitted, the baseline is retained as champion. Only the top-ranked candidate is compared; lower-ranked candidates are never promoted.

## Sanity and noise signals (do not change the decision)
* **Naive reference (FR-MOD-07):** the training mean (median for `mae`, `median_ae`, `mape`) is scored on the same folds. A champion that does not beat it raises `W-TRN-003`: the features may carry no signal, or preprocessing is broken.
* **CV noise (FR-MOD-05):** with CV enabled, a promotion whose absolute improvement $|M_{cand} - M_{base}|$ is smaller than the standard deviation of the candidate's fold scores raises `W-TRN-004`.
* **Test degradation (FR-EVL-01):** a champion whose Test score is worse than its selection score by more than `degradation_warning_pct` raises `W-EVL-003`.

## Known bias
Tuned candidates are tuned and ranked on the same folds, so their selection scores are optimistically biased compared with the untuned baseline. The bias grows with `n_trials` and shrinks with dataset size. It is accepted for simplicity and mitigated by `min_baseline_lift_pct`; the unbiased estimate is the Test score reported by `evaluate`.

## Worked examples (`min_baseline_lift_pct: 2.0`)

| Metric | $M_{base}$ | $M_{cand}$ | lift_pct | Champion |
| :--- | ---: | ---: | ---: | :--- |
| rmse | 10.00 | 9.70 | 3.00 | candidate |
| rmse | 10.00 | 9.80 | 2.00 | candidate (inclusive) |
| rmse | 10.00 | 9.90 | 1.00 | baseline |
| r2 | 0.50 | 0.52 | 4.00 | candidate |
| r2 | 0.50 | 0.505 | 1.00 | baseline |
| r2 | -0.20 | -0.19 | 5.00 | candidate |
| r2 | 0.00 | 0.01 | undefined | candidate (strictly better) |
