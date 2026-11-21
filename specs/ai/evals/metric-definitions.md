# Metric Definitions

Exact formulas for every built-in metric (FR-EVL-04). Implementations must reproduce the worked example below to 6 decimal places. Direction and primary-metric eligibility are in `specs/behavior/matrices/metric-direction.csv`.

## Notation
* $y_i$ observed target, $\hat{y}_i$ prediction, both on the **original target scale**; residual $r_i = y_i - \hat{y}_i$.
* $w_i$ sample weight: the declared `sample_weight` variable, or $w_i = 1$ when none is declared. $W = \sum_i w_i$.
* Weighted mean: $\langle v \rangle = \frac{1}{W}\sum_i w_i v_i$. Weighted variance: $\operatorname{Var}_w(v) = \langle (v - \langle v \rangle)^2 \rangle$.
* $n$ rows, $p$ columns of the transformed feature matrix.

## Definitions

| Metric | Formula | Undefined when (→ `NaN`, `W-EVL-006`) | Notes |
| :--- | :--- | :--- | :--- |
| `mse` | $\langle r^2 \rangle$ | never | |
| `rmse` | $\sqrt{\text{mse}}$ | never | |
| `mae` | $\langle \lvert r \rvert \rangle$ | never | |
| `median_ae` | weighted lower median of $\lvert r_i \rvert$: the smallest $\lvert r \rvert$ whose cumulative weight (sorted ascending) reaches $W/2$ | never | Equals scikit-learn's `median_absolute_error` when unweighted. |
| `r2` | $1 - \dfrac{\sum w_i r_i^2}{\sum w_i (y_i - \langle y \rangle)^2}$ | $\operatorname{Var}_w(y) = 0$ | Can be negative. |
| `adjusted_r2` | $1 - (1 - R^2)\dfrac{n - 1}{n - p - 1}$ | $n \le p + 1$ (`W-EVL-005`) or `r2` undefined | |
| `explained_variance` | $1 - \dfrac{\operatorname{Var}_w(r)}{\operatorname{Var}_w(y)}$ | $\operatorname{Var}_w(y) = 0$ | Differs from `r2` when residuals have non-zero mean. |
| `mape` | $100 \cdot \dfrac{\sum_{y_i \ne 0} w_i \lvert r_i \rvert / \lvert y_i \rvert}{\sum_{y_i \ne 0} w_i}$ | every $y_i = 0$ | Rows with $y_i = 0$ are excluded and counted (`W-EVL-001`). **Differs from scikit-learn**, which divides by a tiny epsilon instead. |
| `smape` | $100 \cdot \left\langle \dfrac{2\lvert r_i \rvert}{\lvert y_i \rvert + \lvert \hat{y}_i \rvert} \right\rangle$, a term with zero denominator counts as 0 | never | Range [0, 200]. This is the "symmetric, 0–200" variant. |
| `max_error` | $\max_i \lvert r_i \rvert$ | never | Never weighted. |
| `huber` | $\langle h(r) \rangle$, $h(r) = \tfrac{1}{2} r^2$ if $\lvert r \rvert \le \delta$, else $\delta(\lvert r \rvert - \tfrac{1}{2}\delta)$ | never | $\delta$ = `evaluation.huber_delta` (target units, default 1.0). Scale-dependent: set $\delta$ to a meaningful error size for the target. |

## Where metrics are undefined during selection
If the `primary_metric` or `tie_breaker_metric` is undefined on any CV fold or on the validation set (for example `r2` on a fold whose target is constant), selection cannot proceed: `E-TRN-002`. Outside selection, undefined metrics are reported as `NaN` with `W-EVL-006`.

## Bootstrap
Confidence intervals resample rows with replacement (each resample keeps the rows' weights) and recompute the metric with the same formula; resamples on which the metric is undefined are skipped and counted in the report.

## Worked example
Inputs: $y = [3, 0, 2, 7, 4]$, $\hat{y} = [2.5, 0.5, 2, 8, 3]$, $p = 2$, $\delta = 1.0$. Weighted case: $w = [1, 2, 1, 1, 1]$.

| Metric | Unweighted | Weighted |
| :--- | ---: | ---: |
| `mse` | 0.500000 | 0.458333 |
| `rmse` | 0.707107 | 0.677003 |
| `mae` | 0.600000 | 0.583333 |
| `median_ae` | 0.500000 | 0.500000 |
| `r2` | 0.906716 | 0.922170 |
| `adjusted_r2` | 0.813433 | 0.844340 |
| `explained_variance` | 0.906716 | 0.923349 |
| `mape` | 13.988095 | 13.988095 |
| `smape` | 52.017316 | 76.681097 |
| `max_error` | 1.000000 | 1.000000 |
| `huber` | 0.250000 | 0.229167 |

`mape` excludes the row with $y = 0$ (one row, `W-EVL-001`); because the excluded row is the only one with weight 2, both columns agree. `smape` counts that row as $2 \cdot 0.5 / 0.5 = 2$ (200%), which is why it is large. The `mse`, `mae`, `median_ae` (unweighted), `r2`, `explained_variance` and `max_error` values were cross-checked against scikit-learn 1.9.
