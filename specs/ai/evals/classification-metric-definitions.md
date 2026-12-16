# Classification Metric Definitions

Exact formulas for the classification metrics decided in ADR-010. **Not available yet:** contract 2.6 accepts only the regression metrics of `specs/ai/evals/metric-definitions.md`. The metric names below enter the configuration schema and `specs/behavior/matrices/metric-direction.csv` with the contract version that implements them. Implementations must reproduce the worked examples to 6 decimal places.

## Notation
* $K$ classes in the fixed class order of ADR-010. $y_i$ is the observed class and $\hat{y}_i$ the predicted class of row $i$.
* $p_{ik}$ is the predicted probability of class $k$; in binary tasks $p_i$ is the probability of the positive class and $\hat{y}_i$ is positive when $p_i \ge t$, with $t$ the decision threshold. In multi-class tasks $\hat{y}_i$ is the class with the highest probability, ties going to the first class.
* $w_i$ sample weight: the declared `sample_weight` variable, or $w_i = 1$ when none is declared. Class weights used in training never enter a metric. $W = \sum_i w_i$.
* $TP$, $FP$, $FN$, $TN$ are **sums of weights**, for the positive class or, with an index, for class $k$ against all others.

## Definitions

| Metric | Tasks | Better | Formula | Undefined when (→ `NaN`) |
| :--- | :--- | :--- | :--- | :--- |
| `accuracy` | binary, multi-class | higher | $\frac{1}{W}\sum_i w_i [\hat{y}_i = y_i]$ | never |
| `balanced_accuracy` | binary, multi-class | higher | mean over classes of $TP_k / (TP_k + FN_k)$ | a class has no observed rows |
| `precision` | binary | higher | $TP / (TP + FP)$, 0 when no row is predicted positive | never |
| `recall` | binary | higher | $TP / (TP + FN)$ | no observed positive rows |
| `f1` | binary | higher | $2TP / (2TP + FP + FN)$ | no observed positive rows |
| `precision_macro` | multi-class | higher | mean over classes of $TP_k / (TP_k + FP_k)$, a class never predicted counts as 0 | a class has no observed rows |
| `f1_macro` | multi-class | higher | mean over classes of $2TP_k / (2TP_k + FP_k + FN_k)$ | a class has no observed rows |
| `f1_weighted` | multi-class | higher | the same per-class values, averaged with the observed class weight $(TP_k + FN_k) / W$ | never |
| `mcc` | binary, multi-class | higher | Matthews correlation (below), 0 when only one class is predicted | only one class is observed |
| `roc_auc` | binary | higher | weighted probability that a random positive row scores above a random negative row, ties counting one half | only one class is observed |
| `roc_auc_macro` | multi-class | higher | mean over classes of the one-against-the-rest `roc_auc` of $p_{ik}$ | a class has no observed rows |
| `pr_auc` | binary | higher | average precision: $\sum_j (R_j - R_{j-1}) P_j$ over the distinct values of $p$ in descending order, with $P_j$, $R_j$ the precision and recall at threshold $p_j$ and $R_0 = 0$ | no observed positive rows |
| `pr_auc_macro` | multi-class | higher | mean over classes of the one-against-the-rest `pr_auc` of $p_{ik}$ | a class has no observed rows |
| `log_loss` | binary, multi-class | lower | $-\frac{1}{W}\sum_i w_i \ln p_{i,y_i}$, probabilities clipped to $[\epsilon, 1 - \epsilon]$ with $\epsilon = 2^{-52}$ | never |
| `brier` | binary | lower | $\frac{1}{W}\sum_i w_i (p_i - [y_i\ \text{positive}])^2$ | never |
| `brier_multiclass` | multi-class | lower | $\frac{1}{W}\sum_i w_i \sum_k (p_{ik} - [y_i = k])^2$ | never |

For `mcc`, let $s$ be the weight of correctly classified rows, $t_k = TP_k + FN_k$ the observed and $q_k = TP_k + FP_k$ the predicted weight of class $k$:

$$\text{mcc} = \frac{sW - \sum_k q_k t_k}{\sqrt{(W^2 - \sum_k q_k^2)(W^2 - \sum_k t_k^2)}}$$

## Why some zero denominators count as 0
A model that never predicts the positive class has no defined precision in the strict sense. Reporting `NaN` would stop model selection (`E-TRN-002`) because of one weak candidate, so these cases score 0, the worst `precision` and the no-skill value of `mcc`. Cases caused by the **data** (a class with no observed rows) stay undefined: no model could be scored fairly on them, and the class check of ADR-010 section 4 should have stopped the run.

## Choosing a primary metric
* `pr_auc`, `roc_auc`, `log_loss` and `brier` (and their multi-class forms) do not depend on the threshold, so they compare models rather than thresholds. Prefer them for selection.
* `pr_auc` is the recommended primary metric for binary tasks: with a rare positive class, `roc_auc` and `accuracy` can look good while most alarms are false. Its no-skill value is the share of positive rows, so it cannot be compared between datasets with different shares.
* `log_loss` is the recommended primary metric for multi-class tasks. It rewards honest probabilities and punishes confident mistakes; class weights in training make it worse.
* `accuracy` is fine in a report and a poor primary metric for imbalanced classes.
* `brier` ranges over [0, 1] and `brier_multiclass` over [0, 2], which is why they have different names.

## Worked example: binary
Inputs: $y = [1, 0, 1, 1, 0, 0]$ (1 = positive), $p = [0.9, 0.4, 0.35, 0.8, 0.7, 0.1]$, $t = 0.5$. Weighted case: $w = [1, 2, 1, 1, 1, 1]$.

| Metric | Unweighted | Weighted |
| :--- | ---: | ---: |
| `accuracy` | 0.666667 | 0.714286 |
| `balanced_accuracy` | 0.666667 | 0.708333 |
| `precision` | 0.666667 | 0.666667 |
| `recall` | 0.666667 | 0.666667 |
| `f1` | 0.666667 | 0.666667 |
| `mcc` | 0.333333 | 0.416667 |
| `roc_auc` | 0.777778 | 0.750000 |
| `pr_auc` | 0.866667 | 0.833333 |
| `log_loss` | 0.533081 | 0.529902 |
| `brier` | 0.188750 | 0.184643 |

## Worked example: multi-class
Inputs, with classes A, B, C: $y = [A, A, B, B, C, C]$ and the probabilities below. Weighted case: $w = [1, 2, 1, 1, 1, 1]$.

| Row | $p_A$ | $p_B$ | $p_C$ |
| :--- | ---: | ---: | ---: |
| 1 | 0.7 | 0.2 | 0.1 |
| 2 | 0.4 | 0.5 | 0.1 |
| 3 | 0.2 | 0.6 | 0.2 |
| 4 | 0.3 | 0.4 | 0.3 |
| 5 | 0.1 | 0.3 | 0.6 |
| 6 | 0.5 | 0.1 | 0.4 |

| Metric | Unweighted | Weighted |
| :--- | ---: | ---: |
| `accuracy` | 0.666667 | 0.571429 |
| `balanced_accuracy` | 0.666667 | 0.611111 |
| `precision_macro` | 0.722222 | 0.666667 |
| `f1_macro` | 0.655556 | 0.577778 |
| `f1_weighted` | 0.655556 | 0.552381 |
| `mcc` | 0.522233 | 0.400892 |
| `roc_auc_macro` | 0.916667 | 0.877778 |
| `pr_auc_macro` | 0.888889 | 0.861111 |
| `log_loss` | 0.687866 | 0.720498 |
| `brier_multiclass` | 0.403333 | 0.434286 |

The contract test `tests/contract/test_classification_metrics.py` recomputes both tables with scikit-learn.
