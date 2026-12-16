# Synthetic Regression Dataset Contract

Every feature scenario that mentions "the synthetic regression dataset" uses data produced by one deterministic generator, so tests are reproducible and their expected values can be derived. The generator is test infrastructure at `tests/fixtures/generators/synthetic.py` and must satisfy this contract (`tests/unit/test_synthetic_generator.py`).

## Signature

```python
def make_synthetic_regression(
    n_rows: int = 1000,
    n_groups: int = 50,
    random_state: int = 42,
    *,
    defects: Mapping[str, Any] | None = None,
) -> pandas.DataFrame: ...
```

The same arguments must always return an identical frame (byte-identical when written to CSV with the reference `csv_options`).

## Columns (match the reference configuration)

| Column | Type | Generation |
| :--- | :--- | :--- |
| `record_id` | string, unique | `"R-000001"` … zero-padded row number |
| `event_timestamp` | datetime string `%Y-%m-%d %H:%M:%S` | strictly increasing, one per hour from `2024-01-01 00:00:00` |
| `entity_group_id` | string | `"G-001"` … `"G-<n_groups>"`, assigned round-robin |
| `sensor_temp_c` | float | Normal(40, 15) clipped to [−50, 150] |
| `near_event_pressure` | float | Uniform(50, 450) |
| `service_tier` | string | basic / standard / premium / enterprise with probabilities 0.4 / 0.3 / 0.2 / 0.1 |
| `region_code` | string | 8 codes `"R1"`…`"R8"`, uniform |
| `post_inspection_notes` | string | `"note-"` + row number |
| `target_yield` | float | see below |

**Ground truth.** With tier index $t \in \{0,1,2,3\}$, region index $r \in \{1..8\}$, hour $h$:

$$y = 500 + 12\,\text{temp} + 1.5\,\text{pressure} + 150\,t + 20\,r + 80 \sin(2\pi h/24) + \varepsilon,\quad \varepsilon \sim N(0, 60)$$

clipped to [0, 10000]. A correctly working pipeline therefore reaches a Test $R^2$ well above the naive reference, which gives scenarios a meaningful baseline.

## Defect switches (`defects` mapping)
Each switch modifies the clean frame deterministically (rows chosen with the same `random_state`):

| Key | Value | Effect |
| :--- | :--- | :--- |
| `missing` | `{column: pct}` | Set `pct`% of the column to empty |
| `sentinels` | `{column: (token, count)}` | Write a raw sentinel token into `count` rows |
| `out_of_range` | `{column: (value, count)}` | Write `value` into `count` rows |
| `unparseable` | `{column: (token, count)}` | Write a non-parseable token |
| `infinite` | `{column: count}` | Write `inf` / `-inf` alternately |
| `exact_duplicates` | `count` | Repeat one row `count` extra times |
| `duplicate_keys` | `count` | Give `count` distinct rows the same `record_id` |
| `leak_copy` | column name | Add a column equal to `target_yield` |
| `near_copy` | `(source, new_name, noise_sd)` | Add `source` plus Gaussian noise |
| `extra_column` | name | Add an undeclared constant column |
| `constant` | column | Overwrite the column with a single value |
| `zero_target_pct` | pct | Set `pct`% of targets to 0 |
| `skew_target` | bool | Replace the target with a log-normal transform of the clean target |

## Inference variant
`make_inference_frame(n_rows, random_state, drift: Mapping[str, float] | None = None)` returns the same columns without `target_yield`; `drift` shifts a numerical column's mean by the given number of training standard deviations (used for PSI scenarios).

## Classification variant
For the classification tasks of ADR-010. `make_synthetic_classification(n_rows=1000, n_groups=50, random_state=42)` returns the clean regression frame with `target_yield` replaced by two class columns, so one frame serves binary, multi-class and multi-target tests:

| Column | Type | Generation |
| :--- | :--- | :--- |
| `inspection_result` | string | `"fail"` (the positive class, roughly a quarter of the rows) or `"pass"` |
| `quality_grade` | string | `"A"`, `"B"` or `"C"`, every class above 15% of the rows |

**Ground truth.** With $y$ the regression target of the same row and $z = (y - 1595) / 306$ (its approximate mean and standard deviation):
* $P(\text{fail}) = 1 / (1 + e^{-(2.5z - 2.2)})$;
* $P(\text{grade})$ is the softmax of $-2z$ for A, $0.5$ for B and $2z - 0.8$ for C.

Labels are drawn from these probabilities with `random_state + 2`. They are noisy on purpose: the best possible model is good but not perfect (ROC AUC of the true probabilities about 0.9 for `inspection_result`), so a test can tell a working model from a leaking one. The two labels depend on the same $z$, so each is informative about the other, which is what the rule "a target is never a feature of another target" has to withstand.
