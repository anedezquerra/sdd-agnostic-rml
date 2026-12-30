# Custom Metric Plugin Contract

## Location
`paths.custom_metrics_module` is a relative path to a single Python file that resolves inside the project root after symlink resolution (SEC-02, `E-SEC-001`). Its SHA-256 is recorded in the run manifest.

## Function contract
Each entry of `evaluation.custom_metrics` names a module-level function:

```python
import numpy as np

def asymmetric_underprediction_penalty(
    y_true: np.ndarray, y_pred: np.ndarray, *, under_weight: float = 2.0, over_weight: float = 1.0
) -> float:
    """Mean absolute error with under-predictions weighted more heavily."""
    residual = y_true - y_pred
    weights = np.where(residual > 0, under_weight, over_weight)
    return float(np.mean(weights * np.abs(residual)))
```

* **Inputs:** `y_true` and `y_pred` are 1-D `float64` arrays of equal length ≥ 1 on the **original target scale**, with no NaN. The configured `kwargs` are passed as keyword arguments. For a binary task both arrays hold labels, 1.0 for the positive class and 0.0 for the other, with `y_pred` decided at the threshold 0.5.
* **Output:** a finite Python `float` (or numpy scalar convertible to one).
* **Direction:** declared by `greater_is_better` in the configuration; the function must not negate its result.
* **Purity:** deterministic, no I/O, no global state, no mutation of its inputs. Module import must have no side effects beyond definitions.

## Validation (in the `validate` stage)
| Check | Error |
| :--- | :--- |
| Path resolves outside the project root | `E-SEC-001` |
| File missing or import raises | `E-PLG-001` |
| Function name not defined in the module, or not callable | `E-PLG-002` |
| `inspect.signature(fn).bind(y_true, y_pred, **kwargs)` fails | `E-PLG-003` |
| `custom:<name>` used as a selection metric but not declared | `E-CFG-009` |

## Runtime failures
An exception, a non-scalar, or a non-finite return value is `W-PLG-001` (reported as `NaN`) for metrics used only in reports, and `E-PLG-004` when the metric is the `primary_metric` or `tie_breaker_metric`.
