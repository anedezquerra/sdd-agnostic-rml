# Feature Plugin Contract

Project-specific feature transformers (ADR-009, FR-FE-04). A plugin is a class in the single Python module named by `feature_engineering.plugins_module`, referenced from a derived feature with `operation: plugin`.

## Location and loading
* `plugins_module` is a relative path that resolves inside the project root after symlink resolution (SEC-02, `E-SEC-001`).
* The module is imported in `validate`; an import failure is `E-PLG-005`; a declared `plugin_class` missing from it is `E-PLG-006`.
* The module source and SHA-256 are embedded in every model bundle and recorded in the run manifest; bundles load plugins from that embedded copy (ADR-009).
* The module may import only the Python standard library, numpy, pandas, scipy and scikit-learn, so bundles stay loadable in a standard engine environment.

## Class interface
```python
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class GroupDeviation(BaseEstimator, TransformerMixin):
    """Value minus the training mean of its group."""

    def __init__(self, min_count: int = 1) -> None:
        self.min_count = min_count

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "GroupDeviation":
        value, group = X.columns
        stats = X.groupby(group, observed=True)[value].agg(["mean", "count"])
        self.overall_mean_ = float(X[value].mean())
        self.group_means_ = stats.loc[stats["count"] >= self.min_count, "mean"].to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        value, group = X.columns
        means = X[group].map(self.group_means_).astype(float).fillna(self.overall_mean_)
        return pd.DataFrame({"deviation": X[value] - means}, index=X.index)
```

Requirements:
1. **Constructor:** takes only the keyword arguments given in the derived feature's `params`, stores them unchanged as attributes (scikit-learn convention), does no computation. `params` that cannot be bound are `E-PLG-007`.
2. **`fit(X, y=None)`:** `X` is a `pandas.DataFrame` with exactly the declared `inputs` columns, in declared order, holding **training rows only**. `y` is the training target on the original scale if the derived feature declares `uses_target: true`, otherwise `None`. Returns `self`. All learned state lives in attributes ending in `_`.
3. **`transform(X)`:** receives the same columns for any partition or inference batch and never receives the target. Returns a `DataFrame` (or 2-D array) with the same number of rows, in the same order, and exactly one column per declared `outputs` entry, in that order. Numerical outputs must be numeric; `NaN` is allowed (imputed later), infinite values are converted to missing and counted (`W-FE-001`).
4. **Deterministic:** the same fitted transformer applied twice to the same rows returns identical values; any randomness must use a seed received through `params`.
5. **Serializable:** a fitted instance must survive `joblib.dump` / `joblib.load` and produce identical output afterwards.
6. **Pure:** no file, network or global-state access; no mutation of `X`.

A class without `fit` and `transform`, or not a scikit-learn estimator (no `get_params`), is `E-PLG-007`.

## Verification by the engine
| When | Check | Failure |
| :--- | :--- | :--- |
| `validate` | module path, import, class present, interface and `params` binding | `E-SEC-001`, `E-PLG-005`, `E-PLG-006`, `E-PLG-007` |
| `train`, first fit | output row count, column count, numeric types for numerical outputs | `E-FE-001` |
| `train`, first fit | `transform` called twice on the training rows gives identical output | `E-FE-002` |
| `train`, final refit | fitted transformer round-trips through joblib with identical output | `E-FE-003` |

A plugin failure stops training (`E-FE-*`), because every model shares the same derived features.

## Naming
Each plugin output becomes a feature named `<derived feature name>__<output>`, for example `pressure_vs_tier__deviation`. Names must not collide with declared variables or other generated names (`E-CFG-007`).
