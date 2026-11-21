# ADR 001: Leakage-Safe Preprocessing via ColumnTransformer

## Status
Accepted

## Context
Applying transformations (scaling, imputation, encoding) globally to the entire dataset prior to splitting introduces data leakage (e.g., test set data influencing the training set's mean calculation).

## Decision
All stateful transformations MUST be encapsulated within a scikit-learn `Pipeline` and `ColumnTransformer`. Imputers, encoders, and scalers will ONLY be `fit()` on training folds and `transform()` on validation/test folds.

## Consequences
*   Prevents data leakage.
*   Simplifies deployment, as the entire preprocessing logic is serialized with the model.
