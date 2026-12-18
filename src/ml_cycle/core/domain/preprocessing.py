"""Leakage-safe preprocessing (FR-MOD-02, ADR-001).

``FeatureBuilder`` is the second pipeline step, after ``DerivedFeatures``. On every ``fit`` (the
training rows of one fold, or Train+Val for the final refit) it drops features with at most one
distinct value (W-TRN-005), adds ``<feature>__missing`` indicators for features with missing training
values, and fits a ``ColumnTransformer`` of per-feature imputers, encoders and scalers. Nothing is ever
learned from validation, Test or inference rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 - registers IterativeImputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from ml_cycle.core.domain.features import outlier_bounds

RARE = "__rare__"
FEATURE_KINDS = ("numerical", "categorical", "ordinal", "boolean", "datetime")
DEFAULT_IMPUTATION = {"numerical": "median", "datetime": "median", "categorical": "most_frequent",
                      "ordinal": "most_frequent", "boolean": "most_frequent"}
JOINT_IMPUTERS = ("knn", "iterative")


@dataclass
class FeatureSpec:
    """One column of X before preprocessing: a declared variable or a derived feature output."""

    name: str
    kind: str
    imputation: str
    scaler: str = "none"
    encoding: str = "onehot"
    fill_value: Any = None
    rare_category_min_freq: float | None = None
    categories: list[Any] | None = None  # declared order (ordinal variables)
    extract_features: list[str] = field(default_factory=list)
    derived: bool = False

    def describe(self) -> str:
        parts = [f"imputation={self.imputation}"]
        if self.kind in ("numerical", "datetime", "ordinal"):
            parts.append(f"scaler={self.scaler}")
        if self.kind == "categorical":
            parts.append(f"encoding={self.encoding}")
            if self.rare_category_min_freq:
                parts.append(f"rare_category_min_freq={self.rare_category_min_freq}")
        if self.kind == "datetime":
            parts.append(f"extract={','.join(self.extract_features)}")
        return ", ".join(parts)


# ---------------------------------------------------------------------- small column transformers
class _Columnwise(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Base for transformers that keep their input column names."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> _Columnwise:
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return self.feature_names_in_


class ToFloat(_Columnwise):
    """Numeric view of numerical, boolean and derived ordinal columns (missing → NaN)."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.apply(lambda s: pd.to_numeric(s.astype(object).where(s.notna(), np.nan), errors="coerce")).astype(float)


class OrdinalCodes(_Columnwise):
    """Codes 0..k-1 in the declared category order; unknown values become missing."""

    def __init__(self, categories: list[Any] | None = None) -> None:
        self.categories = categories

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        lookup = {str(c): float(i) for i, c in enumerate(self.categories or [])}
        return X.apply(lambda s: s.map(lambda v: lookup.get(str(v), np.nan) if pd.notna(v) else np.nan)).astype(float)


class Winsorizer(_Columnwise):
    """Clip each column to the composite outlier bounds learned on the training rows (FR-EDA-02)."""

    def __init__(self, outlier_cfg: dict[str, Any] | None = None) -> None:
        self.outlier_cfg = outlier_cfg

    def fit(self, X: pd.DataFrame, y: Any = None) -> Winsorizer:
        super().fit(X, y)
        self.bounds_ = {c: outlier_bounds(X[c].to_numpy(dtype=float), self.outlier_cfg or {}) for c in X.columns}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.apply(lambda s: s.clip(*self.bounds_[s.name]))


class DatetimeParts(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """``<variable>__<part>`` columns extracted from one datetime column."""

    def __init__(self, parts: list[str] | None = None) -> None:
        self.parts = parts

    def fit(self, X: pd.DataFrame, y: Any = None) -> DatetimeParts:
        self.column_ = str(X.columns[0])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        t = pd.to_datetime(X.iloc[:, 0], utc=True)
        out = {}
        for part in self.parts or []:
            if part.endswith(("_sin", "_cos")):
                base, fn = part.rsplit("_", 1)
                period = {"month": 12, "dayofweek": 7, "hour": 24}[base]
                raw = getattr(t.dt, base) - (1 if base == "month" else 0)
                out[part] = (np.sin if fn == "sin" else np.cos)(2 * np.pi * raw / period)
            elif part == "is_weekend":
                out[part] = (t.dt.dayofweek >= 5).astype(float).where(t.notna())
            elif part == "quarter":
                out[part] = t.dt.quarter
            else:
                out[part] = getattr(t.dt, part)
        frame = pd.DataFrame(out, index=X.index).astype(float)
        frame.columns = [f"{self.column_}__{p}" for p in frame.columns]
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray([f"{self.column_}__{p}" for p in self.parts or []], dtype=object)


class CategoryCleaner(_Columnwise):
    """Impute categories and group rare ones (frequency below ``min_freq`` in the training rows)."""

    def __init__(self, imputation: str = "most_frequent", fill_value: Any = None, min_freq: float | None = None) -> None:
        self.imputation = imputation
        self.fill_value = fill_value
        self.min_freq = min_freq

    @staticmethod
    def _text(s: pd.Series) -> pd.Series:
        return s.astype(object).map(lambda v: str(v) if pd.notna(v) else None)

    def fit(self, X: pd.DataFrame, y: Any = None) -> CategoryCleaner:
        super().fit(X, y)
        self.fill_: dict[str, str] = {}
        self.keep_: dict[str, set[str]] = {}
        for column in X.columns:
            text = self._text(X[column])
            counts = text.value_counts(dropna=True)
            if self.imputation == "constant":
                self.fill_[column] = str(self.fill_value)
            else:
                self.fill_[column] = str(counts.index[0]) if len(counts) else "MISSING"
            filled = text.fillna(self.fill_[column])
            shares = filled.value_counts(normalize=True)
            self.keep_[column] = set(shares.index if not self.min_freq else shares[shares >= self.min_freq].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for column in X.columns:
            filled = self._text(X[column]).fillna(self.fill_[column])
            out[column] = filled.where(filled.isin(self.keep_[column]), RARE)
        return pd.DataFrame(out, index=X.index)


class FrequencyEncoder(_Columnwise):
    """Training-row share of each category; unseen categories map to 0 (FR-MOD-02)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> FrequencyEncoder:
        super().fit(X, y)
        self.shares_ = {c: X[c].value_counts(normalize=True).to_dict() for c in X.columns}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.apply(lambda s: s.map(self.shares_[s.name]).astype(float).fillna(0.0))


class MissingFlag(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """``<feature>__missing`` = 1 where the raw value is missing."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> MissingFlag:
        self.column_ = str(X.columns[0])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({f"{self.column_}__missing": X.iloc[:, 0].isna().astype(float)}, index=X.index)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray([f"{self.column_}__missing"], dtype=object)


def _scaler(name: str) -> Any:
    return {"standard": StandardScaler(), "robust": RobustScaler(), "minmax": MinMaxScaler(),
            "power": PowerTransformer(method="yeo-johnson"), "none": "passthrough"}[name]


def _imputer(spec: FeatureSpec) -> SimpleImputer:
    if spec.imputation == "constant":
        return SimpleImputer(strategy="constant", fill_value=float(spec.fill_value))
    strategy = spec.imputation if spec.imputation in ("mean", "median", "most_frequent") else "median"
    return SimpleImputer(strategy=strategy, keep_empty_features=True)


def _numeric_steps(spec: FeatureSpec, winsorize: dict[str, Any] | None) -> list[tuple[str, Any]]:
    steps: list[tuple[str, Any]] = [("float", ToFloat())]
    if spec.kind == "datetime":
        steps = [("parts", DatetimeParts(spec.extract_features))]
    elif spec.kind == "ordinal" and not spec.derived:
        steps = [("codes", OrdinalCodes(spec.categories))]
    if winsorize is not None and spec.kind == "numerical":
        steps.append(("winsorize", Winsorizer(winsorize)))
    steps.append(("impute", _imputer(spec)))
    if spec.kind != "boolean":
        steps.append(("scale", _scaler(spec.scaler)))
    return steps


def onehot_name(feature: str, category: Any) -> str:
    """One-hot column name ``<variable>__<category>`` (module level so bundles can be pickled)."""
    return f"{feature}__{category}"


def _categorical_steps(spec: FeatureSpec, random_state: int, target_type: str) -> list[tuple[str, Any]]:
    steps: list[tuple[str, Any]] = [("clean", CategoryCleaner(spec.imputation, spec.fill_value,
                                                              spec.rare_category_min_freq))]
    if spec.encoding == "target":
        steps.append(("encode", TargetEncoder(target_type=target_type, random_state=random_state)))
    elif spec.encoding == "frequency":
        steps.append(("encode", FrequencyEncoder()))
    else:
        steps.append(("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                              feature_name_combiner=onehot_name)))
    return steps


class FeatureBuilder(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Build and fit the per-feature ``ColumnTransformer`` from the training rows only.

    Args:
        specs: The feature columns of X, in order.
        add_missing_indicators: Add ``<feature>__missing`` for features with missing training values.
        winsorize: Outlier configuration when ``training_action`` is ``winsorize``, else None.
        random_state: Seed for target encoding's internal cross-fitting.
        target_type: Kind of target for target encoding, as scikit-learn's ``TargetEncoder`` names it.
    """

    def __init__(self, specs: list[FeatureSpec] | None = None, add_missing_indicators: bool = False,
                 winsorize: dict[str, Any] | None = None, random_state: int = 0,
                 target_type: str = "continuous") -> None:
        self.specs = specs
        self.add_missing_indicators = add_missing_indicators
        self.winsorize = winsorize
        self.random_state = random_state
        self.target_type = target_type

    def fit(self, X: pd.DataFrame, y: Any = None) -> FeatureBuilder:
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **_: Any) -> pd.DataFrame:
        specs = list(self.specs or [])
        self.dropped_constant_ = [s.name for s in specs if X[s.name].nunique(dropna=True) <= 1]
        kept = [s for s in specs if s.name not in self.dropped_constant_]
        self.missing_in_training_ = [s.name for s in kept if X[s.name].isna().any()]
        transformers: list[tuple[str, Any, list[str]]] = []
        self.step_of_: dict[str, str] = {}  # feature -> ColumnTransformer step that fits it
        joint = {m: [s for s in kept if s.kind == "numerical" and s.imputation == m] for m in JOINT_IMPUTERS}
        for index, spec in enumerate(kept):  # step names are positional: feature names may contain "__"
            if spec.kind == "numerical" and spec.imputation in JOINT_IMPUTERS:
                continue
            steps = (_categorical_steps(spec, self.random_state, self.target_type) if spec.kind == "categorical"
                     else _numeric_steps(spec, self.winsorize))
            transformers.append((f"feature_{index}", Pipeline(steps), [spec.name]))
            self.step_of_[spec.name] = f"feature_{index}"
        for method, group in joint.items():
            if group:
                imputer = KNNImputer() if method == "knn" else IterativeImputer(random_state=self.random_state)
                scalers = ColumnTransformer([(f"scale_{i}", _scaler(s.scaler), [s.name]) for i, s in enumerate(group)],
                                            verbose_feature_names_out=False)
                steps = [("float", ToFloat())] + ([("winsorize", Winsorizer(self.winsorize))] if self.winsorize else [])
                steps += [("impute", imputer), ("scale", scalers)]
                transformers.append((f"joint_{method}", Pipeline(steps), [s.name for s in group]))
                self.step_of_.update({s.name: f"joint_{method}" for s in group})
        if self.add_missing_indicators:
            transformers += [(f"missing_{i}", MissingFlag(), [name]) for i, name in enumerate(self.missing_in_training_)]
        self.column_transformer_ = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
        self.column_transformer_.set_output(transform="pandas")
        out = self.column_transformer_.fit_transform(X, y)
        self.feature_names_out_ = list(out.columns)
        return out.astype(float)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.column_transformer_.transform(X).astype(float)

    def fitted(self, feature: str) -> Any:
        """The fitted sub-pipeline that preprocesses ``feature`` (for audits and tests)."""
        return self.column_transformer_.named_transformers_[self.step_of_[feature]]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)


def feature_specs(cfg: dict[str, Any], derived_columns: list[tuple[str, str, dict[str, Any]]],
                  excluded: set[str]) -> list[FeatureSpec]:
    """Feature columns of X: eligible declared variables then derived outputs, options defaulted (FR-CFG-04)."""
    specs = []
    for var in cfg["variables"]:
        if not is_feature(var) or var["name"] in excluded or var.get("exclude_from_training"):
            continue
        spec = _spec(var["name"], var["type"], var)
        if spec.imputation != "drop" and (spec.kind != "datetime" or spec.extract_features):
            specs.append(spec)
    for name, kind, source in derived_columns:
        if source["name"] in excluded or source.get("exclude_from_training"):
            continue
        spec = _spec(name, kind, source, derived=True)
        if spec.imputation != "drop":
            specs.append(spec)
    return specs


def _spec(name: str, kind: str, options: dict[str, Any], derived: bool = False) -> FeatureSpec:
    return FeatureSpec(
        name=name, kind=kind, imputation=options.get("imputation") or DEFAULT_IMPUTATION[kind],
        scaler=options.get("scaler") or "none", encoding=options.get("encoding") or "onehot",
        fill_value=options.get("fill_value"), rare_category_min_freq=options.get("rare_category_min_freq"),
        categories=options.get("categories"), extract_features=list(options.get("extract_features", [])),
        derived=derived)


def is_feature(var: dict[str, Any]) -> bool:
    """Independent variables of a feature type that the leakage rules keep in X (FR-ING-02)."""
    return (var["dependency"] == "independent" and var["type"] in FEATURE_KINDS
            and var["acquisition_time"] != "after_target")
