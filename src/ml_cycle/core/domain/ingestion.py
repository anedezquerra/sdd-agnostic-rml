"""Ingestion and variable governance (spec §4, FR-ING-01…09). Pure transformations on data frames."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ml_cycle.core.domain.task import task_for
from ml_cycle.shared.errors import Notices, PipelineError

TRUE_TOKENS = {"true", "t", "yes", "y", "1"}
FALSE_TOKENS = {"false", "f", "no", "n", "0"}
AWARE_RE = r"(?:Z|[+-]\d{2}:?\d{2})$"


@dataclass
class IngestionSummary:
    """Per-variable and dataset-level counts reported by validate and shown in the EDA Data Quality section.

    ``out_of_range_rows`` flags, per bounded variable, which rows of the validated snapshot held a value
    outside ``[min_value, max_value]`` before the out-of-range action was applied.
    """

    missing: dict[str, int] = field(default_factory=dict)
    out_of_range: dict[str, int] = field(default_factory=dict)
    sentinels: dict[str, int] = field(default_factory=dict)
    unparseable: dict[str, int] = field(default_factory=dict)
    infinite: dict[str, int] = field(default_factory=dict)
    undeclared_category: dict[str, int] = field(default_factory=dict)
    rows_in: int = 0
    rows_out: int = 0
    exact_duplicates: int = 0
    pk_duplicates: int = 0
    pk_nulls: int = 0
    missing_target: int = 0
    out_of_range_rows: pd.DataFrame = field(default_factory=pd.DataFrame)

    def quality(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """JSON-ready data-quality record of the whole validated input."""
        variables = []
        for var in cfg["variables"]:
            name = var["name"]
            bounded = var["type"] == "numerical" and ("min_value" in var or "max_value" in var)
            variables.append({
                "name": name, "sentinels": self.sentinels.get(name, 0), "unparseable": self.unparseable.get(name, 0),
                "infinite": self.infinite.get(name, 0), "undeclared_category": self.undeclared_category.get(name, 0),
                "out_of_range": self.out_of_range.get(name) if bounded else None,
                "out_of_range_action": var.get("out_of_range_action", "report_only") if bounded else None,
            })
        return {"rows_in": self.rows_in, "rows_out": self.rows_out, "exact_duplicates": self.exact_duplicates,
                "pk_duplicates": self.pk_duplicates, "pk_nulls": self.pk_nulls, "missing_target": self.missing_target,
                "variables": variables}


def _target(cfg: dict[str, Any]) -> dict[str, Any]:
    return next(v for v in cfg["variables"] if v["dependency"] == "dependent")


def _check_columns(raw: pd.DataFrame, cfg: dict[str, Any], notices: Notices) -> pd.DataFrame:
    cols = list(raw.columns)
    duplicates = sorted({c for c in cols if cols.count(c) > 1})
    if duplicates:
        raise PipelineError.of("E-ING-008", f"duplicate column names in the input file: {duplicates}", columns=duplicates)
    if raw.empty:
        raise PipelineError.of("E-ING-007", "the input file has a header row and no data rows")
    names = [v["name"] for v in cfg["variables"]]
    target = _target(cfg)["name"]
    if target not in cols:
        raise PipelineError.of("E-ING-002", f"target column {target} is absent from the dataset", variable=target)
    missing = [n for n in names if n not in cols]
    if missing:
        raise PipelineError.of("E-ING-003", f"declared variables absent from the dataset: {missing}", columns=missing)
    undeclared = [c for c in cols if c not in names]
    if undeclared:
        if cfg["ingestion"].get("strict_schema", True):
            raise PipelineError.of("E-ING-004", f"undeclared columns with strict_schema: true: {undeclared}", columns=undeclared)
        notices.add("W-ING-001", f"undeclared columns dropped: {undeclared}", columns=undeclared)
    return raw[names].copy()


def _normalize_sentinels(frame: pd.DataFrame, sentinels: list[Any]) -> dict[str, int]:
    """Replace sentinel tokens by missing values; return the count per column."""
    counts: dict[str, int] = {}
    text_tokens = {s for s in sentinels if isinstance(s, str)}
    numeric_tokens = [float(s) for s in sentinels if isinstance(s, (int, float)) and not isinstance(s, bool)]
    for col in frame.columns:
        series = frame[col]
        hit = series.map(lambda x: isinstance(x, str) and x in text_tokens).astype(bool)
        if numeric_tokens:
            hit |= pd.to_numeric(series, errors="coerce").isin(numeric_tokens).to_numpy()
        frame[col] = series.astype(object).where(~hit, None)
        counts[col] = int(hit.sum())
    return counts


def _to_numeric(series: pd.Series, decimal: str) -> pd.Series:
    """Numbers as float64, missing where unparseable.

    pandas decides what parses, but its string parser is not correctly rounded (about one value in four
    of a 17-digit text comes back one ulp off), so accepted text is re-parsed with Python's ``float``,
    which is: the same text always gives the same float, in training and at inference.
    """
    if decimal != ".":
        series = series.map(lambda x: x.replace(decimal, ".") if isinstance(x, str) else x)
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    text = series.map(lambda x: isinstance(x, str)).to_numpy(dtype=bool) & values.notna().to_numpy()
    if text.any():
        values[text] = [float(x) for x in series[text]]
    return values


def _coerce_numeric(name: str, series: pd.Series, decimal: str, notices: Notices) -> pd.Series:
    values = _to_numeric(series, decimal)
    unparseable = int((series.notna() & values.isna()).sum())
    if unparseable:
        notices.add("W-ING-003", f"{unparseable} values of {name} could not be parsed and were set to missing",
                    variable=name, count=unparseable)
    infinite = np.isinf(values)
    if infinite.any():
        notices.add("W-ING-005", f"{int(infinite.sum())} infinite values of {name} were set to missing",
                    variable=name, count=int(infinite.sum()))
        values = values.mask(infinite)
    return values


def _refuse_labels(name: str, bad: pd.Series) -> None:
    """A target label the configuration does not know stops the run: as a missing value it would hide a class."""
    labels = sorted({str(x) for x in bad})
    shown = ", ".join(labels[:10]) + (", ..." if len(labels) > 10 else "")
    raise PipelineError.of("E-ING-014", f"{len(bad)} rows of target {name} have undeclared labels: {shown}; correct the data "
                           "or map them to missing with a sentinel", variable=name, count=len(bad))


def _is_target(var: dict[str, Any]) -> bool:
    return var.get("dependency") == "dependent"  # the input schema of a bundle has no dependency


def _coerce_boolean(var: dict[str, Any], series: pd.Series, notices: Notices) -> pd.Series:
    name = var["name"]

    def parse(x: Any) -> Any:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return pd.NA
        if isinstance(x, (bool, np.bool_)):
            return bool(x)
        token = str(x).strip().lower()
        return True if token in TRUE_TOKENS else False if token in FALSE_TOKENS else "__invalid__"

    parsed = series.map(parse)
    invalid = parsed.eq("__invalid__")
    if invalid.any() and _is_target(var):
        _refuse_labels(name, series[invalid])
    if invalid.any():
        notices.add("W-ING-003", f"{int(invalid.sum())} values of {name} are not booleans and were set to missing",
                    variable=name, count=int(invalid.sum()))
    return parsed.mask(invalid, pd.NA).astype("boolean")


def _coerce_datetime(name: str, series: pd.Series, fmt: str | None, tz: str, notices: Notices) -> pd.Series:
    text = series.map(lambda x: None if x is None else str(x))
    out = pd.Series(pd.NaT, index=series.index, dtype=f"datetime64[ns, {tz}]")
    present = text.notna()
    if fmt:
        parsed = pd.to_datetime(text[present], format=fmt, errors="coerce")
        if parsed.dt.tz is None:
            parsed = parsed.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
        out[present] = parsed.dt.tz_convert(tz)
    else:
        aware = present & text.str.contains(AWARE_RE, regex=True, na=False)
        naive = present & ~aware
        if aware.any():
            out[aware] = pd.to_datetime(text[aware], format="ISO8601", errors="coerce", utc=True).dt.tz_convert(tz)
        if naive.any():
            out[naive] = pd.to_datetime(text[naive], format="ISO8601", errors="coerce").dt.tz_localize(
                tz, ambiguous="NaT", nonexistent="NaT")
    unparseable = int((present & out.isna()).sum())
    if unparseable:
        notices.add("W-ING-003", f"{unparseable} values of {name} could not be parsed as datetimes and were set to missing",
                    variable=name, count=unparseable)
    return out


def _coerce_categorical(var: dict[str, Any], series: pd.Series, notices: Notices) -> pd.Series:
    text = series.map(lambda x: None if x is None else str(x))
    declared = var.get("categories")
    if declared is None:
        return text.astype("category")
    allowed = [str(c) for c in declared]
    outside = text.notna() & ~text.isin(allowed)
    if outside.any() and _is_target(var):
        _refuse_labels(var["name"], text[outside])
    if outside.any():
        notices.add("W-ING-006", f"{int(outside.sum())} values of {var['name']} are outside the declared categories "
                                 f"and were set to missing", variable=var["name"], count=int(outside.sum()))
    return pd.Categorical(text.where(~outside, None), categories=allowed, ordered=var["type"] == "ordinal")


def _coerce(frame: pd.DataFrame, cfg: dict[str, Any], notices: Notices) -> pd.DataFrame:
    ing = cfg["ingestion"]
    decimal = ing.get("csv_options", {}).get("decimal", ".")
    out = pd.DataFrame(index=frame.index)
    for var in cfg["variables"]:
        name, kind, series = var["name"], var["type"], frame[var["name"]]
        if kind in ("numerical", "sample_weight"):
            out[name] = _coerce_numeric(name, series, decimal, notices)
        elif kind == "boolean":
            out[name] = _coerce_boolean(var, series, notices)
        elif kind == "datetime":
            out[name] = _coerce_datetime(name, series, var.get("datetime_format") or ing.get("datetime_format"),
                                         ing.get("timezone", "UTC"), notices)
        elif kind in ("categorical", "ordinal"):
            out[name] = _coerce_categorical(var, series, notices)
        else:  # string, id, group
            out[name] = series.map(lambda x: None if x is None else str(x)).astype("string")
    return out


def _apply_ranges(frame: pd.DataFrame, cfg: dict[str, Any], summary: IngestionSummary) -> pd.DataFrame:
    drop = pd.Series(False, index=frame.index)
    for var in cfg["variables"]:
        if var["type"] != "numerical" or ("min_value" not in var and "max_value" not in var):
            continue
        values = frame[var["name"]]
        low, high = var.get("min_value", -np.inf), var.get("max_value", np.inf)
        outside = values.notna() & ((values < low) | (values > high))
        summary.out_of_range[var["name"]] = int(outside.sum())
        summary.out_of_range_rows[var["name"]] = outside.to_numpy()
        action = var.get("out_of_range_action", "report_only")
        if action == "coerce_to_nan":
            frame[var["name"]] = values.mask(outside)
        elif action == "clip_to_bounds":
            frame[var["name"]] = values.clip(lower=low, upper=high)
        elif action == "drop_row":
            drop |= outside
    return frame[~drop]


def _primary_key(frame: pd.DataFrame, cfg: dict[str, Any], notices: Notices, summary: IngestionSummary) -> pd.DataFrame:
    ids = [v["name"] for v in cfg["variables"] if v["type"] == "id"]
    if not ids:
        notices.add("I-ING-001", "no id variable declared; primary-key checks skipped")
        return frame
    null = frame[ids].isna().any(axis=1)
    duplicate = frame.duplicated(subset=ids, keep="first") & ~null
    bad = null | duplicate
    if not bad.any():
        return frame
    summary.pk_duplicates, summary.pk_nulls = int(duplicate.sum()), int(null.sum())
    sample = frame.loc[duplicate, ids].head(5).astype(str).values.tolist()
    message = f"{int(duplicate.sum())} duplicate and {int(null.sum())} null primary keys {ids}; sample duplicates {sample}"
    if cfg["ingestion"].get("strict_pk", True):
        raise PipelineError.of("E-ING-005", message, duplicates=int(duplicate.sum()), nulls=int(null.sum()))
    notices.add("W-ING-002", message + "; kept first occurrences", duplicates=int(duplicate.sum()), nulls=int(null.sum()))
    return frame[~bad]


def _check_target(frame: pd.DataFrame, cfg: dict[str, Any], notices: Notices) -> pd.DataFrame:
    target = _target(cfg)
    name = target["name"]
    missing = frame[name].isna()
    if missing.any():
        notices.add("W-ING-004", f"{int(missing.sum())} rows with a missing target were dropped",
                    variable=name, count=int(missing.sum()))
        frame = frame[~missing]
    if frame.empty:
        raise PipelineError.of("E-ING-007", "no rows remain after cleaning")
    y = frame[name]
    if y.nunique() == 1:
        raise PipelineError.of("E-ING-009", f"target {name} is constant ({y.iloc[0]})")
    task_for(cfg).check_target(y, target, notices)
    return frame


def _check_weights_and_keys(frame: pd.DataFrame, cfg: dict[str, Any]) -> None:
    for var in cfg["variables"]:
        if var["type"] == "sample_weight":
            w = frame[var["name"]]
            if w.isna().any() or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
                raise PipelineError.of("E-ING-010", f"sample_weight {var['name']} must be finite, non-negative, "
                                                    f"non-missing and sum to more than 0", variable=var["name"])
    part = cfg["partitioning"]
    for strategy, key in (("group", "group_column"), ("temporal", "temporal_column")):
        if part["split_strategy"] == strategy:
            missing = int(frame[part[key]].isna().sum())
            if missing:
                raise PipelineError.of("E-ING-013", f"{missing} rows have no {part[key]} value, needed for the {strategy} split",
                                       variable=part[key], count=missing)


def ingest(raw: pd.DataFrame, cfg: dict[str, Any], notices: Notices) -> tuple[pd.DataFrame, IngestionSummary]:
    """Turn the raw input into the validated snapshot, raising PipelineError on hard data defects."""
    summary = IngestionSummary(rows_in=len(raw))
    frame = _check_columns(raw, cfg, notices)
    summary.sentinels = _normalize_sentinels(frame, cfg["ingestion"].get("missing_sentinels", []))
    seen = len(notices.items)
    frame = _coerce(frame, cfg, notices)
    for finding in notices.items[seen:]:
        bucket = {"W-ING-003": summary.unparseable, "W-ING-005": summary.infinite,
                  "W-ING-006": summary.undeclared_category}.get(finding.code)
        if bucket is not None:
            name = finding.context["variable"]
            bucket[name] = bucket.get(name, 0) + int(finding.context["count"])
    summary.out_of_range_rows = pd.DataFrame(index=frame.index)
    frame = _apply_ranges(frame, cfg, summary)
    if cfg["ingestion"].get("drop_exact_duplicates", True):
        duplicated = frame.astype(str).duplicated(keep="first")
        summary.exact_duplicates = int(duplicated.sum())
        frame = frame[~duplicated]
    frame = _primary_key(frame, cfg, notices, summary)
    rows = len(frame)
    frame = _check_target(frame, cfg, notices)
    summary.missing_target = rows - len(frame)
    _check_weights_and_keys(frame, cfg)
    summary.out_of_range_rows = summary.out_of_range_rows.loc[frame.index].reset_index(drop=True)
    frame = frame.reset_index(drop=True)
    summary.missing = {c: int(frame[c].isna().sum()) for c in frame.columns}
    summary.rows_out = len(frame)
    return frame, summary


def check_cardinality(train_val: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Onehot variables must not exceed max_onehot_categories on Train+Val after rare grouping (FR-ING-08)."""
    for var in cfg["variables"]:
        if var["type"] != "categorical" or var["dependency"] != "independent" or var.get("encoding", "onehot") != "onehot":
            continue
        shares = train_val[var["name"]].value_counts(normalize=True)
        threshold = var.get("rare_category_min_freq", 0.0)
        count = int((shares >= threshold).sum()) + int((shares < threshold).any())
        limit = var.get("max_onehot_categories", 50)
        if count > limit:
            raise PipelineError.of("E-ING-012", f"{var['name']} has {count} Train+Val categories after rare grouping, more "
                                                f"than max_onehot_categories {limit}; raise rare_category_min_freq or use "
                                                f"frequency or target encoding", variable=var["name"], count=count)
