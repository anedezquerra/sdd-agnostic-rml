"""The predict stage: score an inference dataset with a verified bundle (spec §8.3, FR-PRD-02…05).

Pure orchestration on data frames: the inbound adapter loads the bundle (SEC-01) and reads the file.
The inference data is ingested with the training-time rules frozen in the bundle (sentinels, coercion,
timezone, declared categories and bounds), never with the current configuration.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ml_cycle.core.domain.ingestion import _coerce, _normalize_sentinels
from ml_cycle.core.domain.profiles import population_stability
from ml_cycle.shared.errors import Notices, PipelineError

ROW_INDEX = "row_index"
SHOWN_ROWS = 20  # row_index values listed in E-PRD-004


@dataclass
class PreparedRows:
    """Inference rows after the training-time ingestion rules: ``X`` holds the input_schema columns."""

    X: pd.DataFrame
    ids: pd.DataFrame
    had_out_of_range: np.ndarray
    audit: dict[str, Any]


@dataclass
class InferenceResult:
    predictions: pd.DataFrame
    audit: dict[str, Any] = field(default_factory=dict)


def score_rows(pipeline: Any, X: pd.DataFrame) -> np.ndarray:
    """The bundle pipeline's predictions on the original target scale."""
    return np.asarray(pipeline.predict(X), dtype=float)


def _minor(version: str | None) -> tuple[str, ...] | None:
    match = re.match(r"(\d+)\.(\d+)", version or "")
    return match.groups() if match else None


def compare_versions(bundle: dict[str, str], runtime: dict[str, str | None]) -> list[str]:
    """Libraries whose major or minor version differs between bundle and runtime (W-PRD-006)."""
    return [lib for lib, version in bundle.items() if _minor(version) != _minor(runtime.get(lib))]


def _leakage_audit(cfg: dict[str, Any], input_schema: list[dict[str, Any]]) -> list[dict[str, str]]:
    """near_target inputs, and derived features that inherit it, as in every report's Leakage Audit Warning."""
    near = [e["name"] for e in input_schema if e.get("acquisition_time") == "near_target"]
    out = [{"variable": n, "acquisition_time": "near_target", "code": "W-LEAK-001"} for n in near]
    for derived in (cfg.get("feature_engineering") or {}).get("derived_features", []):
        if set(derived.get("inputs", [])) & set(near):
            out.append({"variable": derived["name"], "acquisition_time": "near_target", "code": "W-LEAK-001"})
    return out


class Predictor:
    """Validates the inference rows against the bundle's input_schema, scores them and audits the result."""

    def __init__(self, bundle: dict[str, Any], prediction_cfg: dict[str, Any], notices: Notices) -> None:
        self.bundle, self.notices = bundle, notices
        self.schema: list[dict[str, Any]] = bundle["input_schema"]
        self.meta: dict[str, Any] = bundle["metadata"]
        self.cfg: dict[str, Any] = self.meta["config_snapshot"]
        self.unknown_policy = prediction_cfg.get("unknown_columns", "ignore")
        self.psi_warning = float(prediction_cfg.get("drift_psi_warning", 0.25))

    # columns ---------------------------------------------------------------
    def _columns(self, raw: pd.DataFrame, audit: dict[str, Any]) -> tuple[list[str], list[str]]:
        cols = list(raw.columns)
        duplicates = sorted({c for c in cols if cols.count(c) > 1})
        if duplicates:
            raise PipelineError.of("E-ING-008", f"duplicate column names in the inference data: {duplicates}",
                                   columns=duplicates)
        names = [e["name"] for e in self.schema]
        missing = [n for n in names if n not in cols]
        if missing:
            raise PipelineError.of("E-PRD-002", f"columns required by the bundle input_schema are absent: {missing}",
                                   columns=missing)
        target = self.meta["target"]
        ids = [v["name"] for v in self.cfg["variables"] if v["type"] == "id" and v["name"] in cols]
        ignored = []
        if target in cols:
            self.notices.add("W-PRD-002", f"the target column {target} is present in the inference data and was "
                                          "ignored", variable=target)
            ignored.append(target)
        unknown = [c for c in cols if c not in names and c not in ids and c != target]
        if unknown:
            if self.unknown_policy == "fail":
                raise PipelineError.of("E-PRD-003", f"columns not in the bundle input_schema with "
                                       f"prediction.unknown_columns: fail: {unknown}", columns=unknown)
            self.notices.add("W-PRD-001", f"columns not in the bundle input_schema were ignored: {unknown}",
                             columns=unknown)
            ignored += unknown
        audit["ignored_columns"] = sorted(ignored)
        return names, ids

    # values ----------------------------------------------------------------
    def _unseen(self, frame: pd.DataFrame, audit: dict[str, Any]) -> None:
        """Categories outside those seen in training, counted before coercion (W-PRD-005)."""
        unseen = {}
        for entry in self.schema:
            if entry["declared_type"] not in ("categorical", "ordinal") or entry.get("categories") is None:
                continue
            text = frame[entry["name"]].map(lambda x: None if x is None else str(x))
            count = int((text.notna() & ~text.isin([str(c) for c in entry["categories"]])).sum())
            if count:
                unseen[entry["name"]] = count
                self.notices.add("W-PRD-005", f"{count} values of {entry['name']} are categories not seen in "
                                              "training", variable=entry["name"], count=count)
        audit["unseen_categories"] = unseen

    def _ranges(self, frame: pd.DataFrame, audit: dict[str, Any]) -> np.ndarray:
        """Apply each bounded input's out_of_range_action; drop_row acts as coerce_to_nan (FR-PRD-03)."""
        flagged = np.zeros(len(frame), dtype=bool)
        found = {}
        for entry in self.schema:
            low, high = entry.get("min_value"), entry.get("max_value")
            if entry["declared_type"] != "numerical" or (low is None and high is None):
                continue
            name, values = entry["name"], frame[entry["name"]]
            low = -np.inf if low is None else float(low)
            high = np.inf if high is None else float(high)
            outside = (values.notna() & ((values < low) | (values > high))).to_numpy()
            if not outside.any():
                continue
            action = entry.get("out_of_range_action") or "report_only"
            applied = "coerce_to_nan" if action == "drop_row" else action
            if applied == "coerce_to_nan":
                frame[name] = values.mask(outside)
            elif applied == "clip_to_bounds":
                frame[name] = values.clip(lower=low, upper=high)
            flagged |= outside
            count = int(outside.sum())
            found[name] = {"count": count, "action": applied}
            self.notices.add("W-PRD-003", f"{count} values of {name} are outside [{low}, {high}]; applied {applied}",
                             variable=name, count=count, action=applied)
        audit["out_of_range"] = found
        return flagged

    def _drift(self, X: pd.DataFrame, audit: dict[str, Any]) -> None:
        """PSI of every input and derived feature against the bundle's training profiles (FR-PRD-04)."""
        profiles = {e["name"]: (X[e["name"]], e["training_profile"]) for e in self.schema}
        derived_profiles = self.meta.get("derived_training_profiles") or {}
        if derived_profiles:
            derived = self.bundle["pipeline"].named_steps["derive"].compute(X).frame
            profiles.update({c: (derived[c], p) for c, p in derived_profiles.items() if c in derived.columns})
        drift = {}
        for name, (series, profile) in profiles.items():
            psi = population_stability(series, profile)
            if psi is None:
                continue
            warn = psi >= self.psi_warning
            drift[name] = {"psi": psi, "warning": bool(warn)}
            if warn:
                self.notices.add("W-PRD-004", f"{name} drifted from its training profile: PSI {psi:.4f} >= "
                                              f"{self.psi_warning}", variable=name, psi=psi)
        audit["drift"] = drift

    # run -------------------------------------------------------------------
    def prepare(self, raw: pd.DataFrame) -> PreparedRows:
        """Check the columns and apply the training-time ingestion rules; one output row per input row."""
        if raw.empty:
            raise PipelineError.of("E-PRD-005", "the inference data has no rows")
        audit: dict[str, Any] = {"rows_in": len(raw)}
        names, ids = self._columns(raw, audit)
        raw = raw.reset_index(drop=True)
        frame = raw[names + ids].copy()
        ingestion = self.cfg["ingestion"]
        _normalize_sentinels(frame, ingestion.get("missing_sentinels", []))
        self._unseen(frame, audit)
        variables = {v["name"]: v for v in self.cfg["variables"]}
        frame = _coerce(frame, {**self.cfg, "variables": [variables[c] for c in names + ids]}, self.notices)
        audit["missing_values"] = {n: int(frame[n].isna().sum()) for n in names if frame[n].isna().any()}
        had_out_of_range = self._ranges(frame, audit)
        return PreparedRows(frame[names], frame[ids], had_out_of_range, audit)

    def run(self, raw: pd.DataFrame, runtime_versions: dict[str, str | None]) -> InferenceResult:
        prepared = self.prepare(raw)
        X, audit = prepared.X, prepared.audit
        y_pred = score_rows(self.bundle["pipeline"], X)
        bad = np.flatnonzero(~np.isfinite(y_pred))
        if len(bad):
            shown = bad[:SHOWN_ROWS].tolist()
            raise PipelineError.of("E-PRD-004", f"the bundle produced {len(bad)} non-finite predictions at row_index "
                                   f"{shown}{' …' if len(bad) > SHOWN_ROWS else ''}", row_index=shown, count=len(bad))

        self._drift(X, audit)
        target_range = self.meta["target_range"]
        outside = (y_pred < float(target_range["min"])) | (y_pred > float(target_range["max"]))
        share = float(outside.mean())
        audit["extrapolation_share"] = share
        if outside.any():
            self.notices.add("I-PRD-001", f"{share:.1%} of the predictions ({int(outside.sum())} of {len(y_pred)}) "
                                          f"fall outside the training target range [{target_range['min']}, "
                                          f"{target_range['max']}]", share=share, count=int(outside.sum()))
        bundle_versions = {lib: v for lib, v in (self.meta.get("library_versions") or {}).items()
                           if lib in ("scikit-learn", "lightgbm", "xgboost", "catboost", "ngboost")}
        compared = {lib: runtime_versions.get(lib) for lib in bundle_versions}
        audit["versions"] = {"bundle": bundle_versions, "runtime": compared}
        differing = compare_versions(bundle_versions, compared)
        if differing:
            detail = ", ".join(f"{lib} {bundle_versions[lib]} (bundle) vs {compared[lib]} (runtime)" for lib in differing)
            self.notices.add("W-PRD-006", f"library versions differ between bundle and runtime: {detail}",
                             libraries=differing)
        audit["leakage_audit"] = _leakage_audit(self.cfg, self.schema)
        audit["rows_scored"] = len(y_pred)

        predictions = pd.DataFrame({ROW_INDEX: np.arange(len(X), dtype=np.int64)})
        for column in prepared.ids.columns:
            predictions[column] = prepared.ids[column].to_numpy()
        predictions["prediction"] = y_pred
        predictions["model_name"] = str(self.meta["model_name"])
        predictions["source_run_id"] = str(self.meta["run_id"])
        predictions["had_out_of_range"] = prepared.had_out_of_range
        return InferenceResult(predictions, audit)
