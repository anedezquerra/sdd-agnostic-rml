"""Human-in-the-loop overrides (spec §2.4, FR-HITL-01…03, ADR-006).

The overrides file is read at the start of the ``train`` stage, checked against the allow-list in
``hitl_overrides.schema.json``, matched by name, deep-merged into the base configuration and re-validated
with the full configuration rule set. Every applied override becomes a ``key / before / after`` row.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator

from ml_cycle.shared.config.loader import (
    GENERATED,
    LoadedConfig,
    key_path,
    parse_yaml,
    semantic_check,
    structural_findings,
)
from ml_cycle.shared.errors import Finding, Notices, PipelineError

SCHEMA = GENERATED / "specs/data/schemas/hitl_overrides.schema.json"
VARIABLE_KEYS = ("exclude_from_training", "imputation", "fill_value", "scaler", "encoding", "rare_category_min_freq",
                 "target_transform")
DEFAULTS = {"exclude_from_training": False, "enabled": True}  # value an omitted flag stands for


@dataclass
class Applied:
    """The merged configuration and its audit trail."""

    loaded: LoadedConfig
    sha256: str
    path: str
    changes: list[dict[str, Any]]
    notices: list[Finding]

    def manifest_block(self) -> dict[str, Any]:
        return {"overrides_path": self.path, "overrides_sha256": self.sha256, "applied": self.changes}


def leaf_keys(node: Any, prefix: str = "") -> list[str]:
    """Every leaf of an overrides document, lists of named items written as ``list[name]``."""
    if isinstance(node, dict):
        keys = []
        for key, value in node.items():
            if key == "name" and prefix.endswith("]"):
                continue
            keys += leaf_keys(value, f"{prefix}.{key}" if prefix else str(key))
        return keys or [prefix]
    if isinstance(node, list) and node and all(isinstance(i, dict) and "name" in i for i in node):
        return [k for item in node for k in leaf_keys(item, f"{prefix}[{item['name']}]")]
    return [prefix]


def _allowed(key: str) -> bool:
    head, _, field = key.rpartition(".")
    if head.startswith("variables[") and head.endswith("]") and "." not in head:
        return field in VARIABLE_KEYS
    if head.startswith("modeling.candidates[") and head.endswith("]") and head.count(".") == 1:
        return field == "enabled"
    return key in ("analytic_eda.outlier_detection.training_action", "hyperparameter_tuning.enabled")


def read_overrides(loaded: LoadedConfig) -> tuple[dict[str, Any], str, str]:
    """Read and check the overrides file: E-HITL-001 (missing or not YAML) and E-HITL-002 (allow-list)."""
    rel = loaded.cfg["paths"]["hitl_overrides"]
    path = loaded.base / rel
    if not path.is_file():
        raise PipelineError.of("E-HITL-001", f"HITL overrides file {rel} does not exist", path=str(path))
    raw = path.read_bytes()
    try:
        doc = parse_yaml(raw.decode("utf-8"), path.name)
    except (PipelineError, UnicodeDecodeError) as exc:
        raise PipelineError.of("E-HITL-001", f"HITL overrides file {rel} is not valid YAML: {exc}") from None
    if not isinstance(doc, dict) or not doc:
        raise PipelineError.of("E-HITL-001", f"HITL overrides file {rel} must be a non-empty mapping")
    outside = [k for k in leaf_keys(doc) if not _allowed(k)]
    if outside:
        raise PipelineError([Finding("E-HITL-002", f"{k} is not an overridable key (ADR-006)", {"key": k})
                             for k in outside])
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    invalid = [Finding("E-HITL-002", f"{key_path(doc, list(e.absolute_path))}: {e.message}",
                       {"key": key_path(doc, list(e.absolute_path))})
               for e in Draft202012Validator(schema).iter_errors(doc)]
    if invalid:
        raise PipelineError(invalid)
    return doc, hashlib.sha256(raw).hexdigest(), str(rel)


def merge(cfg: dict[str, Any], doc: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deep-merge the overrides by name (E-HITL-003 for unknown names); return the merged copy and the changes."""
    merged = copy.deepcopy(cfg)
    changes: list[dict[str, Any]] = []
    unknown: list[Finding] = []

    def assign(target: dict[str, Any], key: str, field: str, value: Any) -> None:
        before = target.get(field, DEFAULTS.get(field))
        target[field] = value
        changes.append({"key": key, "before": before, "after": value})

    named = {v["name"]: v for v in merged["variables"]}
    named.update({d["name"]: d for d in (merged.get("feature_engineering") or {}).get("derived_features", [])})
    for item in doc.get("variables", []):
        target = named.get(item["name"])
        if target is None:
            unknown.append(Finding("E-HITL-003", f"variables[{item['name']}]: no declared variable or derived "
                                   "feature has this name", {"name": item["name"]}))
            continue
        for field in VARIABLE_KEYS:
            if field in item:
                assign(target, f"variables[{item['name']}].{field}", field, item[field])
    candidates = {c["name"]: c for c in merged["modeling"]["candidates"]}
    for item in (doc.get("modeling") or {}).get("candidates", []):
        target = candidates.get(item["name"])
        if target is None:
            unknown.append(Finding("E-HITL-003", f"modeling.candidates[{item['name']}]: no candidate has this name",
                                   {"name": item["name"]}))
            continue
        assign(target, f"modeling.candidates[{item['name']}].enabled", "enabled", item["enabled"])
    if unknown:
        raise PipelineError(unknown)
    if "analytic_eda" in doc:
        outlier = merged.setdefault("analytic_eda", {}).setdefault("outlier_detection", {})
        assign(outlier, "analytic_eda.outlier_detection.training_action", "training_action",
               doc["analytic_eda"]["outlier_detection"]["training_action"])
    if "hyperparameter_tuning" in doc:
        assign(merged.setdefault("hyperparameter_tuning", {}), "hyperparameter_tuning.enabled", "enabled",
               doc["hyperparameter_tuning"]["enabled"])
    return merged, changes


def apply_overrides(loaded: LoadedConfig) -> Applied:
    """Read, merge and re-validate the overrides; new configuration notices are returned separately."""
    doc, sha256, rel = read_overrides(loaded)
    merged_cfg, changes = merge(loaded.cfg, doc)
    structural = structural_findings(merged_cfg)
    if structural:
        raise PipelineError(structural)
    merged = dataclasses.replace(loaded, cfg=merged_cfg, notices=Notices(), paths=dict(loaded.paths))
    semantic_check(merged)
    seen = {(f.code, f.message) for f in loaded.notices.items}
    fresh = [f for f in merged.notices.items if (f.code, f.message) not in seen]
    return Applied(merged, sha256, rel, changes, fresh)
