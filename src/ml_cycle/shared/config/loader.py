"""Configuration loading and validation (spec §3, FR-CFG-01…05, ADR-003)."""

from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from ml_cycle.core.domain.config_rules import config_semantics
from ml_cycle.shared.errors import Finding, Notices, PipelineError

GENERATED = Path(__file__).resolve().parents[2] / "generated"
SCHEMA = GENERATED / "specs/data/schemas/pipeline_config.schema.json"
REGISTRY = GENERATED / "specs/behavior/matrices/estimator-registry.csv"
DEPRECATIONS = GENERATED / "specs/behavior/matrices/deprecated-keys.csv"
# Output directories: `paths.output_root` and every `paths.*_dir` key the schema defines.
OUTPUT_DIR_KEYS = tuple(
    k for k in json.loads(SCHEMA.read_text(encoding="utf-8"))["properties"]["paths"]["properties"]
    if k == "output_root" or k.endswith("_dir"))
SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
# Deprecated configuration keys (FR-VER-02, ADR-008 §4) from deprecated-keys.csv: dotted mapping path ->
# (replacement path, the configuration major version that removes it).
DEPRECATED_KEYS: dict[str, tuple[str, str]] = {
    r["key"]: (r["replacement"], r["removed_in"])
    for r in csv.DictReader(io.StringIO(DEPRECATIONS.read_text(encoding="utf-8")))}


@dataclass
class LoadedConfig:
    """A validated configuration with its resolved paths and the notices validation produced."""

    cfg: dict[str, Any]
    path: Path
    base: Path
    sha256: str
    notices: Notices = field(default_factory=Notices)
    paths: dict[str, Path] = field(default_factory=dict)
    module_hashes: dict[str, str | None] = field(default_factory=dict)


def yaml_loader() -> YAML:
    yaml = YAML(typ="safe", pure=True)
    yaml.allow_duplicate_keys = False
    return yaml


def parse_yaml(text: str, source: str) -> Any:
    """Parse YAML 1.2 safely; syntax errors, Python tags and duplicate keys are E-CFG-001 (FR-CFG-02, SEC-03)."""
    try:
        return yaml_loader().load(text)
    except YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
        problem = getattr(exc, "problem", None) or str(exc).splitlines()[0]
        raise PipelineError.of("E-CFG-001", f"{source} is not valid YAML 1.2{where}: {problem}") from None


def key_path(instance: Any, path: list[Any]) -> str:
    """Render a JSON path as the dotted key path used in messages, selecting list items by name."""
    out, node = "", instance
    for part in path:
        if isinstance(part, int):
            item = node[part] if isinstance(node, list) and part < len(node) else None
            name = item.get("name") if isinstance(item, dict) else None
            out += f"[{name}]" if isinstance(name, str) and SLUG_RE.match(name) else f"[{part}]"
            node = item
        else:
            out += f".{part}" if out else str(part)
            node = node.get(part) if isinstance(node, dict) else None
    return out


def _schema_findings(cfg: Any, schema: dict[str, Any]) -> list[Finding]:
    findings = []
    for err in sorted(Draft202012Validator(schema).iter_errors(cfg), key=lambda e: list(map(str, e.absolute_path))):
        findings.extend(_leaf_findings(cfg, err))
    unique = {f.message: f for f in findings}
    return list(unique.values())


def _leaf_findings(cfg: Any, err: ValidationError) -> list[Finding]:
    if err.context and err.validator in ("oneOf", "anyOf"):
        best = min(err.context, key=lambda e: (len(e.context or []), -len(e.absolute_path)))
        return _leaf_findings(cfg, best)
    path = list(err.absolute_path)
    if err.validator == "required":
        missing = re.findall(r"'([^']+)' is a required property", err.message)
        path = path + missing[:1]
    elif err.validator == "additionalProperties":
        extra = re.findall(r"'([^']+)'", err.message)
        path = path + extra[:1]
    key = key_path(cfg, path) or "<root>"
    return [Finding("E-CFG-002", f"{key}: {err.message}", {"key": key})]


def _apply_defaults(node: Any, schema: dict[str, Any], defs: dict[str, Any]) -> None:
    if not isinstance(node, dict):
        return
    for name, sub in schema.get("properties", {}).items():
        if "$ref" in sub:
            sub = {**defs.get(sub["$ref"].split("/")[-1], {}), **{k: v for k, v in sub.items() if k != "$ref"}}
        if name not in node and "default" in sub:
            node[name] = sub["default"]
        if isinstance(node.get(name), dict):
            _apply_defaults(node[name], sub, defs)


def import_module_file(path: Path) -> Any:
    """Import a trusted project module (SEC-02) under a unique throwaway name."""
    spec = importlib.util.spec_from_file_location(f"ml_cycle_project_{uuid.uuid4().hex}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _plugin_findings(cfg: dict[str, Any], base: Path) -> list[Finding]:
    """Import plugin modules (trusted project code, SEC-02) and check what static analysis cannot."""
    findings: list[Finding] = []
    module_rel = cfg["paths"].get("custom_metrics_module")
    metrics = cfg["evaluation"].get("custom_metrics", [])
    if module_rel and metrics:
        try:
            module = import_module_file(base / module_rel)
        except Exception as exc:  # noqa: BLE001 - any failure while importing project code
            return [Finding("E-PLG-001", f"custom_metrics_module {module_rel} failed to import: {exc!r}")]
        for m in metrics:
            fn = getattr(module, m["function"], None)
            if not callable(fn):
                findings.append(Finding("E-PLG-002", f"function {m['function']} not defined in {module_rel}"))
                continue
            try:
                inspect.signature(fn).bind(0, 0, **m.get("kwargs", {}))
            except TypeError as exc:
                findings.append(Finding("E-PLG-003", f"{m['function']} cannot be called as (y_true, y_pred, **kwargs): {exc}"))
    fe = cfg.get("feature_engineering") or {}
    plugin_features = [d for d in fe.get("derived_features", []) if d["operation"] == "plugin"]
    if plugin_features and fe.get("plugins_module"):
        try:
            module = import_module_file(base / fe["plugins_module"])
        except Exception as exc:  # noqa: BLE001
            return findings + [Finding("E-PLG-005", f"plugins_module {fe['plugins_module']} failed to import: {exc!r}")]
        for d in plugin_features:
            cls = getattr(module, d["plugin_class"], None)
            if cls is None:
                findings.append(Finding("E-PLG-006", f"plugin class {d['plugin_class']} not defined in {fe['plugins_module']}"))
                continue
            if not all(callable(getattr(cls, a, None)) for a in ("fit", "transform", "get_params")):
                findings.append(Finding("E-PLG-007", f"{d['plugin_class']} must provide fit, transform and get_params"))
                continue
            try:
                cls(**d.get("params", {}))
            except TypeError as exc:
                findings.append(Finding("E-PLG-007", f"{d['plugin_class']} cannot bind params {d.get('params')}: {exc}"))
    return findings


def estimator_parameters(cls: type) -> set[str]:
    """Constructor parameters of an estimator class.

    ``get_params()`` of a default instance lists them for scikit-learn-style estimators; CatBoost only
    returns the parameters that were set, so the named ``__init__`` arguments are added.
    """
    named = {p.name for p in inspect.signature(cls).parameters.values()  # the constructor, without self
             if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    return set(cls().get_params()) | named


def _estimator_param_findings(cfg: dict[str, Any]) -> list[Finding]:
    """Every params / search_spaces key must be a parameter of its estimator (E-CFG-013)."""
    registry = {r["name"]: r for r in csv.DictReader(io.StringIO(REGISTRY.read_text(encoding="utf-8")))}
    modeling = cfg["modeling"]
    spaces = cfg.get("hyperparameter_tuning", {}).get("search_spaces", {})
    owners = [(modeling["baseline"]["name"], modeling["baseline"])] + [(c["name"], c) for c in modeling["candidates"]]
    findings = []
    for name, owner in owners:
        entry = registry.get(owner.get("estimator", ""))
        if entry is None:
            continue
        module_name, _, cls_name = entry["import_path"].rpartition(".")
        try:
            valid = estimator_parameters(getattr(importlib.import_module(module_name), cls_name))
        except Exception:  # noqa: BLE001 - library unavailable: checked again when training
            continue
        unknown = (set(owner.get("params", {})) | set(spaces.get(name, {}))) - valid
        if unknown:
            findings.append(Finding("E-CFG-013", f"{name}: {sorted(unknown)} are not parameters of {entry['name']}; "
                                                 f"valid parameters: {sorted(valid)}"))
    return findings


def _output_dir_findings(paths: dict[str, Path]) -> list[Finding]:
    findings = []
    for key in OUTPUT_DIR_KEYS:
        directory = paths[key]
        try:
            directory.mkdir(parents=True, exist_ok=True)
            probe = directory / f".write-probe-{uuid.uuid4().hex}"
            probe.write_bytes(b"")
            probe.unlink()
        except OSError as exc:
            findings.append(Finding("E-IO-001", f"paths.{key} ({directory}) is not writable: {exc.strerror or exc}",
                                    {"key": f"paths.{key}"}))
    return findings


def _rewrite_deprecated(cfg: dict[str, Any], notices: Notices) -> None:
    """Move each deprecated key to its replacement before schema validation, with W-CFG-002.

    When both keys are given the replacement wins; the deprecated value is dropped.
    """
    for old, (new, removed_in) in DEPRECATED_KEYS.items():
        *parents, leaf = old.split(".")
        node: Any = cfg
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict) or leaf not in node:
            continue
        value = node.pop(leaf)
        notices.add("W-CFG-002", f"{old} is deprecated and will be removed in configuration version {removed_in}; "
                                 f"use {new} instead", key=old, replacement=new, removed_in=removed_in)
        *new_parents, new_leaf = new.split(".")
        target: Any = cfg
        for part in new_parents:
            target = target.setdefault(part, {})
        target.setdefault(new_leaf, value)


def structural_findings(cfg: Any) -> list[Finding]:
    """Schema violations of a configuration mapping; defaults are applied when there are none."""
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    findings = _schema_findings(cfg, schema)
    if not findings:
        _apply_defaults(cfg, schema, schema["$defs"])
    return findings


def _bundle_supplied(code: str, message: str) -> bool:
    """Feature-plugin findings that do not apply at inference: bundles embed their plugin source (FR-FE-06)."""
    return code in ("E-PLG-005", "E-PLG-006", "E-PLG-007") or (code == "E-SEC-001" and message.startswith("plugins_module"))


def semantic_check(loaded: LoadedConfig, inference: bool = False) -> None:
    """Run every data-free rule on ``loaded.cfg``; collect notices and raise all errors together.

    With ``inference`` the feature plugin module is not required: the predict stage resolves plugin
    classes from the source embedded in the bundle.
    """
    cfg, base = loaded.cfg, loaded.base
    findings: list[Finding] = []
    for line in config_semantics(cfg, base, GENERATED):
        code, _, message = line.partition(": ")
        if inference and _bundle_supplied(code, message):
            continue
        if code.startswith("E-"):
            findings.append(Finding(code, message))
        else:
            loaded.notices.add(code, message)
    if not any(f.code.startswith(("E-PLG", "E-SEC")) for f in findings):
        findings += [f for f in _plugin_findings(cfg, base) if not (inference and _bundle_supplied(f.code, f.message))]
    findings += _estimator_param_findings(cfg)
    loaded.paths = {k: (base / v) for k, v in cfg["paths"].items()}
    findings += _output_dir_findings(loaded.paths)
    if findings:
        raise PipelineError(findings)


def load_config(path: Path, inference: bool = False) -> LoadedConfig:
    """Load and fully validate a configuration; raise PipelineError with every violation found.

    ``inference`` (the predict stage) does not require the feature plugin module (see ``semantic_check``).
    """
    if not path.is_file():
        raise PipelineError.of("E-CLI-001", f"configuration file {path} does not exist")
    raw = path.read_bytes()
    cfg = parse_yaml(raw.decode("utf-8"), path.name)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise PipelineError.of("E-CFG-002", "<root>: the configuration must be a mapping")
    notices = Notices()
    _rewrite_deprecated(cfg, notices)
    structural = _schema_findings(cfg, schema)
    if structural:
        raise PipelineError(structural)
    _apply_defaults(cfg, schema, schema["$defs"])
    base = path.resolve().parent
    loaded = LoadedConfig(cfg=cfg, path=path.resolve(), base=base, sha256=hashlib.sha256(raw).hexdigest(),
                          notices=notices)
    semantic_check(loaded, inference)
    for key in ("custom_metrics_module",):
        rel = cfg["paths"].get(key)
        loaded.module_hashes[key] = hashlib.sha256((base / rel).read_bytes()).hexdigest() if rel else None
    plugins = (cfg.get("feature_engineering") or {}).get("plugins_module")
    plugin_file = base / plugins if plugins else None
    loaded.module_hashes["plugins_module"] = (hashlib.sha256(plugin_file.read_bytes()).hexdigest()
                                              if plugin_file is not None and plugin_file.is_file() else None)
    return loaded
