"""Estimators from the registry (FR-CFG-05, SEC-07): seed injection, determinism settings, ensembles."""

from __future__ import annotations

import ast
import csv
import importlib
import io
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import FunctionTransformer, PowerTransformer

REGISTRY = "specs/behavior/matrices/estimator-registry.csv"
INNER_CV_SPLITS = 5


def load_registry(root: Path) -> dict[str, dict[str, str]]:
    rows = csv.DictReader(io.StringIO((root / REGISTRY).read_text(encoding="utf-8")))
    return {r["name"]: r for r in rows}


def registry_libraries(registry: dict[str, dict[str, str]]) -> tuple[str, ...]:
    """The distribution names of the estimator libraries, in registry order."""
    return tuple(dict.fromkeys(r["library"] for r in registry.values()))


def tree_estimators(registry: dict[str, dict[str, str]], library: str) -> frozenset[str]:
    """Names of the registry's tree-based estimators from one library."""
    return frozenset(name for name, r in registry.items() if r["tree_based"] == "true" and r["library"] == library)


def _setting(text: str) -> tuple[str, Any]:
    key, _, raw = text.strip().partition("=")
    try:
        value = ast.literal_eval(raw.strip())
    except (ValueError, SyntaxError):
        value = raw.strip()
    return key.strip(), value


def make_estimator(registry: dict[str, dict[str, str]], name: str, params: dict[str, Any], random_state: int) -> Any:
    """Instantiate a registered estimator with its params, the injected seed and determinism settings.

    Only registry entries are importable (SEC-07); configuration values never name a callable.
    """
    entry = registry[name]
    module_name, _, class_name = entry["import_path"].rpartition(".")
    cls = getattr(importlib.import_module(module_name), class_name)
    kwargs = dict(params)
    if entry["seed_param"]:
        kwargs[entry["seed_param"]] = random_state
    for item in filter(None, entry["deterministic_settings"].split(";")):
        key, value = _setting(item)
        kwargs.setdefault(key, value)
    return cls(**kwargs)


def library_of(registry: dict[str, dict[str, str]], name: str) -> str:
    return registry[name]["library"]


def target_wrapped(estimator: Any, target_transform: str) -> Any:
    """Wrap in ``TransformedTargetRegressor`` when a target transform is configured (FR-MOD-02)."""
    if target_transform in (None, "none"):
        return estimator
    if target_transform == "log1p":
        transformer = FunctionTransformer(np.log1p, np.expm1, check_inverse=False)
    else:
        transformer = PowerTransformer(method=target_transform)
    return TransformedTargetRegressor(regressor=estimator, transformer=transformer, check_inverse=False)


class ModelFactory:
    """Builds baseline, candidate and ensemble estimators with the current (static or tuned) parameters."""

    def __init__(self, cfg: dict[str, Any], registry: dict[str, dict[str, str]], random_state: int) -> None:
        self.modeling = cfg["modeling"]
        self.registry = registry
        self.random_state = random_state
        self.candidates = {c["name"]: c for c in self.modeling["candidates"]}
        self.tuned: dict[str, dict[str, Any]] = {}

    def params(self, name: str) -> dict[str, Any]:
        """Final parameters of a single estimator: static params overridden by tuned ones (FR-MOD-04)."""
        if name == self.modeling["baseline"]["name"]:
            return dict(self.modeling["baseline"].get("params", {}))
        return {**self.candidates[name].get("params", {}), **self.tuned.get(name, {})}

    def estimator_name(self, name: str) -> str:
        if name == self.modeling["baseline"]["name"]:
            return str(self.modeling["baseline"]["estimator"])
        return str(self.candidates[name]["estimator"])

    def single(self, name: str, params: dict[str, Any] | None = None) -> Any:
        return make_estimator(self.registry, self.estimator_name(name),
                              self.params(name) if params is None else params, self.random_state)

    def build(self, name: str) -> Any:
        """Estimator for the baseline or a candidate; ensembles use their bases' tuned parameters."""
        if name == self.modeling["baseline"]["name"]:
            return self.single(name)
        spec = self.candidates[name]
        if spec["type"] == "single":
            return self.single(name)
        bases = [(base, self.single(base)) for base in spec["base_estimators"]]
        if spec["type"] == "voting":
            return VotingRegressor(bases, weights=spec.get("weights"))
        meta = spec["meta_estimator"]
        return StackingRegressor(
            bases, final_estimator=make_estimator(self.registry, meta["estimator"], meta.get("params", {}),
                                                  self.random_state),
            cv=KFold(INNER_CV_SPLITS, shuffle=True, random_state=self.random_state),
            passthrough=bool(spec.get("passthrough", False)))

    def libraries(self, name: str) -> list[str]:
        """Libraries a model depends on, for bundle metadata."""
        if name == self.modeling["baseline"]["name"] or self.candidates[name]["type"] == "single":
            names = [self.estimator_name(name)]
        else:
            spec = self.candidates[name]
            names = [self.estimator_name(b) for b in spec["base_estimators"]]
            names += [spec["meta_estimator"]["estimator"]] if "meta_estimator" in spec else []
        return sorted({library_of(self.registry, n) for n in names})

    def described_params(self, name: str) -> dict[str, Any]:
        """Parameters recorded in cv-metrics ``params_json`` and the training report."""
        if name == self.modeling["baseline"]["name"] or self.candidates[name]["type"] == "single":
            return self.params(name)
        spec = self.candidates[name]
        out: dict[str, Any] = {base: self.params(base) for base in spec["base_estimators"]}
        if "meta_estimator" in spec:
            out["meta_estimator"] = {"estimator": spec["meta_estimator"]["estimator"],
                                     **spec["meta_estimator"].get("params", {})}
        if spec.get("weights"):
            out["weights"] = spec["weights"]
        return out
