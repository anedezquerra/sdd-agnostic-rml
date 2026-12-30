"""Generate tests/fixtures/invalid/config/: one configuration per data-free error code.

Each fixture is the reference configuration (without plugins, unless the code is about plugins)
with one minimal change, so it fails for exactly the code in its name. `make spec-lint` checks
that this holds. Re-run after changing the reference configuration:

    python tools/generators/make_invalid_fixtures.py
"""

from __future__ import annotations

import copy
import io
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "tests/fixtures/valid/pipeline_config.yaml"
OUT = ROOT / "tests/fixtures/invalid/config"

Cfg = dict[str, Any]


def _var(c: Cfg, name: str) -> dict[str, Any]:
    return next(v for v in c["variables"] if v["name"] == name)


def _derived(c: Cfg, name: str) -> dict[str, Any]:
    return next(d for d in c["feature_engineering"]["derived_features"] if d["name"] == name)


def _cand(c: Cfg, name: str) -> dict[str, Any]:
    return next(x for x in c["modeling"]["candidates"] if x["name"] == name)


CUSTOM_METRIC = {"name": "business_asymmetric_loss", "function": "asymmetric_underprediction_penalty",
                 "greater_is_better": False, "kwargs": {"under_weight": 2.5, "over_weight": 1.0}}
PLUGIN_FEATURE = {"name": "temp_vs_tier", "operation": "plugin", "plugin_class": "GroupDeviation",
                  "inputs": ["sensor_temp_c", "service_tier"], "params": {"min_count": 5},
                  "outputs": [{"name": "deviation", "type": "numerical"}]}


def _with_metric(c: Cfg, module: str, function: str = "asymmetric_underprediction_penalty") -> None:
    c["paths"]["custom_metrics_module"] = module
    c["evaluation"]["custom_metrics"] = [dict(CUSTOM_METRIC, function=function)]


def _with_plugin(c: Cfg, module: str | None, **overrides: Any) -> None:
    if module:
        c["feature_engineering"]["plugins_module"] = module
    c["feature_engineering"]["derived_features"].append(dict(PLUGIN_FEATURE, **overrides))


def _no_features(c: Cfg) -> None:
    for v in c["variables"]:
        if v["dependency"] == "independent":
            v["dependency"] = "metadata"
    del c["feature_engineering"]


def _two_weights(c: Cfg) -> None:
    for n in ("weight_a", "weight_b"):
        c["variables"].append({"name": n, "type": "sample_weight", "dependency": "metadata", "acquisition_time": "long_before_target"})


def _no_target(c: Cfg) -> None:
    t = _var(c, "target_yield")
    t["dependency"] = "metadata"
    t.pop("target_transform")


# code, slug, description, mutation
CASES: list[tuple[str, str, str, Callable[[Cfg], Any]]] = [
    ("E-CFG-002", "negative-dpi", "visual_eda.layout.dpi is negative", lambda c: c["visual_eda"]["layout"].__setitem__("dpi", -300)),
    ("E-CFG-003", "no-target", "no variable has dependency: dependent", _no_target),
    ("E-CFG-004", "duplicate-variable", "sensor_temp_c is declared twice", lambda c: c["variables"].append(copy.deepcopy(_var(c, "sensor_temp_c")))),
    ("E-CFG-005", "outlier-weights", "enabled outlier weights sum to 0.95", lambda c: c["analytic_eda"]["outlier_detection"]["methods"]["tail_percentile"].__setitem__("weight", 0.30)),
    ("E-CFG-006", "missingness-thresholds", "keep_max_pct exceeds impute_max_pct", lambda c: c["analytic_eda"]["missingness"].__setitem__("keep_max_pct", 50.0)),
    ("E-CFG-007", "undeclared-chart-variable", "a chart references an undeclared variable", lambda c: c["visual_eda"]["combinations"]["bivariate"][0].__setitem__("x", "undeclared_column")),
    ("E-CFG-008", "group-split-kfold", "group split with plain k-fold CV leaks groups across folds", lambda c: (c["partitioning"].__setitem__("split_strategy", "group"), c["partitioning"]["cv_strategy"].__setitem__("method", "kfold"))),
    ("E-CFG-009", "undeclared-custom-metric", "primary_metric names an undeclared custom metric", lambda c: c["modeling"].__setitem__("primary_metric", "custom:not_declared")),
    ("E-CFG-011", "unregistered-estimator", "an estimator outside the registry", lambda c: _cand(c, "random_forest").__setitem__("estimator", "system")),
    ("E-CFG-012", "scaler-on-categorical", "a scaler on a categorical variable", lambda c: _var(c, "region_code").__setitem__("scaler", "standard")),
    ("E-CFG-013", "unknown-estimator-param", "a parameter RandomForestRegressor does not have (needs estimator introspection; checked only for well-formedness)", lambda c: _cand(c, "random_forest")["params"].__setitem__("n_estimatorz", 100)),
    ("E-CFG-014", "no-features", "every independent variable is metadata and no derived features exist", _no_features),
    ("E-CFG-015", "unsupported-version", "config_version 3.0 is a newer major version", lambda c: c["project"].__setitem__("config_version", "3.0")),
    ("E-CFG-016", "two-sample-weights", "two sample_weight variables", _two_weights),
    ("E-CFG-017", "seed-in-params", "random_state set in candidate params", lambda c: _cand(c, "random_forest")["params"].__setitem__("random_state", 7)),
    ("E-CFG-018", "meta-role-not-allowed", "LGBMRegressor is not allowed as a stacking meta-estimator", lambda c: _cand(c, "stacked_ensemble")["meta_estimator"].__setitem__("estimator", "LGBMRegressor")),
    ("E-CFG-019", "ratio-arity", "ratio with a single input", lambda c: (_derived(c, "temp_squared").__setitem__("operation", "ratio"))),
    ("E-CFG-020", "input-defined-later", "a derived feature uses one defined later in the list", lambda c: _derived(c, "temp_squared").__setitem__("inputs", ["temp_bin"])),
    ("W-CFG-001", "tie-breaker-equals-primary", "tie_breaker_metric equals primary_metric", lambda c: c["modeling"].__setitem__("tie_breaker_metric", "rmse")),
    ("E-CFG-021", "metric-of-another-task", "log_loss is not a regression metric", lambda c: c["modeling"].__setitem__("primary_metric", "log_loss")),
    ("E-LEAK-001", "near-target-without-opt-in", "near_target feature without allow_near_target_in_training", lambda c: _var(c, "near_event_pressure").__setitem__("allow_near_target_in_training", False)),
    ("E-LEAK-002", "derived-from-target", "a derived feature computed from the target", lambda c: _derived(c, "temp_squared").__setitem__("inputs", ["target_yield"])),
    ("E-PLG-001", "metrics-module-missing", "custom_metrics_module does not exist", lambda c: _with_metric(c, "plugins/does_not_exist.py")),
    ("E-PLG-002", "metric-function-missing", "the declared metric function is not in the module", lambda c: _with_metric(c, "plugins/custom_metrics.py", "not_defined")),
    ("E-PLG-003", "metric-signature", "the metric function takes only y_true", lambda c: _with_metric(c, "plugins/custom_metrics.py", "only_y_true")),
    ("E-PLG-005", "plugins-module-not-set", "a plugin derived feature without feature_engineering.plugins_module", lambda c: _with_plugin(c, None)),
    ("E-PLG-006", "plugin-class-missing", "plugin_class not defined in the plugins module", lambda c: _with_plugin(c, "plugins/feature_transformers.py", plugin_class="Missing")),
    ("E-PLG-007", "plugin-params-unbound", "params the plugin constructor does not accept", lambda c: _with_plugin(c, "plugins/feature_transformers.py", params={"unknown_param": 1})),
    ("E-SEC-001", "metrics-module-outside-root", "custom_metrics_module points outside the project root", lambda c: _with_metric(c, "../outside_metrics.py")),
    ("W-PRT-001", "random-split-group-kfold", "random split with group k-fold CV (groups may straddle Train+Val and Test)", lambda c: (c["partitioning"].__setitem__("split_strategy", "random"), c["partitioning"]["cv_strategy"].__setitem__("method", "group_kfold"))),
]


def base_config() -> Cfg:
    """The reference configuration without plugin references, so no unrelated E-PLG-* can occur."""
    yaml = YAML(typ="safe", pure=True)
    cfg: Cfg = yaml.load(REFERENCE.read_text(encoding="utf-8"))
    cfg["paths"].pop("custom_metrics_module", None)
    cfg["evaluation"].pop("custom_metrics", None)
    fe = cfg["feature_engineering"]
    fe.pop("plugins_module", None)
    fe["derived_features"] = [d for d in fe["derived_features"] if d["operation"] != "plugin"]
    return cfg


def _dump(cfg: Cfg) -> str:
    yaml = YAML(typ="safe", pure=True)
    yaml.default_flow_style = False
    yaml.sort_base_mapping_type_on_output = False  # keep reference key order
    buf = io.StringIO()
    yaml.dump(cfg, buf)
    return buf.getvalue()


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "plugins").mkdir(parents=True)
    valid_plugins = REFERENCE.parent / "plugins"
    shutil.copy(valid_plugins / "feature_transformers.py", OUT / "plugins/feature_transformers.py")
    metrics = (valid_plugins / "custom_metrics.py").read_text(encoding="utf-8")
    metrics += '\n\ndef only_y_true(y_true: np.ndarray) -> float:\n    """Invalid on purpose: cannot take (y_true, y_pred) (E-PLG-003)."""\n    return float(np.mean(y_true))\n'
    (OUT / "plugins/custom_metrics.py").write_text(metrics, encoding="utf-8", newline="\n")
    header = "# expect: {code}\n# {desc}.\n# Generated by tools/generators/make_invalid_fixtures.py from the reference configuration; do not edit.\n\n"
    for code, slug, desc, mutate in CASES:
        cfg = base_config()
        mutate(cfg)
        (OUT / f"{code}-{slug}.yaml").write_text(header.format(code=code, desc=desc) + _dump(cfg), encoding="utf-8", newline="\n")
    dup = _dump(base_config()).replace("project:\n", "project:\n  random_state: 1\n", 1)
    (OUT / "E-CFG-001-duplicate-key.yaml").write_text(
        header.format(code="E-CFG-001", desc="project.random_state appears twice (duplicate keys are rejected)") + dup,
        encoding="utf-8", newline="\n")
    print(f"wrote {len(CASES) + 1} fixtures to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
