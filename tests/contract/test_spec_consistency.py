"""Contract tests for the specification set.

These run before any implementation exists: they guarantee that schemas, fixtures,
decision tables, feature files and the main specification agree with each other.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("validate_specs", ROOT / "tools/validators/validate_specs.py")
assert _spec and _spec.loader
validate_specs = importlib.util.module_from_spec(_spec)
sys.modules["validate_specs"] = validate_specs
_spec.loader.exec_module(validate_specs)


@pytest.mark.parametrize("name", list(validate_specs.CHECKS))
def test_spec_check(name: str) -> None:
    problems = validate_specs.CHECKS[name](ROOT)
    assert not problems, "\n".join(problems)


def _schema(name: str) -> Draft202012Validator:
    return Draft202012Validator(json.loads((ROOT / validate_specs.SCHEMAS[name]).read_text(encoding="utf-8")))


def _reference() -> dict[str, Any]:
    return validate_specs.load_yaml(ROOT / validate_specs.REFERENCE_CONFIG)


def _var(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    return next(v for v in cfg["variables"] if v["name"] == name)


MUTATIONS = {
    "negative dpi": lambda c: c["visual_eda"]["layout"].__setitem__("dpi", -300),
    "test_size above 1": lambda c: c["partitioning"].__setitem__("test_size", 1.5),
    "unknown split": lambda c: c["partitioning"].__setitem__("split_strategy", "shuffle"),
    "unknown variable type": lambda c: _var(c, "sensor_temp_c").__setitem__("type", "float"),
    "string seed": lambda c: c["project"].__setitem__("random_state", "forty-two"),
    "negative weight": lambda c: c["analytic_eda"]["outlier_detection"]["methods"]["modified_z_score"].__setitem__("weight", -0.1),
    "path traversal in name": lambda c: c["modeling"]["candidates"][0].__setitem__("name", "../evil"),
    "url input path": lambda c: c["paths"].__setitem__("input_data", "https://x/y.csv"),
    "ordinal without categories": lambda c: _var(c, "service_tier").pop("categories"),
    "constant imputation without fill": lambda c: _var(c, "region_code").pop("fill_value"),
    "temporal split without column": lambda c: (
        c["partitioning"].__setitem__("split_strategy", "temporal"),
        c["partitioning"].pop("temporal_column"),
    ),
    "misspelled key": lambda c: c["modeling"].__setitem__("primary_metrc", "rmse"),
    "empty custom metric": lambda c: c["modeling"].__setitem__("primary_metric", "custom:"),
    "stacking with one base": lambda c: c["modeling"]["candidates"][3].__setitem__("base_estimators", ["x"]),
    "single with meta estimator": lambda c: c["modeling"]["candidates"][0].__setitem__("meta_estimator", {"estimator": "Ridge"}),
    "extract features on numeric": lambda c: _var(c, "sensor_temp_c").__setitem__("extract_features", ["year"]),
    "categorical target": lambda c: _var(c, "target_yield").__setitem__("type", "categorical"),
    "missing project": lambda c: c.pop("project"),
    "missing config_version": lambda c: c["project"].pop("config_version"),
    "malformed config_version": lambda c: c["project"].__setitem__("config_version", "two"),
    "onehot cap below 2": lambda c: _var(c, "region_code").__setitem__("max_onehot_categories", 1),
    "zero psi threshold": lambda c: c["prediction"].__setitem__("drift_psi_warning", 0),
    "plugin without class": lambda c: _derived(c, "temp_vs_tier").pop("plugin_class"),
    "plugin without outputs": lambda c: _derived(c, "temp_vs_tier").pop("outputs"),
    "outputs on a declarative op": lambda c: _derived(c, "temp_squared").__setitem__("outputs", [{"name": "x", "type": "numerical"}]),
    "unknown operation": lambda c: _derived(c, "temp_squared").__setitem__("operation", "lag"),
    "derived name with slash": lambda c: _derived(c, "temp_squared").__setitem__("name", "a/b"),
    "derived feature without inputs": lambda c: _derived(c, "temp_squared").__setitem__("inputs", []),
}


def _derived(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    return next(d for d in cfg["feature_engineering"]["derived_features"] if d["name"] == name)


@pytest.mark.parametrize("mutation", list(MUTATIONS))
def test_schema_rejects_invalid_configuration(mutation: str) -> None:
    cfg = copy.deepcopy(_reference())
    MUTATIONS[mutation](cfg)
    assert list(_schema("pipeline_config").iter_errors(cfg)), f"schema accepted: {mutation}"


def test_yaml_loader_rejects_duplicate_keys() -> None:
    from ruamel.yaml.constructor import DuplicateKeyError

    yaml = validate_specs.YAML(typ="safe", pure=True)
    yaml.allow_duplicate_keys = False
    with pytest.raises(DuplicateKeyError):
        yaml.load("partitioning:\n  test_size: 0.2\n  test_size: 0.3\n")


def test_yaml_loader_uses_yaml_1_2_semantics() -> None:
    yaml = validate_specs.YAML(typ="safe", pure=True)
    doc = yaml.load("low: 1e-8\nflag: no\n")
    assert doc == {"low": 1e-8, "flag": "no"}


def test_example_run_manifest_is_valid() -> None:
    sha = "0" * 64
    manifest = {
        "schema_version": "1.1",
        "run_id": "2026-11-19-140301",
        "project_name": "agnostic_regression_cycle",
        "created_at": "2026-11-19T14:03:01Z",
        "kind": "training",
        "config_sha256": sha,
        "dataset_sha256": sha,
        "custom_metrics_module_sha256": None,
        "feature_plugins_module_sha256": sha,
        "stages": {
            "validate": {
                "status": "completed",
                "artifacts": [{"kind": "test_split", "path": "artifacts/temp/2026-11-19-140301-test.parquet", "sha256": sha}],
                "errors": [],
                "warnings": ["W-PRT-003", "I-LEAK-001"],
            },
            "eda": {"status": "skipped"},
        },
        "promotion": None,
        "environment": {"python_version": "3.11.9", "platform": "linux", "packages": {"scikit-learn": "1.5.2"}},
    }
    errors = list(_schema("run_manifest").iter_errors(manifest))
    assert not errors, [e.message for e in errors]


def test_text_hygiene_skips_git_ignored_files(tmp_path: Path) -> None:
    import subprocess

    stale = "see " + "src/" + "core/x.py\n"  # split so this file does not trip the check itself
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored/notes.md").write_text(stale, encoding="utf-8")
    (tmp_path / "tracked.md").write_text(stale, encoding="utf-8")
    assert validate_specs.check_text_hygiene(tmp_path) == ["tracked.md: stale pre-ADR-004 source path"]


def test_scenario_bindings_report_unbound_and_unknown_scenarios(monkeypatch: pytest.MonkeyPatch) -> None:
    (first, *rest) = validate_specs.bound_scenarios(ROOT)
    monkeypatch.setattr(validate_specs, "bound_scenarios", lambda root: [*rest, (first[0], first[1], "Renamed")])
    problems = validate_specs.check_scenario_bindings(ROOT)
    assert f"{first[0]}: binds unknown scenario {first[1]}: 'Renamed'" in problems
    assert f"{first[1]}: scenario {first[2]!r} is not bound in tests/acceptance" in problems


def test_feature_tags_report_a_tag_outside_the_vocabulary(monkeypatch: pytest.MonkeyPatch) -> None:
    tags = [("x.feature", "stage-train"), ("x.feature", "NFR-OPS"), ("x.feature", "hitl"), ("x.feature", "stage-trian")]
    monkeypatch.setattr(validate_specs, "feature_tags", lambda root: tags)
    assert validate_specs.check_feature_tags(ROOT) == [
        "x.feature: tag @stage-trian is not in the tag table of specs/behavior/features/README.md"]


def _dist(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def test_constraints_pin_every_declared_dependency():
    """constraints.txt (make lock) pins each runtime and dev dependency of pyproject.toml."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = {_dist(re.match(r"[A-Za-z0-9_.\-]+", r).group()) for r in
                project["dependencies"] + project["optional-dependencies"]["dev"]}
    pinned = {_dist(m) for m in re.findall(r"^([A-Za-z0-9_.\-]+)==", (ROOT / "constraints.txt").read_text(
        encoding="utf-8"), flags=re.M)}
    assert not declared - pinned, f"run make lock: {sorted(declared - pinned)} not pinned in constraints.txt"
