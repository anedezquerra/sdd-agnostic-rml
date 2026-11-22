"""HITL overrides (FR-HITL-01…03, ADR-006) against real runs.

The scenarios in hitl-overrides.feature start from a completed eda stage, which does not exist yet. These tests
create the run with validate instead and continue it with train, so the overrides file is still written after the
run was created and read only when train starts.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytest
from jsonschema import Draft202012Validator
from ruamel.yaml import YAML

from ml_cycle.adapters.inbound.cli import main

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/fixtures/generators"))
from synthetic import make_synthetic_regression, write_dataset  # noqa: E402

OVERRIDES = "hitl_overrides.yaml"


class Run:
    """A validated run whose base configuration points to an overrides file that does not exist yet."""

    def __init__(self, root: Path, tuning: bool = False) -> None:
        self.root = root
        yaml = YAML(typ="safe", pure=True)
        cfg = yaml.load((ROOT / "tests/fixtures/valid/pipeline_config.yaml").read_text(encoding="utf-8"))
        cfg["paths"]["hitl_overrides"] = OVERRIDES
        cfg["hyperparameter_tuning"]["enabled"] = tuning
        with (root / "pipeline_config.yaml").open("w", encoding="utf-8") as fh:
            yaml.dump(cfg, fh)
        self.cfg = cfg
        shutil.copytree(ROOT / "tests/fixtures/valid/plugins", root / "plugins")
        write_dataset(make_synthetic_regression(), root / "data/raw/dataset.csv")
        assert self.cli("--stage", "validate") == 0
        (path,) = (root / "artifacts/manifests").glob("*-run-manifest.json")
        self.run_id = json.loads(path.read_text(encoding="utf-8"))["run_id"]
        self.manifest_path = path

    def cli(self, *args: str) -> int:
        return main(["--config", str(self.root / "pipeline_config.yaml"), *args])

    def write(self, text: str) -> None:
        (self.root / OVERRIDES).write_text(text, encoding="utf-8")

    def train(self) -> int:
        return self.cli("--stage", "train", "--run-id", self.run_id)

    def manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def events(self) -> list[dict[str, Any]]:
        return [json.loads(line) for log in sorted((self.root / "logs").glob("*.log"))
                for line in log.read_text(encoding="utf-8").splitlines()]

    def failure(self) -> tuple[list[str], str]:
        stage = self.manifest()["stages"]["train"]
        assert stage["status"] == "failed"
        messages = " ".join(e["message"] for e in self.events() if (e.get("code") or "").startswith("E-"))
        return stage["errors"], messages

    def artifacts(self, kind: str) -> list[dict[str, Any]]:
        return [a for a in self.manifest()["stages"]["train"]["artifacts"] if a["kind"] == kind]


def _manifest_schema_errors(manifest: dict[str, Any]) -> list[str]:
    schema = json.loads((ROOT / "specs/data/schemas/run_manifest.schema.json").read_text(encoding="utf-8"))
    return [f"{list(e.absolute_path)}: {e.message}" for e in Draft202012Validator(schema).iter_errors(manifest)]


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path)


def test_reference_overrides_are_applied_and_audited(tmp_path: Path) -> None:
    run = Run(tmp_path, tuning=True)  # the reference overrides switch tuning off
    shutil.copy(ROOT / "tests/fixtures/valid/hitl_overrides.yaml", tmp_path / OVERRIDES)
    assert run.train() == 0

    manifest = run.manifest()
    assert not _manifest_schema_errors(manifest)
    hitl = manifest["hitl"]
    assert hitl["overrides_path"] == OVERRIDES and len(hitl["overrides_sha256"]) == 64
    assert {c["key"]: (c["before"], c["after"]) for c in hitl["applied"]} == {
        "variables[sensor_temp_c].imputation": ("median", "knn"),
        "variables[region_code].exclude_from_training": (False, True),
        "analytic_eda.outlier_detection.training_action": ("flag_only", "winsorize"),
        "modeling.candidates[xgboost_reg].enabled": (True, False),
        "hyperparameter_tuning.enabled": (True, False),
    }

    (report,) = run.artifacts("training_report")
    text = Path(report["path"]).read_text(encoding="utf-8")
    section = text.split("## 2. HITL Overrides")[1].split("## 3.")[0]
    rows = [line for line in section.splitlines() if line.startswith("|")][2:]
    assert len(rows) == 5
    assert "| variables\\[sensor\\_temp\\_c\\].imputation | median | knn |" in section  # SEC-08 escaping
    assert hitl["overrides_sha256"] in text
    assert "Tuning disabled." in text

    cv = pd.read_parquet(run.artifacts("cv_metrics")[0]["path"])
    assert "xgboost_reg" not in set(cv["model_name"])

    champion = next(a for a in run.artifacts("model_bundle") if a["role"] in ("champion", "baseline_champion"))
    bundle = joblib.load(champion["path"])
    meta = bundle["metadata"]
    assert meta["hitl_overrides_sha256"] == hitl["overrides_sha256"]
    snapshot = {v["name"]: v for v in meta["config_snapshot"]["variables"]}
    assert snapshot["sensor_temp_c"]["imputation"] == "knn"
    assert not any(n == "region_code" or n.startswith("region_code_") for n in meta["feature_names"])
    preprocess = bundle["pipeline"].named_steps["preprocess"]
    assert "KNNImputer" in repr(preprocess.column_transformer_)
    assert "Winsorizer" in repr(preprocess.column_transformer_)


@pytest.mark.parametrize("key, value", [
    ("variables[near_event_pressure].acquisition_time", "long_before_target"),
    ("variables[near_event_pressure].allow_near_target_in_training", True),
    ("variables[post_inspection_notes].dependency", "independent"),
    ("variables[sensor_temp_c].type", "categorical"),
    ("partitioning.test_size", 0.1),
    ("project.random_state", 7),
    ("modeling.min_baseline_lift_pct", 0.0),
])
def test_keys_outside_the_allow_list_are_rejected(run: Run, key: str, value: Any) -> None:
    run.write(_document(key, value))
    assert run.train() == 1
    errors, messages = run.failure()
    assert errors == ["E-HITL-002"] and key in messages
    assert not run.artifacts("model_bundle")


@pytest.mark.parametrize("key, value", [
    ("variables[not_a_variable].scaler", "minmax"),
    ("modeling.candidates[not_a_model].enabled", False),
])
def test_unknown_names_are_rejected(run: Run, key: str, value: Any) -> None:
    run.write(_document(key, value))
    assert run.train() == 1
    assert run.failure()[0] == ["E-HITL-003"]


@pytest.mark.parametrize("text", [None, "variables: [unclosed\n", "just a string\n"])
def test_missing_or_malformed_file_is_fatal(run: Run, text: str | None) -> None:
    if text is not None:
        run.write(text)
    assert run.train() == 1
    assert run.failure()[0] == ["E-HITL-001"]


def test_invalid_value_for_an_allowed_key_is_rejected(run: Run) -> None:
    run.write(_document("variables[sensor_temp_c].scaler", "quantile"))
    assert run.train() == 1
    errors, messages = run.failure()
    assert errors == ["E-HITL-002"] and "variables[sensor_temp_c].scaler" in messages


def test_overrides_that_leave_no_feature_are_rejected_after_merging(run: Run) -> None:
    features = [v["name"] for v in run.cfg["variables"] if v.get("dependency") == "independent"]
    derived = [d["name"] for d in run.cfg["feature_engineering"]["derived_features"]]
    run.write(json.dumps({"variables": [{"name": n, "exclude_from_training": True} for n in features + derived]}))
    assert run.train() == 1
    assert run.failure()[0] == ["E-CFG-014"]


def test_disabling_every_candidate_leaves_the_baseline_as_champion(run: Run) -> None:
    names = [c["name"] for c in run.cfg["modeling"]["candidates"]]
    run.write(json.dumps({"modeling": {"candidates": [{"name": n, "enabled": False} for n in names]}}))
    assert run.train() == 0
    assert [a["role"] for a in run.artifacts("model_bundle")] == ["baseline_champion"]


def test_merged_configuration_is_revalidated_and_disabled_candidates_stay_in_ensembles(run: Run) -> None:
    run.write(json.dumps({"variables": [{"name": "region_code", "imputation": "constant"}],
                          "modeling": {"candidates": [{"name": "lightgbm_reg", "enabled": False}]}}))
    assert run.train() == 0
    cv = pd.read_parquet(run.artifacts("cv_metrics")[0]["path"])
    assert "lightgbm_reg" not in set(cv["model_name"]) and "stacked_ensemble" in set(cv["model_name"])


def _document(key: str, value: Any) -> str:
    """An overrides document setting one key written as ``a.b[name].c``."""
    doc: dict[str, Any] = {}
    node: Any = doc
    parts = key.replace("]", "").split(".")
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if "[" in part:
            field, name = part.split("[")
            item = {"name": name}
            node.setdefault(field, []).append(item)
            node = item
        elif last:
            node[part] = value
        else:
            node = node.setdefault(part, {})
    return json.dumps(doc)
