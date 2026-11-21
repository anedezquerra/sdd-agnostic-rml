"""A real validate run produces a manifest that satisfies its schema and verifiable artifacts."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator

from ml_cycle.adapters.inbound.cli import main
from ml_cycle.adapters.outbound.files import sha256_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/fixtures/generators"))
from synthetic import make_synthetic_regression, write_dataset  # noqa: E402


def _project(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "tests/fixtures/valid/pipeline_config.yaml", tmp_path / "pipeline_config.yaml")
    shutil.copytree(ROOT / "tests/fixtures/valid/plugins", tmp_path / "plugins")
    write_dataset(make_synthetic_regression(), tmp_path / "data/raw/dataset.csv")
    return tmp_path


def test_validate_run_manifest_and_artifacts(tmp_path: Path) -> None:
    project = _project(tmp_path)
    previous = Path.cwd()
    os.chdir(project)
    try:
        assert main(["--config", "pipeline_config.yaml", "--stage", "validate"]) == 0
    finally:
        os.chdir(previous)
    manifests = list((project / "artifacts/manifests").glob("*-run-manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    schema = json.loads((ROOT / "specs/data/schemas/run_manifest.schema.json").read_text(encoding="utf-8"))
    errors = list(Draft202012Validator(schema).iter_errors(manifest))
    assert not errors, [f"{list(e.absolute_path)}: {e.message}" for e in errors]

    assert manifest["dataset_sha256"] == sha256_file(project / "data/raw/dataset.csv")
    stage = manifest["stages"]["validate"]
    assert stage["status"] == "completed" and not stage["errors"]
    for artifact in stage["artifacts"]:
        assert sha256_file(Path(artifact["path"])) == artifact["sha256"]
    assert not list((project / "artifacts/manifests").glob("*.lock")), "lock must be released"

    run_id = manifest["run_id"]
    snapshot = pd.read_parquet(project / f"artifacts/temp/{run_id}-validated-data.parquet")
    train = pd.read_parquet(project / f"artifacts/temp/{run_id}-train.parquet")
    test = pd.read_parquet(project / f"artifacts/temp/{run_id}-test.parquet")
    assert len(train) + len(test) == len(snapshot) == 1000
    assert not set(train["record_id"]) & set(test["record_id"])
    assert sorted(train["_cv_fold"].unique()) == [0, 1, 2, 3, 4]


def test_validate_is_deterministic(tmp_path: Path) -> None:
    ids = []
    for name in ("a", "b"):
        project = _project(tmp_path / name)
        assert main(["--config", str(project / "pipeline_config.yaml"), "--stage", "validate"]) == 0
        run_id = json.loads(next((project / "artifacts/manifests").glob("*.json")).read_text(encoding="utf-8"))["run_id"]
        ids.append(sorted(pd.read_parquet(project / f"artifacts/temp/{run_id}-test.parquet")["record_id"]))
    assert ids[0] == ids[1]
