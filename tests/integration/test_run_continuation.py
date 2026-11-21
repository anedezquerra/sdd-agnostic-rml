"""Run continuation (--run-id) against real manifests: the RESOLVE_RUN guards of the lifecycle state machine.

The acceptance scenarios for most of these guards also need a successful eda stage, so until it exists
this module pins down the resolution behaviour directly, using eda as the continued stage (FR-RUN-02…04, FR-VER-03).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from ml_cycle.adapters.inbound.cli import main

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/fixtures/generators"))
from synthetic import make_synthetic_regression, write_dataset  # noqa: E402


class Run:
    """A project with one validated run and helpers to continue it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        shutil.copy(ROOT / "tests/fixtures/valid/pipeline_config.yaml", root / "pipeline_config.yaml")
        shutil.copytree(ROOT / "tests/fixtures/valid/plugins", root / "plugins")
        write_dataset(make_synthetic_regression(), root / "data/raw/dataset.csv")
        assert self.cli("--stage", "validate") == 0
        (path,) = self.manifests_dir.glob("*-run-manifest.json")
        self.run_id = json.loads(path.read_text(encoding="utf-8"))["run_id"]

    @property
    def manifests_dir(self) -> Path:
        return self.root / "artifacts/manifests"

    @property
    def manifest_path(self) -> Path:
        return self.manifests_dir / f"{self.run_id}-run-manifest.json"

    @property
    def lock_path(self) -> Path:
        return self.manifests_dir / f"{self.run_id}.lock"

    def cli(self, *args: str) -> int:
        return main(["--config", str(self.root / "pipeline_config.yaml"), *args])

    def resume(self, stage: str) -> int:
        return self.cli("--stage", stage, "--run-id", self.run_id)

    def manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def edit(self, **stages: dict[str, Any]) -> None:
        manifest = self.manifest()
        manifest["stages"].update(stages)
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def codes(self) -> list[str]:
        return [e["code"] for log in sorted((self.root / "logs").glob("*.log"))
                for e in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if e.get("code")]


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path)


def _schema_errors(manifest: dict[str, Any]) -> list[str]:
    schema = json.loads((ROOT / "specs/data/schemas/run_manifest.schema.json").read_text(encoding="utf-8"))
    return [f"{list(e.absolute_path)}: {e.message}" for e in Draft202012Validator(schema).iter_errors(manifest)]


def test_continued_stage_is_entered_in_the_same_run(run: Run) -> None:
    """eda continues the run; the not-yet-implemented stage fails cleanly inside the same run."""
    assert run.resume("eda") == 1
    manifest = run.manifest()
    assert manifest["stages"]["validate"]["status"] == "completed"
    assert manifest["stages"]["eda"]["status"] == "failed"
    assert manifest["stages"]["eda"]["errors"] == ["E-INT-001"]
    assert not run.lock_path.exists()
    assert not _schema_errors(manifest)
    assert len(list(run.manifests_dir.glob("*-run-manifest.json"))) == 1, "no new run is created"


def test_failed_stage_can_be_retried_and_skipped_stage_cannot(run: Run) -> None:
    assert run.resume("eda") == 1
    assert run.resume("eda") == 1  # retried: still failing only because eda is not implemented yet
    assert run.codes()[-1] == "E-INT-001"
    run.edit(eda={"status": "skipped"})  # what a train run without eda records
    assert run.resume("eda") == 1
    assert run.codes()[-1] == "E-RUN-001", "eda was skipped by train; stage order is fixed"


def test_completed_stage_is_immutable(run: Run) -> None:
    before = run.manifest_path.read_bytes()
    run.edit(eda={"status": "completed"})
    edited = run.manifest_path.read_bytes()
    assert run.resume("eda") == 1
    assert run.codes()[-1] == "E-RUN-001"
    assert run.manifest_path.read_bytes() == edited != before


def test_changed_configuration_is_rejected(run: Run) -> None:
    config = run.root / "pipeline_config.yaml"
    config.write_text(config.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    before = run.manifest_path.read_bytes()
    assert run.resume("train") == 1
    assert run.codes()[-1] == "E-RUN-003"
    assert run.manifest_path.read_bytes() == before, "resolution failures write nothing to the run"


def test_evaluate_needs_a_trained_run(run: Run) -> None:
    assert run.resume("evaluate") == 1
    assert run.codes()[-1] == "E-RUN-002"


@pytest.mark.parametrize("run_id", ["../../etc/passwd", "2026-11-13", "latest"])
def test_malformed_run_ids_are_unknown_runs(run: Run, run_id: str) -> None:
    assert run.cli("--stage", "train", "--run-id", run_id) == 1
    assert run.codes()[-1] == "E-RUN-002"


def test_stale_lock_is_reclaimed(run: Run) -> None:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    run.lock_path.write_text(json.dumps({"host": socket.gethostname(), "pid": dead.pid, "started_at": "x"}))
    assert run.resume("eda") == 1  # reaches the (unimplemented) stage, so the lock was taken over
    assert "W-RUN-001" in run.codes()
    # Only invocation notices carry over; configuration notices stay with the validate stage.
    assert run.manifest()["stages"]["eda"]["warnings"] == ["W-CLI-001", "W-RUN-001"]
    assert not run.lock_path.exists()


def test_lock_on_another_host_is_never_reclaimed(run: Run) -> None:
    run.lock_path.write_text(json.dumps({"host": "elsewhere", "pid": os.getpid(), "started_at": "x"}))
    assert run.resume("train") == 1
    assert run.codes()[-1] == "E-RUN-004"
    assert run.lock_path.exists(), "a lock held by someone else is left alone"


def test_tampered_partition_fails_the_stage(run: Run) -> None:
    train_split = next(a for a in run.manifest()["stages"]["validate"]["artifacts"] if a["kind"] == "train_split")
    Path(train_split["path"]).write_bytes(b"not parquet")
    assert run.resume("eda") == 1
    stage = run.manifest()["stages"]["eda"]
    assert stage["status"] == "failed" and stage["errors"] == ["E-RUN-006"]
