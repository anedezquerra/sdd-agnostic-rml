"""End-to-end smoke tests: the installed engine run as a separate process, the way a user runs it.

The acceptance harness calls the CLI in-process, so it cannot see packaging problems: a missing module or
data file in the installed package, a broken `python -m ml_cycle.cli` entry point, exit codes lost between
the process and the shell, or output that only appears on a real stdout/stderr. These tests run
`python -m ml_cycle.cli` in a scratch project built from the reference configuration and synthetic data.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from synthetic import make_synthetic_regression, write_dataset

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/valid"


def _cli(project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "ml_cycle.cli", *args], cwd=project, capture_output=True,
                          encoding="utf-8", errors="replace", timeout=600)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    shutil.copy(FIXTURES / "pipeline_config.yaml", tmp_path / "pipeline_config.yaml")
    shutil.copytree(FIXTURES / "plugins", tmp_path / "plugins")
    write_dataset(make_synthetic_regression(n_rows=300), tmp_path / "data/raw/dataset.csv")
    return tmp_path


def test_validate_runs_as_a_process_and_records_a_completed_run(project: Path) -> None:
    result = _cli(project, "--config", "pipeline_config.yaml", "--stage", "validate")
    assert result.returncode == 0, result.stdout + result.stderr
    manifests = list((project / "artifacts/manifests").glob("*-run-manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["stages"]["validate"]["status"] == "completed"
    assert all(Path(a["path"]).is_file() for a in manifest["stages"]["validate"]["artifacts"])
    assert list((project / "logs").glob("*.log")), "no JSON Lines log was written"


@pytest.mark.parametrize("args", [["--stage", "validate"], ["--config", "pipeline_config.yaml", "--stage", "nope"]])
def test_usage_errors_exit_with_code_2_before_any_run(project: Path, args: list[str]) -> None:
    result = _cli(project, *args)
    assert result.returncode == 2, result.stdout + result.stderr
    assert not (project / "artifacts/manifests").exists(), "a usage error must not create a run"


def test_an_invalid_configuration_exits_with_code_1_and_names_the_code(project: Path) -> None:
    config = project / "pipeline_config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("random_state: 42", "random_state: 42\n  random_state: 7", 1),
                      encoding="utf-8")
    result = _cli(project, "--config", "pipeline_config.yaml", "--stage", "validate")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "E-CFG-001" in result.stdout + result.stderr


def test_the_built_wheel_ships_every_module_and_the_generated_specifications(tmp_path: Path) -> None:
    """An editable install reads src/ directly; only a built wheel shows what users would get."""
    # Python 3.12+ environments do not ship setuptools; without it, let pip fetch the backend in isolation.
    isolation = ["--no-build-isolation"] if importlib.util.find_spec("setuptools") else []
    build = subprocess.run([sys.executable, "-m", "pip", "wheel", str(ROOT), "--no-deps", *isolation,
                            "-w", str(tmp_path), "-q"], capture_output=True, encoding="utf-8", timeout=600)
    assert build.returncode == 0, build.stdout + build.stderr
    wheel = next(tmp_path.glob("sdd_ml_regression-*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        shipped = set(archive.namelist())
    src = ROOT / "src"
    modules = {p.relative_to(src).as_posix() for p in (src / "ml_cycle").rglob("*.py")}
    specs = {p.relative_to(src).as_posix() for p in (src / "ml_cycle/generated/specs").rglob("*")
             if p.suffix in {".json", ".csv"}}
    assert modules <= shipped, f"modules missing from the wheel: {sorted(modules - shipped)[:5]}"
    assert specs and specs <= shipped, f"generated specs missing from the wheel: {sorted(specs - shipped)[:5]}"
