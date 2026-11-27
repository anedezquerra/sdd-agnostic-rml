"""Test-session settings shared by every suite.

Native thread pools are limited to one thread per process before any ML library is imported. The datasets
in the tests are small, so a single-threaded train run is faster than a multithreaded one (about 300 s against
385 s for the reference configuration), and parallel workers (`pytest -n auto`) do not oversubscribe the CPUs.
Variables already set in the environment win.

Feature-file tags are registered as pytest markers (see pytest_configure).
"""

import os
import re
from pathlib import Path

import pytest

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

FEATURES = Path(__file__).resolve().parents[1] / "specs/behavior/features"


def pytest_configure(config: pytest.Config) -> None:
    """Register every feature-file tag as a marker: pytest-bdd turns tags into marks, and pytest runs with
    --strict-markers. `make spec-lint` checks the tags themselves against the features README."""
    tags = {tag for f in FEATURES.glob("*.feature") for line in f.read_text(encoding="utf-8").splitlines()
            if line.lstrip().startswith("@") for tag in re.findall(r"@(\S+)", line.split("#")[0])}
    for tag in sorted(tags):
        config.addinivalue_line("markers", f"{tag}: feature-file tag")
