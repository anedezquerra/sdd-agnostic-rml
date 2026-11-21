"""Test-session settings shared by every suite.

Native thread pools are limited to one thread per process before any ML library is imported. The datasets
in the tests are small, so a single-threaded train run is faster than a multithreaded one (about 300 s against
385 s for the reference configuration), and parallel workers (`pytest -n auto`) do not oversubscribe the CPUs.
Variables already set in the environment win.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
