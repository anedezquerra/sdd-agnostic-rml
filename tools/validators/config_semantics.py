"""Re-export of the engine's data-free configuration rules for `make spec-lint`.

The rules live in src/ml_cycle/core/domain/config_rules.py so that the engine and the
specification checks share one implementation.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ml_cycle.core.domain.config_rules import config_semantics, errors  # noqa: E402,F401
