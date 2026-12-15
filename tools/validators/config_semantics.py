"""Re-export of the engine's data-free configuration rules for `make spec-lint`.

The rules live in src/ml_cycle/core/domain/config_rules.py so that the engine and the
specification checks share one implementation. The engine is installed (`make install`), so it is
imported as a package.
"""

from ml_cycle.core.domain.config_rules import config_semantics, errors  # noqa: F401
