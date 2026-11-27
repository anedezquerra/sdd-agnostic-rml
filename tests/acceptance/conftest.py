"""Step definitions for the feature files (specs/behavior/features/steps.md).

Each step is declared in the catalogue's own syntax with named parameters, e.g.
`{key:string}`, so a definition can be compared with its catalogue entry at a glance.
The shared harness (parsers, `Project`, spies, fixtures) lives in harness.py and the step
definitions in one module per domain (steps_*.py). pytest-bdd registers each step as a fixture
in the module that defines it, so this conftest re-exports them all, along with the harness
fixtures, so that every scenario module sees every step.
"""

from __future__ import annotations

from harness import _block_network, project  # noqa: F401  (fixtures)
from steps_config import *  # noqa: F403
from steps_data import *  # noqa: F403
from steps_eda import *  # noqa: F403
from steps_evaluate import *  # noqa: F403
from steps_operations import *  # noqa: F403
from steps_outcomes import *  # noqa: F403
from steps_predict import *  # noqa: F403
from steps_train import *  # noqa: F403
