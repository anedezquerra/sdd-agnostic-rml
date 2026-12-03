"""The acceptance-scenario selector (tools/ci/affected_acceptance.py) used on pull requests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("affected_acceptance", ROOT / "tools/ci/affected_acceptance.py")
assert _spec and _spec.loader
sel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sel)

CLOSURES = sel.stage_closures()


def _select(*changed: str) -> list[str] | None:
    return sel.select(list(changed), ROOT, CLOSURES)


def test_every_bound_scenario_has_a_stage_set():
    stages = sel.scenario_stages(ROOT)
    bound = sel.bindings(ROOT)
    assert bound and all((feature, name) in stages for _, feature, name in bound)


def test_shared_ground_selects_everything():
    for path in ("tests/acceptance/harness.py", "tests/acceptance/steps_train.py", "pyproject.toml",
                 "constraints.txt", "specs/data/schemas/pipeline_config.schema.json",
                 "specs/behavior/matrices/estimator-registry.csv", "src/ml_cycle/generated/contract.py",
                 "tests/fixtures/valid/pipeline_config.yaml", ".github/workflows/sdd-ci.yml"):
        assert _select(path) is None, path


def test_documentation_selects_nothing():
    assert _select("README.md", "FILES.md", "specs/agnostic_regression_ml_lifecycle_specification.md",
                   ".claude/skills/spec-change/SKILL.md") == []


def test_a_feature_file_selects_its_own_scenarios_only():
    chosen = _select("specs/behavior/features/prediction.feature")
    assert chosen and all("::test_prediction__" in node for node in chosen)
    assert len(chosen) == sum(1 for _, f, _ in sel.bindings(ROOT) if f == "prediction.feature")


def test_an_engine_module_selects_the_scenarios_of_the_stages_that_import_it():
    eda_only = _select("src/ml_cycle/core/domain/eda.py")
    assert eda_only is not None and 0 < len(eda_only) < len(sel.bindings(ROOT))
    runs = sel.scenario_stages(ROOT)
    picked = {node.split("::")[1] for node in eda_only}
    for _, feature, name in sel.bindings(ROOT):
        if "eda" in runs[(feature, name)]:
            assert sel.slug(feature, name) in picked, (feature, name)


def test_the_cli_and_configuration_loader_affect_every_scenario():
    total = len(sel.bindings(ROOT))
    for path in ("src/ml_cycle/adapters/inbound/cli.py", "src/ml_cycle/shared/config/loader.py"):
        assert len(_select(path) or []) == total, path


def test_scenarios_that_predict_or_evaluate_also_count_the_training_stages():
    for stages in sel.scenario_stages(ROOT).values():
        if stages & {"predict", "evaluate"}:
            assert {"validate", "train"} <= stages
