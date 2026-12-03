"""Property tests for the leakage rules (FR-ING-02, FR-FE-01, ADR-001, ADR-009).

Hypothesis generates variables with random acquisition times and opt-ins, and chains of derived features
over them (and over the target). An independent oracle written from the specification predicts every
leakage finding; the engine's data-free rules must report exactly those:

* an `after_target` variable is stripped from X (`I-LEAK-001`) and never becomes a feature;
* a `near_target` feature needs its own opt-in (`W-LEAK-001` with it, `E-LEAK-001` without);
* a derived feature's acquisition time is the latest of its inputs, transitively; deriving from the
  target or from `after_target` data is always `E-LEAK-002`, whatever the opt-ins.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from ruamel.yaml import YAML

from ml_cycle.core.domain.config_rules import config_semantics
from ml_cycle.core.domain.preprocessing import feature_specs, is_feature

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "tests/fixtures/valid/pipeline_config.yaml"
SCHEMA = Draft202012Validator(json.loads((ROOT / "specs/data/schemas/pipeline_config.schema.json")
                                         .read_text(encoding="utf-8")))
ORDER = {"long_before_target": 0, "near_target": 1, "after_target": 2}
TIMES = list(ORDER)
TARGET = "target_yield"
PROFILE = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _base() -> dict[str, Any]:
    """The reference configuration without derived features and plugin references."""
    cfg = YAML(typ="safe", pure=True).load(REFERENCE.read_text(encoding="utf-8"))
    cfg["paths"].pop("custom_metrics_module", None)
    cfg["evaluation"].pop("custom_metrics", None)
    cfg["feature_engineering"].pop("plugins_module", None)
    cfg["feature_engineering"]["derived_features"] = []
    return cfg


BASE = _base()
TEMPLATE = next(v for v in BASE["variables"] if v["name"] == "sensor_temp_c")


@st.composite
def configurations(draw: Any) -> dict[str, Any]:
    cfg = copy.deepcopy(BASE)
    numeric = []
    for i in range(draw(st.integers(min_value=1, max_value=4))):
        var = copy.deepcopy(TEMPLATE)
        var.pop("allow_near_target_in_training", None)
        var.update(name=f"x{i}", acquisition_time=draw(st.sampled_from(TIMES)))
        if draw(st.booleans()):
            var["allow_near_target_in_training"] = draw(st.booleans())
        cfg["variables"].append(var)
        numeric.append(var["name"])
    available = [*numeric, TARGET]
    for j in range(draw(st.integers(min_value=0, max_value=5))):
        operation = draw(st.sampled_from(["abs", "square", "product", "sum"]))
        arity = 1 if operation in ("abs", "square") else draw(st.integers(min_value=2, max_value=3))
        inputs = draw(st.lists(st.sampled_from(available), min_size=arity, max_size=arity, unique=True)
                      if len(available) >= arity else st.nothing())
        derived: dict[str, Any] = {"name": f"d{j}", "operation": operation, "inputs": inputs}
        if draw(st.booleans()):
            derived["allow_near_target_in_training"] = draw(st.booleans())
        cfg["feature_engineering"]["derived_features"].append(derived)
        available.append(derived["name"])
    return cfg


def expected_leakage(cfg: dict[str, Any]) -> set[tuple[str, str]]:
    """(code, name) of every leakage finding, derived from the specification text alone."""
    found: set[tuple[str, str]] = set()
    acquisition: dict[str, str] = {}
    from_target: dict[str, bool] = {}
    for v in cfg["variables"]:
        acquisition[v["name"]] = v["acquisition_time"]
        from_target[v["name"]] = v["dependency"] == "dependent"
        if v["dependency"] == "dependent":
            continue
        if v["acquisition_time"] == "after_target":
            found.add(("I-LEAK-001", v["name"]))
        elif v["acquisition_time"] == "near_target" and v["dependency"] == "independent":
            found.add(("W-LEAK-001" if v.get("allow_near_target_in_training") else "E-LEAK-001", v["name"]))
    for d in cfg["feature_engineering"]["derived_features"]:
        latest = max((acquisition[i] for i in d["inputs"]), key=ORDER.__getitem__)
        tainted = any(from_target[i] for i in d["inputs"])
        if tainted or latest == "after_target":
            found.add(("E-LEAK-002", d["name"]))
            latest = "after_target"
        elif latest == "near_target":
            found.add(("W-LEAK-001" if d.get("allow_near_target_in_training") else "E-LEAK-001", d["name"]))
        acquisition[d["name"]], from_target[d["name"]] = latest, tainted
    return found


def reported_leakage(findings: list[str]) -> set[tuple[str, str]]:
    out = set()
    for finding in findings:
        code, message = finding.split(": ", 1)
        if "-LEAK-" in code:
            out.add((code, message.removeprefix("derived feature ").split(" ")[0]))
    return out


@PROFILE
@given(cfg=configurations())
def test_leakage_findings_match_the_specification(cfg: dict[str, Any]) -> None:
    assert not list(SCHEMA.iter_errors(cfg)), "the generator must produce schema-valid configurations"
    findings = config_semantics(cfg, REFERENCE.parent, ROOT)
    assert reported_leakage(findings) == expected_leakage(cfg)


@PROFILE
@given(cfg=configurations())
def test_after_target_variables_and_the_target_never_become_features(cfg: dict[str, Any]) -> None:
    columns = {spec.name for spec in feature_specs(cfg, [], set())}
    for v in cfg["variables"]:
        if v["dependency"] == "dependent" or v["acquisition_time"] == "after_target":
            assert v["name"] not in columns and not is_feature(v)
