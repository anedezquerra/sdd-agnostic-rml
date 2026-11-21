"""Tests for the breaking-change classifier behind `make spec-diff` (ADR-008)."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("spec_diff", ROOT / "tools/validators/spec_diff.py")
assert _spec and _spec.loader
spec_diff = importlib.util.module_from_spec(_spec)
sys.modules["spec_diff"] = spec_diff
_spec.loader.exec_module(spec_diff)

BASE: dict[str, Any] = {
    "type": "object",
    "additionalProperties": True,
    "required": ["a"],
    "properties": {
        "a": {"type": "integer", "minimum": 0, "maximum": 10, "default": 1},
        "b": {"enum": ["x", "y"]},
        "c": {"type": "string"},
    },
}


def _mutate(fn):
    new = copy.deepcopy(BASE)
    fn(new)
    return spec_diff.diff(BASE, new)


@pytest.mark.parametrize(
    "label, mutation, breaking",
    [
        ("remove property", lambda s: s["properties"].pop("c"), True),
        ("add optional property", lambda s: s["properties"].__setitem__("d", {"type": "string"}), False),
        ("add required property", lambda s: (s["properties"].__setitem__("d", {"type": "string"}), s["required"].append("d")), True),
        ("make existing property required", lambda s: s["required"].append("c"), True),
        ("drop requirement", lambda s: s["required"].remove("a"), False),
        ("remove enum value", lambda s: s["properties"]["b"].__setitem__("enum", ["x"]), True),
        ("add enum value", lambda s: s["properties"]["b"].__setitem__("enum", ["x", "y", "z"]), False),
        ("tighten minimum", lambda s: s["properties"]["a"].__setitem__("minimum", 1), True),
        ("relax maximum", lambda s: s["properties"]["a"].__setitem__("maximum", 20), False),
        ("change default", lambda s: s["properties"]["a"].__setitem__("default", 2), True),
        ("narrow type", lambda s: s["properties"]["c"].__setitem__("type", "null"), True),
        ("widen type", lambda s: s["properties"]["c"].__setitem__("type", ["string", "null"]), False),
        ("forbid extra properties", lambda s: s.__setitem__("additionalProperties", False), True),
        ("add pattern", lambda s: s["properties"]["c"].__setitem__("pattern", "^x"), True),
        ("add allOf branch", lambda s: s.__setitem__("allOf", [{"required": ["c"]}]), True),
        ("edit description only", lambda s: s["properties"]["c"].__setitem__("description", "text"), None),
    ],
)
def test_change_classification(label: str, mutation, breaking: bool | None) -> None:
    changes = _mutate(mutation)
    if breaking is None:
        assert changes == [], label
    else:
        assert changes, label
        assert any(c.breaking for c in changes) is breaking, [str(c) for c in changes]


@pytest.mark.parametrize(
    "breaking, old, new, ok",
    [
        (True, (2, 3), (3, 0), True),
        (True, (2, 3), (2, 4), False),
        (False, (2, 3), (2, 4), True),
        (False, (2, 3), (2, 3), False),
    ],
)
def test_version_bump_rules(breaking: bool, old, new, ok: bool) -> None:
    changes = [spec_diff.Change("#/x", breaking, "test")]
    assert (spec_diff.version_problem(changes, old, new) is None) is ok


def test_identical_schemas_have_no_changes() -> None:
    for rel in spec_diff.SCHEMAS:
        schema = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        assert spec_diff.diff(schema, copy.deepcopy(schema)) == []


def test_missing_base_ref_is_skipped() -> None:
    assert spec_diff.compare_with_base("refs/heads/does-not-exist-anywhere") == 0
