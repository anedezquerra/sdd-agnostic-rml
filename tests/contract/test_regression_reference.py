"""tools/scripts/regression_reference.py reports every difference between two captures and masks only run identity."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools/scripts/regression_reference.py"


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("regression_reference", TOOL)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_identical_captures_have_no_differences(tool: ModuleType) -> None:
    capture = {"case": {"frame": "a:int64\na\n1\n", "promotion": {"lift_pct": 2.0}}}
    assert tool.differences(capture, {"case": dict(capture["case"])}) == []


def test_every_kind_of_difference_is_reported(tool: ModuleType) -> None:
    before = {"case": {"frame": "a\n0.1\n0.2", "promotion": {"lift_pct": 2.0}, "gone": 1, "short": "x\ny"}}
    after = {"case": {"frame": "a\n0.1\n0.20000000000000004", "promotion": {"lift_pct": 2.0000000000000004}, "new": 1,
                      "short": "x\ny\nz"}}
    found = "\n".join(tool.differences(before, after))
    for expected in ("/case/gone: only in the first", "/case/new: only in the second", "/case/frame line 3",
                     "/case/promotion/lift_pct", "/case/short: 2 lines != 3 lines"):
        assert expected in found


def test_frames_are_captured_at_full_precision_without_run_identity(tool: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "f.parquet"
    pd.DataFrame({"run_id": ["r"], "v": [0.1 + 0.2]}).to_parquet(path)
    assert tool._frame(path).splitlines() == ["v:float64", "v", "0.30000000000000004"]


def test_masks_hide_run_identity_and_keep_scores(tool: ModuleType) -> None:
    text = f"| Run ID | 2026-11-13-183500 | {'a' * 64} | 2026-11-13 18:35:00 | rmse 12.345678 | 2024-01-01 00:00:00"
    assert tool._masked(text) == "| Run ID | <run> | <sha256> | <time> | rmse 12.345678 | 2024-01-01 00:00:00"
