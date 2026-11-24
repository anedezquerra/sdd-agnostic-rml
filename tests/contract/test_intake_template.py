"""The configuration intake workbook covers the whole configuration contract.

assets/pipeline_config_intake_template.xlsx is generated from
specs/data/schemas/pipeline_config.schema.json by tools/generators/make_intake_template.py.
These tests fail when the schema changes and the workbook was not regenerated.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("make_intake_template", ROOT / "tools/generators/make_intake_template.py")
assert _spec and _spec.loader
template = importlib.util.module_from_spec(_spec)
sys.modules["make_intake_template"] = template
_spec.loader.exec_module(template)


def test_workbook_covers_every_schema_key() -> None:
    assert template.check() == []


def test_every_top_level_section_has_a_sheet() -> None:
    sections = list(template.load_schema()["properties"])
    assert sorted(sections) == sorted(template.SECTION_SHEETS)


def test_regenerated_workbook_matches_the_check(tmp_path: Path) -> None:
    out = template.build(tmp_path / "intake.xlsx")
    assert template.check(out) == []
    wb = load_workbook(out)
    assert wb["project"]["H3"].value == template.contract_version()  # config_version is prefilled
    assert wb["Lists"].sheet_state == "hidden"
    assert all(wb[name].protection.sheet for name in template.SECTION_SHEETS)
