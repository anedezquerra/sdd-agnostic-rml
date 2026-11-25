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


# --- converter: tools/scripts/intake_to_config.py ---------------------------------------------

_conv_spec = importlib.util.spec_from_file_location("intake_to_config", ROOT / "tools/scripts/intake_to_config.py")
assert _conv_spec and _conv_spec.loader
converter = importlib.util.module_from_spec(_conv_spec)
sys.modules["intake_to_config"] = converter
_conv_spec.loader.exec_module(converter)

REFERENCE = ROOT / "tests/fixtures/valid/pipeline_config.yaml"


def _reference() -> dict:
    return converter._safe_yaml().load(REFERENCE.read_text(encoding="utf-8"))


def test_reference_config_round_trips_through_the_workbook(tmp_path: Path) -> None:
    wb, errors = converter.config_to_workbook(_reference())
    assert errors == []
    wb.save(tmp_path / "filled.xlsx")
    cfg, cell_errors, _ = converter.workbook_to_config(tmp_path / "filled.xlsx")
    assert cell_errors == []
    assert cfg == _reference()
    dumped = converter._safe_yaml().load(converter.dump(cfg, "filled.xlsx"))
    assert dumped == _reference()
    assert [f for f in converter.validate(cfg, REFERENCE.parent) if f.startswith("E-")] == []


def test_unreadable_cells_are_reported_by_cell_and_nothing_is_written(tmp_path: Path) -> None:
    wb, _ = converter.config_to_workbook(_reference())
    rows = converter._rows(wb)
    ws, r = rows["partitioning.test_size"]
    ws.cell(row=r, column=converter.VALUE_COL, value="twenty percent")
    ws, r = rows["modeling.baseline.params"]
    ws.cell(row=r, column=converter.VALUE_COL, value="{alpha: [1")
    wb["Candidates"].cell(row=20, column=3, value="single")  # a row without a name
    wb.save(tmp_path / "bad.xlsx")
    out = tmp_path / "pipeline_config.yaml"
    assert converter.main([str(tmp_path / "bad.xlsx"), "-o", str(out)]) == 1
    assert not out.exists()
    _, errors, _ = converter.workbook_to_config(tmp_path / "bad.xlsx")
    assert any(e.startswith("partitioning!H") and "not a number" in e for e in errors)
    assert any(e.startswith("modeling!H") and "not valid YAML" in e for e in errors)
    assert any(e.startswith("Candidates!A20") for e in errors)


def test_blank_template_converts_to_an_invalid_config_with_schema_findings(tmp_path: Path) -> None:
    template.build(tmp_path / "blank.xlsx")
    cfg, errors, _ = converter.workbook_to_config(tmp_path / "blank.xlsx")
    assert errors == []
    assert cfg == {"project": {"config_version": template.contract_version()}}
    assert any(f.startswith("E-CFG-002") for f in converter.validate(cfg, tmp_path))
