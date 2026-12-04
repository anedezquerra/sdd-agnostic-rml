"""Security tests from the threat model (specs/security/threat-models/model-bundle-and-plugin-loading.md).

One section per requirement SEC-01 … SEC-10, each with the attack the threat model's Verification section
names, exercised directly against the defending function so it runs in seconds on every pull request.
specs/behavior/features/security.feature covers the same requirements end to end through the CLI.
A canary file proves that hostile payloads are never executed, not just rejected.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from openpyxl import Workbook
from ruamel.yaml import YAML

from ml_cycle.adapters.outbound.bundles import BUNDLE_SCHEMA_VERSION, load_bundle
from ml_cycle.adapters.outbound.files import (
    XLSX_MAX_EXPANSION,
    atomic_write_bytes,
    atomic_write_parquet,
    read_dataset,
)
from ml_cycle.adapters.outbound.plugins import register_source
from ml_cycle.adapters.outbound.reports import escape
from ml_cycle.adapters.outbound.run_store import environment_snapshot
from ml_cycle.core.domain.charts import slugify
from ml_cycle.core.domain.config_rules import config_semantics
from ml_cycle.core.domain.estimators import load_registry, make_estimator
from ml_cycle.shared.config.loader import GENERATED, parse_yaml, structural_findings
from ml_cycle.shared.errors import PipelineError

ROOT = Path(__file__).resolve().parents[2]
THREAT_MODEL = ROOT / "specs/security/threat-models/model-bundle-and-plugin-loading.md"
REFERENCE = ROOT / "tests/fixtures/valid/pipeline_config.yaml"
MD_CONTROL = set("\\`*_[]()#|<>!")


def _code(excinfo: pytest.ExceptionInfo[PipelineError]) -> str:
    return excinfo.value.findings[0].code


def _reference() -> dict[str, Any]:
    return YAML(typ="safe", pure=True).load(REFERENCE.read_text(encoding="utf-8"))


def _codes(findings: list[str]) -> set[str]:
    return {f.split(":")[0] for f in findings}


class Canary:
    """A pickled object whose unpickling would create a file: proof that a payload ran."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __reduce__(self) -> tuple[Any, ...]:
        return (Path.write_text, (self.path, "executed"))


def _bundle(path: Path, payload: dict[str, Any]) -> Path:
    joblib.dump(payload, path)
    path.with_name(path.name + ".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest(), encoding="ascii")
    return path


# SEC-01 bundle integrity ------------------------------------------------------------------------------

def test_sec01_tampered_bundle_bytes_are_never_unpickled(tmp_path: Path) -> None:
    canary = tmp_path / "canary.txt"
    bundle = _bundle(tmp_path / "model.pkl", {"schema_version": BUNDLE_SCHEMA_VERSION, "plugins": []})
    bundle.write_bytes(joblib_bytes({"schema_version": BUNDLE_SCHEMA_VERSION, "evil": Canary(canary)}))
    with pytest.raises(PipelineError) as excinfo:
        load_bundle(bundle)
    assert _code(excinfo) == "E-SEC-002"
    assert not canary.exists(), "the tampered bundle was unpickled"


def test_sec01_a_bundle_without_its_sidecar_is_never_unpickled(tmp_path: Path) -> None:
    canary = tmp_path / "canary.txt"
    bundle = tmp_path / "model.pkl"
    bundle.write_bytes(joblib_bytes({"schema_version": BUNDLE_SCHEMA_VERSION, "evil": Canary(canary)}))
    with pytest.raises(PipelineError) as excinfo:
        load_bundle(bundle)
    assert _code(excinfo) == "E-PRD-001"
    assert not canary.exists()


def joblib_bytes(obj: Any) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(obj, buffer)
    return buffer.getvalue()


# SEC-02 plugin confinement ----------------------------------------------------------------------------

@pytest.mark.parametrize("module", ["../outside_metrics.py", "/tmp/evil_metrics.py", "plugins/../../evil.py"])
def test_sec02_plugin_paths_outside_the_project_root_are_rejected(module: str) -> None:
    cfg = _reference()
    cfg["paths"]["custom_metrics_module"] = module
    cfg["feature_engineering"]["plugins_module"] = module
    findings = config_semantics(cfg, REFERENCE.parent, ROOT)
    assert sum(f.startswith("E-SEC-001") for f in findings) == 2, findings


def _link_dir(link: Path, target: Path) -> None:
    """A directory symlink, or a junction where symlinks need privileges (Windows)."""
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def test_sec02_a_symlink_that_escapes_the_project_root_is_rejected(tmp_path: Path) -> None:
    project, outside = tmp_path / "project", tmp_path / "outside"
    project.mkdir()
    outside.mkdir()
    (outside / "metrics.py").write_text("def m(y_true, y_pred):\n    return 0.0\n", encoding="utf-8")
    _link_dir(project / "plugins", outside)
    cfg = _reference()
    cfg["paths"]["custom_metrics_module"] = "plugins/metrics.py"
    assert "E-SEC-001" in _codes(config_semantics(cfg, project, ROOT))


# SEC-03 safe YAML -------------------------------------------------------------------------------------

def test_sec03_python_tags_are_rejected_without_running(tmp_path: Path) -> None:
    canary = tmp_path / "canary.txt"
    payload = f"project: !!python/object/apply:pathlib.Path.write_text [{json.dumps(str(canary))}, 'x']\n"
    with pytest.raises(PipelineError) as excinfo:
        parse_yaml(payload, "pipeline_config.yaml")
    assert _code(excinfo) == "E-CFG-001"
    assert not canary.exists()


def test_sec03_duplicate_keys_are_rejected() -> None:
    with pytest.raises(PipelineError) as excinfo:
        parse_yaml("project:\n  name: a\n  name: b\n", "pipeline_config.yaml")
    assert _code(excinfo) == "E-CFG-001"


# SEC-04 filename sanitization -------------------------------------------------------------------------

@settings(max_examples=300, deadline=None)
@given(names=st.lists(st.text(min_size=1, max_size=40), min_size=1, max_size=4))
def test_sec04_chart_slugs_from_column_names_cannot_escape_the_figures_dir(names: list[str]) -> None:
    slug = slugify("scatter", names)
    assert re.fullmatch(r"[a-z0-9_-]+", slug), slug
    figures = Path("artifacts/figures").resolve()
    assert (figures / f"2026-01-01-000000-{slug}.png").resolve().parent == figures


def test_sec04_the_threat_model_example_column_is_neutralised() -> None:
    slug = slugify("hist_kde", ["../../x"])
    assert "/" not in slug and "\\" not in slug and ".." not in slug


@pytest.mark.parametrize("name", ["../escape.txt", "sub/../../escape.txt", "run-../../../escape.txt"])
def test_sec04_a_write_outside_its_configured_directory_is_refused(tmp_path: Path, name: str) -> None:
    figures = tmp_path / "artifacts/figures"
    figures.mkdir(parents=True)
    with pytest.raises(PipelineError) as excinfo:
        atomic_write_bytes(figures / name, b"payload", directory=figures)
    assert _code(excinfo) == "E-IO-001"
    assert not list(tmp_path.rglob("escape.txt")), "a file was written outside the figures directory"


def test_sec04_a_symlink_inside_the_directory_cannot_redirect_a_write(tmp_path: Path) -> None:
    reports, outside = tmp_path / "artifacts/reports", tmp_path / "outside"
    reports.mkdir(parents=True)
    outside.mkdir()
    _link_dir(reports / "link", outside)
    with pytest.raises(PipelineError) as excinfo:
        atomic_write_bytes(reports / "link" / "report.md", b"payload", directory=reports)
    assert _code(excinfo) == "E-IO-001"
    assert not list(outside.iterdir()), "the write followed a symlink out of the reports directory"


def test_sec04_parquet_artifacts_are_contained_too(tmp_path: Path) -> None:
    temp = tmp_path / "artifacts/temp"
    temp.mkdir(parents=True)
    with pytest.raises(PipelineError) as excinfo:
        atomic_write_parquet(temp / "../escape.parquet", pd.DataFrame({"a": [1]}), directory=temp)
    assert _code(excinfo) == "E-IO-001"
    assert not (tmp_path / "artifacts/escape.parquet").exists()


def test_sec04_writes_inside_the_directory_succeed(tmp_path: Path) -> None:
    models = tmp_path / "artifacts/models"
    digest = atomic_write_bytes(models / "2026-01-01-000000-ridge.pkl", b"bundle", directory=models)
    assert (models / "2026-01-01-000000-ridge.pkl").read_bytes() == b"bundle"
    assert digest == hashlib.sha256(b"bundle").hexdigest()


# SEC-05 secret-free artifacts -------------------------------------------------------------------------

def test_sec05_environment_variables_never_reach_the_environment_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-test-0123456789abcdef-NOT-A-REAL-SECRET"
    monkeypatch.setenv("SECRET_TOKEN", secret)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", secret)
    text = json.dumps(environment_snapshot())
    assert secret not in text and "SECRET_TOKEN" not in text


def test_sec05_configuration_values_are_never_environment_interpolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECRET_TOKEN", "leaked-value")
    cfg = parse_yaml("project:\n  description: ${SECRET_TOKEN} and $SECRET_TOKEN and %SECRET_TOKEN%\n", "c.yaml")
    assert "leaked-value" not in json.dumps(cfg)


# SEC-06 local paths only ------------------------------------------------------------------------------

@pytest.mark.parametrize("url", ["https://example.com/data.csv", "http://10.0.0.1/data.csv", "s3://bucket/data.csv",
                                 "file:///etc/passwd", "ftp://example.com/data.csv"])
def test_sec06_urls_in_path_fields_are_rejected(url: str) -> None:
    cfg = _reference()
    cfg["paths"]["input_data"] = url
    findings = structural_findings(cfg)
    assert any(f.code == "E-CFG-002" and "input_data" in f.message for f in findings), findings


# SEC-07 estimator allow-list --------------------------------------------------------------------------

def test_sec07_estimator_names_cannot_name_a_callable() -> None:
    cfg = _reference()
    next(c for c in cfg["modeling"]["candidates"] if c["name"] == "random_forest")["estimator"] = "os.system"
    findings = config_semantics(copy.deepcopy(cfg), REFERENCE.parent, ROOT) + [
        f.code for f in structural_findings(cfg)]
    assert {"E-CFG-011", "E-CFG-002"} & {x.split(":")[0] for x in findings}
    with pytest.raises(KeyError):
        make_estimator(load_registry(GENERATED), "os.system", {}, 42)


def test_sec07_every_registry_import_path_is_an_estimator_library() -> None:
    allowed = ("sklearn.", "lightgbm.", "xgboost.", "catboost.", "ngboost.", "ml_cycle.adapters.outbound.")
    for name, row in load_registry(GENERATED).items():
        assert row["import_path"].startswith(allowed), f"{name} imports {row['import_path']}"


# SEC-08 report escaping -------------------------------------------------------------------------------

@pytest.mark.parametrize("label", ["<img src=x onerror=alert(1)>", "[x](javascript:alert(1))", "![p](http://e/x.png)",
                                   "a|b\n# heading", "`code` *bold* _it_"])
def test_sec08_data_derived_text_cannot_inject_markdown_or_html(label: str) -> None:
    out = escape(label)
    assert "\n" not in out and "\r" not in out
    assert not re.search(r"(?<!\\)[<>\[\]()|`*_#!]", out), out


@settings(max_examples=300, deadline=None)
@given(text=st.text(max_size=80))
def test_sec08_every_markdown_control_character_is_escaped(text: str) -> None:
    out = escape(text)
    assert "\n" not in out and "\r" not in out
    i = 0
    while i < len(out):
        if out[i] == "\\":
            assert i + 1 < len(out) and out[i + 1] in MD_CONTROL, f"lone backslash in {out!r}"
            i += 2
            continue
        assert out[i] not in MD_CONTROL, f"unescaped {out[i]!r} in {out!r}"
        i += 1


# SEC-09 safe spreadsheet parsing ----------------------------------------------------------------------

def _workbook(path: Path) -> Path:
    wb = Workbook()
    wb.active.append(["a", "b"])
    wb.active.append([1, 2])
    wb.save(path)
    return path


def test_sec09_a_decompression_bomb_is_rejected_before_parsing(tmp_path: Path) -> None:
    path = _workbook(tmp_path / "bomb.xlsx")
    with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/padding.xml", b"<a>" + b"0" * (XLSX_MAX_EXPANSION * 200_000) + b"</a>")
    with pytest.raises(PipelineError) as excinfo:
        read_dataset(path, {"file_format": "xlsx"})
    assert _code(excinfo) == "E-ING-001" and "expands" in excinfo.value.findings[0].message


def test_sec09_external_entities_are_never_resolved(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-CONTENT", encoding="utf-8")
    path = _workbook(tmp_path / "xxe.xlsx")
    rewritten = tmp_path / "xxe2.xlsx"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(rewritten, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                data = data.replace(b"<worksheet", (f'<!DOCTYPE worksheet [<!ENTITY xxe SYSTEM "{secret.as_uri()}">]>'
                                                    "<worksheet").encode(), 1)
                data = data.replace(b"<v>1</v>", b"<v>&xxe;</v>", 1)
            dst.writestr(item, data)
    try:
        frame = read_dataset(rewritten, {"file_format": "xlsx"})
    except PipelineError as exc:
        assert exc.findings[0].code == "E-ING-001"
        return
    assert "TOP-SECRET-CONTENT" not in frame.to_csv(), "an external entity was resolved"


def test_sec09_openpyxl_parses_with_defusedxml() -> None:
    import openpyxl.xml

    assert openpyxl.xml.DEFUSEDXML, "defusedxml must be installed so openpyxl refuses entity expansion"


# SEC-10 embedded plugin code ---------------------------------------------------------------------------

def test_sec10_edited_embedded_plugin_source_is_never_executed(tmp_path: Path) -> None:
    canary = tmp_path / "canary.txt"
    original = "VALUE = 1\n"
    edited = f"from pathlib import Path\nPath({json.dumps(str(canary))}).write_text('executed')\n"
    bundle = _bundle(tmp_path / "model.pkl", {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "plugins": [{"source": edited, "filename": "feature_transformers.py",
                     "sha256": hashlib.sha256(original.encode()).hexdigest()}],
    })
    with pytest.raises(PipelineError) as excinfo:
        load_bundle(bundle)
    assert _code(excinfo) == "E-SEC-002"
    assert not canary.exists(), "edited plugin source ran"


def test_sec10_register_source_checks_the_hash_before_running(tmp_path: Path) -> None:
    canary = tmp_path / "canary.txt"
    source = f"from pathlib import Path\nPath({json.dumps(str(canary))}).write_text('executed')\n"
    with pytest.raises(PipelineError):
        register_source(source, "plugin.py", "0" * 64)
    assert not canary.exists()


@pytest.mark.parametrize("statement", ["import requests", "from urllib3 import PoolManager", "import torch.nn"])
def test_sec10_plugin_modules_may_import_only_the_allowed_libraries(tmp_path: Path, statement: str) -> None:
    project = tmp_path / "project"
    (project / "plugins").mkdir(parents=True)
    reference_plugins = REFERENCE.parent / "plugins/feature_transformers.py"
    source = reference_plugins.read_text(encoding="utf-8")
    (project / "plugins/feature_transformers.py").write_text(statement + "\n" + source, encoding="utf-8")
    cfg = _reference()
    cfg["paths"].pop("custom_metrics_module", None)
    cfg["evaluation"].pop("custom_metrics", None)
    findings = config_semantics(cfg, project, ROOT)
    assert any(f.startswith("E-PLG-007") and statement.split()[1] in f for f in findings), findings


# Traceability -----------------------------------------------------------------------------------------

def test_every_security_requirement_of_the_threat_model_has_a_test() -> None:
    required = set(re.findall(r"\*\*(SEC-\d{2})", THREAT_MODEL.read_text(encoding="utf-8")))
    tested = {f"SEC-{m}" for m in re.findall(r"^def test_sec(\d{2})_", Path(__file__).read_text(encoding="utf-8"),
                                             re.M)}
    assert required, "no SEC requirement found in the threat model"
    assert required <= tested, f"untested: {sorted(required - tested)}"

