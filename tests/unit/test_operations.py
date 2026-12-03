"""Unit tests for deprecated configuration keys (FR-VER-02) and atomic-write cleanup (NFR-OPS-01)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_cycle.adapters.outbound.files import atomic_write_bytes
from ml_cycle.shared.config import loader
from ml_cycle.shared.errors import Notices


@pytest.fixture
def alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(loader.DEPRECATED_KEYS, "ingestion.format", ("ingestion.file_format", "3.0"))


def test_contract_2_5_deprecates_no_key() -> None:
    assert loader.DEPRECATED_KEYS == {}


def test_deprecated_key_moves_to_its_replacement(alias: None) -> None:
    cfg, notices = {"ingestion": {"format": "csv"}}, Notices()
    loader._rewrite_deprecated(cfg, notices)
    assert cfg == {"ingestion": {"file_format": "csv"}}
    (finding,) = notices.items
    assert finding.code == "W-CFG-002" and "ingestion.file_format" in finding.message
    assert finding.context == {"key": "ingestion.format", "replacement": "ingestion.file_format", "removed_in": "3.0"}


def test_the_replacement_wins_when_both_keys_are_given(alias: None) -> None:
    cfg, notices = {"ingestion": {"format": "xlsx", "file_format": "csv"}}, Notices()
    loader._rewrite_deprecated(cfg, notices)
    assert cfg == {"ingestion": {"file_format": "csv"}} and notices.codes() == ["W-CFG-002"]


def test_configurations_without_the_key_are_untouched(alias: None) -> None:
    cfg, notices = {"ingestion": {"file_format": "csv"}, "paths": []}, Notices()
    loader._rewrite_deprecated(cfg, notices)
    assert cfg == {"ingestion": {"file_format": "csv"}, "paths": []} and not notices.items


def test_atomic_write_removes_temporary_files_a_killed_writer_left(tmp_path: Path) -> None:
    target = tmp_path / "run-model.pkl"
    stale = tmp_path / ".run-model.pkl.tmp-99999"
    other = tmp_path / ".run-model.pkl.sha256.tmp-99999"  # another target's leftover is not touched
    stale.write_bytes(b"half")
    other.write_bytes(b"half")
    atomic_write_bytes(target, b"complete", directory=tmp_path)
    assert target.read_bytes() == b"complete"
    assert not stale.exists() and other.exists()
