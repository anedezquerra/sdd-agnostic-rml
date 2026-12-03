"""Filesystem adapter: hashing, atomic writes (NFR-OPS-01) and dataset reading (FR-ING-01, SEC-09)."""

from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ml_cycle.shared.errors import PipelineError

XLSX_MAX_EXPANSION = 20
TMP_PREFIX = "."  # temporary files are hidden siblings: .<name>.tmp-<pid>


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def contained(path: Path, directory: Path) -> None:
    """Refuse a path that resolves outside its configured directory, following symlinks (SEC-04).

    Raises:
        PipelineError: E-IO-001, before anything is created or written.
    """
    target, root = path.resolve(), directory.resolve()
    if not target.is_relative_to(root):
        raise PipelineError.of("E-IO-001", f"artifact path {path} resolves outside its directory {directory}; "
                               "nothing was written", path=str(path), directory=str(directory))


def atomic_write_bytes(path: Path, data: bytes, *, directory: Path) -> str:
    """Write via a temporary file in the same directory, then rename over the target.

    ``directory`` is the configured directory the artifact belongs to; a path that resolves outside it
    is refused before anything is written (SEC-04). Temporary files that a killed process left for the
    same target are removed once the target is complete, so retrying a stage leaves no debris
    (NFR-OPS-01). Returns the SHA-256 of the bytes written, so callers never reopen the file to hash it.
    """
    contained(path, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{TMP_PREFIX}{path.name}.tmp-{os.getpid()}")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    for stale in path.parent.glob(f"{TMP_PREFIX}{glob.escape(path.name)}.tmp-*"):
        stale.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def atomic_write_parquet(path: Path, frame: pd.DataFrame, metadata: dict[str, Any] | None = None, *,
                         directory: Path) -> str:
    """Serialize in memory and write atomically inside ``directory``; returns the SHA-256 of the file.

    ``metadata`` values are added to the file's key-value metadata as JSON.
    """
    contained(path, directory)
    buffer = io.BytesIO()
    table = pa.Table.from_pandas(frame, preserve_index=False)
    if metadata:
        extra = {k.encode(): json.dumps(v, sort_keys=True).encode() for k, v in metadata.items()}
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **extra})
    pq.write_table(table, buffer, compression="snappy")
    return atomic_write_bytes(path, buffer.getvalue(), directory=directory)


def parquet_metadata(path: Path, key: str) -> Any:
    """A JSON value stored by ``atomic_write_parquet`` under ``key`` (None when absent); reads no rows."""
    raw = (pq.read_schema(path).metadata or {}).get(key.encode())
    return None if raw is None else json.loads(raw)


def read_dataset(path: Path, ingestion: dict[str, Any]) -> pd.DataFrame:
    """Read the raw input with every cell as text (or native value) and the header row untouched.

    Column names are returned as given in the file (whitespace trimmed), possibly duplicated, so
    that duplicate headers can be reported (E-ING-008) instead of being renamed by pandas.
    """
    if not path.is_file():
        raise PipelineError.of("E-ING-001", f"input data file {path} does not exist", path=str(path))
    fmt = ingestion["file_format"]
    try:
        if fmt == "csv":
            opts = ingestion.get("csv_options", {})
            raw = pd.read_csv(path, sep=opts.get("delimiter", ","), encoding=opts.get("encoding", "utf-8"),
                              header=None, dtype=str, keep_default_na=False, na_filter=False)
        elif fmt == "parquet":
            frame = pd.read_parquet(path)
            raw = pd.concat([pd.DataFrame([list(frame.columns)]), pd.DataFrame(frame.to_numpy(dtype=object))],
                            ignore_index=True)
        else:
            _check_xlsx_expansion(path)
            sheet = ingestion.get("xlsx_options", {}).get("sheet_name", 0)
            raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
    except PipelineError:
        raise
    except pd.errors.EmptyDataError:
        raise PipelineError.of("E-ING-007", f"input data file {path} has no data rows") from None
    except Exception as exc:  # any reader failure is an unreadable input
        raise PipelineError.of("E-ING-001", f"input data file {path} is not readable as {fmt}: {exc}") from None
    if raw.empty:
        raise PipelineError.of("E-ING-007", f"input data file {path} has no data rows")
    header = ["" if pd.isna(h) else str(h).strip() for h in raw.iloc[0]]
    body = raw.iloc[1:].reset_index(drop=True)
    body.columns = header
    return body


def _check_xlsx_expansion(path: Path) -> None:
    """Reject spreadsheets whose decompressed XML is far larger than the file (SEC-09)."""
    try:
        with zipfile.ZipFile(path) as archive:
            expanded = sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile:
        raise PipelineError.of("E-ING-001", f"{path} is not a valid .xlsx file") from None
    if expanded > XLSX_MAX_EXPANSION * max(path.stat().st_size, 1):
        raise PipelineError.of("E-ING-001", f"{path} expands to more than {XLSX_MAX_EXPANSION} times its size",
                               expanded_bytes=expanded)
