"""The validate stage: ingestion, validated snapshot and partitions (spec §2.1, §4, FR-MOD-01)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ml_cycle.core.domain.ingestion import IngestionSummary, check_cardinality, ingest
from ml_cycle.core.domain.partitioning import CV_FOLD, partition
from ml_cycle.core.ports import ArtifactWriter
from ml_cycle.shared.errors import Notices

QUALITY_KEY = "ml_cycle.data_quality"  # Parquet metadata: data-quality record of the whole validated input
OUT_OF_RANGE_KEY = "ml_cycle.out_of_range"  # Parquet metadata: out-of-range counts of this partition's rows
_FLAG = "\x00out_of_range\x00"  # prefix of the flag columns that travel with the rows through partitioning


def run_validate(raw: pd.DataFrame, cfg: dict[str, Any], notices: Notices, writer: ArtifactWriter) -> IngestionSummary:
    """Validate the raw data, persist the snapshot and the partitions; raise PipelineError on hard defects.

    Every partition file carries the data-quality record and its own out-of-range counts (values outside the
    declared bounds before the action was applied) as file metadata, so the eda stage can report them for the
    rows it analyses without reading other partitions (ADR-007).
    """
    frame, summary = ingest(raw, cfg, notices)
    quality = summary.quality(cfg)
    writer.write_frame("validated_data", "validated-data", frame, metadata={QUALITY_KEY: quality})
    flags = summary.out_of_range_rows.add_prefix(_FLAG)
    parts = partition(pd.concat([frame, flags], axis=1), cfg, notices)

    def split(part: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        flag_columns = [c for c in part.columns if c.startswith(_FLAG)]
        counts = {c.removeprefix(_FLAG): int(part[c].sum()) for c in flag_columns}
        return part.drop(columns=flag_columns), {QUALITY_KEY: quality, OUT_OF_RANGE_KEY: counts}

    (train, train_meta), (test, test_meta) = split(parts.train), split(parts.test)
    val, val_meta = split(parts.val) if parts.val is not None else (None, {})
    train_val = pd.concat([train.drop(columns=[CV_FOLD], errors="ignore")] + ([val] if val is not None else []))
    check_cardinality(train_val, cfg)
    writer.write_frame("train_split", "train", train, metadata=train_meta)
    if val is not None:
        writer.write_frame("val_split", "val", val, metadata=val_meta)
    writer.write_frame("test_split", "test", test, metadata=test_meta)
    return summary
