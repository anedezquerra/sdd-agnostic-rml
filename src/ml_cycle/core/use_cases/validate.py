"""The validate stage: ingestion, validated snapshot and partitions (spec §2.1, §4, FR-MOD-01)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ml_cycle.core.domain.ingestion import IngestionSummary, check_cardinality, ingest
from ml_cycle.core.domain.partitioning import CV_FOLD, partition
from ml_cycle.core.ports import ArtifactWriter
from ml_cycle.shared.errors import Notices


def run_validate(raw: pd.DataFrame, cfg: dict[str, Any], notices: Notices, writer: ArtifactWriter) -> IngestionSummary:
    """Validate the raw data, persist the snapshot and the partitions; raise PipelineError on hard defects."""
    frame, summary = ingest(raw, cfg, notices)
    writer.write_frame("validated_data", "validated-data", frame)
    parts = partition(frame, cfg, notices)
    train_val = pd.concat([parts.train.drop(columns=[CV_FOLD], errors="ignore")] + ([parts.val] if parts.val is not None else []))
    check_cardinality(train_val, cfg)
    writer.write_frame("train_split", "train", parts.train)
    if parts.val is not None:
        writer.write_frame("val_split", "val", parts.val)
    writer.write_frame("test_split", "test", parts.test)
    return summary
