"""Ports: interfaces the core needs from the outside world (ADR-004)."""

from __future__ import annotations

from typing import Any, Protocol

import pandas as pd


class ArtifactWriter(Protocol):
    """Persists a data frame as a run artifact and registers it in the manifest.

    ``metadata`` values are stored as JSON in the file's key-value metadata.
    """

    def write_frame(self, kind: str, name: str, frame: pd.DataFrame, metadata: dict[str, Any] | None = None) -> None: ...
