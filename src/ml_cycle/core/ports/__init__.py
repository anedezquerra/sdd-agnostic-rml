"""Ports: interfaces the core needs from the outside world (ADR-004)."""

from __future__ import annotations

from typing import Protocol

import pandas as pd


class ArtifactWriter(Protocol):
    """Persists a data frame as a run artifact and registers it in the manifest."""

    def write_frame(self, kind: str, name: str, frame: pd.DataFrame) -> None: ...
