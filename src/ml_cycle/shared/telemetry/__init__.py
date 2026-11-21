"""Daily JSON Lines operational log (NFR-OPS-04)."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml_cycle.shared.errors import Finding

console = logging.getLogger("ml_cycle")

_LEVELS = {"error": "ERROR", "warning": "WARNING", "info": "INFO"}


class DailyLog:
    """Appends one JSON object per event to ``<logs_dir>/yyyy-mm-dd.log`` (UTC date)."""

    def __init__(self, logs_dir: Path) -> None:
        self.logs_dir = logs_dir

    def event(self, level: str, message: str, *, run_id: str | None = None, stage: str | None = None,
              code: str | None = None, context: dict[str, Any] | None = None) -> None:
        now = datetime.now(UTC)
        record = {"ts": now.isoformat(timespec="milliseconds").replace("+00:00", "Z"), "level": level,
                  "run_id": run_id, "stage": stage, "code": code, "message": message, "context": context or {}}
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        path = self.logs_dir / f"{now:%Y-%m-%d}.log"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))  # single write: concurrent runs never interleave partial lines
        finally:
            os.close(fd)

    def finding(self, finding: Finding, *, run_id: str | None = None, stage: str | None = None) -> None:
        self.event(_LEVELS[finding.severity], finding.message, run_id=run_id, stage=stage,
                   code=finding.code, context=finding.context)
        console.log(logging.ERROR if finding.severity == "error" else logging.WARNING if finding.severity == "warning"
                    else logging.INFO, "%s: %s", finding.code, finding.message)
