"""Run identity, manifest persistence and run locks (FR-RUN-01…05, ADR-005)."""

from __future__ import annotations

import json
import os
import platform
import socket
import sys
from datetime import UTC, datetime, timedelta
from importlib import metadata
from pathlib import Path
from typing import Any

from ml_cycle import __version__
from ml_cycle.adapters.outbound.files import atomic_write_bytes
from ml_cycle.shared.errors import Notices, PipelineError

RUN_ID_FORMAT = "%Y-%m-%d-%H%M%S"
MAX_COLLISION_STEPS = 60
TRACKED_PACKAGES = ("scikit-learn", "numpy", "pandas", "pyarrow", "scipy", "joblib", "lightgbm", "xgboost", "optuna")


def utc_now() -> datetime:
    return datetime.now(UTC)


def _pid_alive(pid: int) -> bool:
    """Whether a process exists. Never uses os.kill on Windows, where it terminates the process."""
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def environment_snapshot() -> dict[str, Any]:
    packages = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return {"python_version": sys.version.split()[0], "platform": platform.platform(), "packages": packages}


class RunStore:
    """Creates runs, persists their manifests atomically and holds their locks."""

    def __init__(self, manifests_dir: Path) -> None:
        self.dir = manifests_dir

    def manifest_path(self, run_id: str) -> Path:
        return self.dir / f"{run_id}-run-manifest.json"

    def create_run(self, manifest: dict[str, Any]) -> str:
        """Allocate a UTC run_id by exclusive creation, stepping one second on collision (FR-RUN-01)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        start = utc_now()
        for step in range(MAX_COLLISION_STEPS):
            run_id = (start + timedelta(seconds=step)).strftime(RUN_ID_FORMAT)
            try:
                with self.manifest_path(run_id).open("x", encoding="utf-8") as fh:
                    manifest = dict(manifest, run_id=run_id, created_at=start.isoformat().replace("+00:00", "Z"))
                    fh.write(json.dumps(manifest, indent=2, default=str))
                return run_id
            except FileExistsError:
                continue
        raise PipelineError.of("E-RUN-001", f"no free run_id within {MAX_COLLISION_STEPS} seconds of {start:%H:%M:%S}")

    def load(self, run_id: str) -> dict[str, Any]:
        path = self.manifest_path(run_id)
        if not path.is_file():
            raise PipelineError.of("E-RUN-002", f"run {run_id} does not exist")
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, manifest: dict[str, Any]) -> None:
        atomic_write_bytes(self.manifest_path(manifest["run_id"]),
                           json.dumps(manifest, indent=2, default=str).encode("utf-8"))

    def acquire_lock(self, run_id: str, notices: Notices) -> Path:
        """Hold <run_id>.lock for the invocation; reclaim it only from a dead process on this host (FR-RUN-04)."""
        path = self.dir / f"{run_id}.lock"
        owner = {"host": socket.gethostname(), "pid": os.getpid(), "started_at": utc_now().isoformat()}
        for _ in range(2):
            try:
                with path.open("x", encoding="utf-8") as fh:
                    fh.write(json.dumps(owner))
                return path
            except FileExistsError:
                try:
                    held = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    held = {}
                if held.get("host") == owner["host"] and isinstance(held.get("pid"), int) and not _pid_alive(held["pid"]):
                    notices.add("W-RUN-001", f"reclaimed stale lock of {run_id} left by process {held['pid']}",
                                lock_owner=held)
                    path.unlink(missing_ok=True)
                    continue
                raise PipelineError.of("E-RUN-004", f"run {run_id} is locked by {held.get('host')}:{held.get('pid')}",
                                       lock_owner=held) from None
        raise PipelineError.of("E-RUN-004", f"could not acquire the lock of run {run_id}")

    @staticmethod
    def release_lock(path: Path | None) -> None:
        if path is not None:
            path.unlink(missing_ok=True)


def new_manifest(*, project_name: str, config_sha256: str, resolved_config: dict[str, Any],
                 custom_metrics_sha256: str | None, feature_plugins_sha256: str | None) -> dict[str, Any]:
    return {
        "schema_version": "1.1",
        "run_id": "",
        "project_name": project_name,
        "created_at": "",
        "kind": "training",
        "config_sha256": config_sha256,
        "resolved_config": resolved_config,
        "custom_metrics_module_sha256": custom_metrics_sha256,
        "feature_plugins_module_sha256": feature_plugins_sha256,
        "engine_version": __version__,
        "hitl": None,
        "stages": {},
        "promotion": None,
        "inference": None,
        "environment": environment_snapshot(),
    }
