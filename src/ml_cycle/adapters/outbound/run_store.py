"""Run identity, manifest persistence and run locks (FR-RUN-01…05, ADR-005)."""

from __future__ import annotations

import json
import os
import platform
import re
import socket
import sys
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from importlib import metadata
from pathlib import Path
from typing import Any

from ml_cycle import __version__
from ml_cycle.adapters.outbound.files import atomic_write_bytes, sha256_file
from ml_cycle.core.domain.estimators import load_registry, registry_libraries
from ml_cycle.shared.config.loader import GENERATED
from ml_cycle.shared.errors import Finding, Notices, PipelineError

RUN_ID_FORMAT = "%Y-%m-%d-%H%M%S"
RUN_ID_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}-\d{6}")
MANIFEST_SCHEMA_VERSION = "1.1"
MAX_COLLISION_STEPS = 60
# The engine's own scientific stack, then every estimator library the registry names.
TRACKED_PACKAGES = tuple(dict.fromkeys(
    ("scikit-learn", "numpy", "pandas", "pyarrow", "scipy", "joblib", "optuna")
    + registry_libraries(load_registry(GENERATED))))


def utc_now() -> datetime:
    return datetime.now(UTC)


def _pid_alive(pid: int) -> bool:
    """Whether a process exists. Never uses os.kill on Windows, where it terminates the process."""
    if sys.platform == "win32":  # sys.platform (not os.name) so mypy skips this branch on other platforms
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
        """Read a run's manifest; an unknown, malformed or unreadable run is E-RUN-002 (FR-RUN-03)."""
        if not RUN_ID_PATTERN.fullmatch(run_id):  # also keeps user input out of the path (no separators)
            raise PipelineError.of("E-RUN-002", f"{run_id!r} is not a run id (expected yyyy-mm-dd-HHMMSS)")
        path = self.manifest_path(run_id)
        if not path.is_file():
            raise PipelineError.of("E-RUN-002", f"run {run_id} does not exist in {self.dir}")
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PipelineError.of("E-RUN-002", f"the manifest of run {run_id} cannot be read: {exc}") from None
        if not isinstance(manifest, dict) or manifest.get("run_id") != run_id:
            raise PipelineError.of("E-RUN-002", f"the manifest of run {run_id} is not a run manifest")
        return manifest

    def save(self, manifest: dict[str, Any]) -> None:
        atomic_write_bytes(self.manifest_path(manifest["run_id"]),
                           json.dumps(manifest, indent=2, default=str).encode("utf-8"), directory=self.dir)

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


def check_manifest_version(manifest: dict[str, Any]) -> None:
    """Accept the engine's manifest major version with a minor not above its own (FR-VER-03, E-RUN-007)."""
    found = str(manifest.get("schema_version", ""))
    major, minor = (int(part) for part in MANIFEST_SCHEMA_VERSION.split("."))
    match = re.fullmatch(r"(\d+)\.(\d+)", found)
    if match is None or int(match[1]) != major or int(match[2]) > minor:
        raise PipelineError.of(
            "E-RUN-007",
            f"run {manifest.get('run_id')} has manifest schema_version {found or '<missing>'}; "
            f"this engine reads {major}.0 to {MANIFEST_SCHEMA_VERSION}",
            found=found, supported=f"{major}.x (minor <= {minor})")


def verified_artifacts(manifest: dict[str, Any], stage: str, required: Iterable[str] | None,
                       optional: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Return the artifacts of an upstream stage after checking each file's SHA-256 (FR-RUN-02, E-RUN-006).

    Args:
        manifest: The run manifest, the only place upstream artifacts are looked up (ADR-005).
        stage: The upstream stage whose artifacts are needed.
        required: Artifact kinds that must be listed; ``None`` means every artifact the stage recorded.
        optional: Artifact kinds used when listed.

    Returns:
        The manifest entries (kind, path, sha256) of the verified artifacts.

    Raises:
        PipelineError: E-RUN-006 naming every artifact that is missing or whose bytes changed.
    """
    listed = manifest["stages"].get(stage, {}).get("artifacts", [])
    wanted = None if required is None else set(required) | set(optional)
    problems = [Finding("E-RUN-006", f"the manifest lists no {kind} artifact for stage {stage}", {"artifact": kind})
                for kind in (required or ()) if not any(a["kind"] == kind for a in listed)]
    chosen = [a for a in listed if wanted is None or a["kind"] in wanted]
    for artifact in chosen:
        path = Path(artifact["path"])
        if not path.is_file():
            problems.append(Finding("E-RUN-006", f"artifact {artifact['kind']} ({path}) is missing",
                                    {"artifact": artifact["kind"], "path": str(path)}))
        elif (actual := sha256_file(path)) != artifact["sha256"]:
            problems.append(Finding("E-RUN-006", f"artifact {artifact['kind']} ({path}) changed after stage {stage} "
                                    "recorded it", {"artifact": artifact["kind"], "path": str(path),
                                                    "expected_sha256": artifact["sha256"], "actual_sha256": actual}))
    if problems:
        raise PipelineError(problems)
    return chosen


def new_manifest(*, project_name: str, config_sha256: str, resolved_config: dict[str, Any],
                 custom_metrics_sha256: str | None, feature_plugins_sha256: str | None) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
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
