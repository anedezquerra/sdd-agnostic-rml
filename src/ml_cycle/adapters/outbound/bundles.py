"""Loading persisted model bundles safely (SEC-01, SEC-10, FR-PRD-01, FR-VER-03).

Order of checks, each before anything from the bundle is used:

1. bundle and ``.sha256`` sidecar exist (``E-PRD-001``) and the bundle bytes match the sidecar (``E-SEC-002``);
   nothing is unpickled before this passes;
2. a first unpickling pass resolves classes of embedded feature-plugin modules to inert stand-ins, so the
   bundle's ``schema_version`` (``E-PRD-006``) and ``plugins`` entries can be read without running plugin code;
3. each embedded plugin source is registered only if its recomputed SHA-256 equals the recorded one
   (``E-SEC-002``), then the bundle is unpickled for real, resolving plugin classes from that source.
"""

from __future__ import annotations

import hashlib
import io
import re
import sys
from pathlib import Path
from typing import Any

from joblib.numpy_pickle import NumpyUnpickler

from ml_cycle.adapters.outbound.plugins import PREFIX, register_source
from ml_cycle.shared.errors import PipelineError

BUNDLE_SCHEMA_VERSION = "1.1"


class _Inert:
    """Stand-in for a plugin class during the first pass: accepts any state, runs no plugin code."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        pass


class _Probe(NumpyUnpickler):  # type: ignore[misc]
    stubbed = False

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(PREFIX) and module not in sys.modules:
            self.stubbed = True
            return _Inert
        return super().find_class(module, name)


def unpickle(data: bytes, *, probe: bool) -> tuple[Any, bool]:
    """Unpickle joblib bundle bytes; with ``probe`` unknown plugin classes become inert stand-ins.

    Returns:
        The object and whether any stand-in was used (then it must be unpickled again for real).
    """
    unpickler = (_Probe if probe else NumpyUnpickler)("", io.BytesIO(data), True)
    obj = unpickler.load()
    return obj, bool(getattr(unpickler, "stubbed", False))


def check_bundle_version(found: Any, path: Path) -> None:
    """Same major version and a minor not above the engine's (ADR-008), otherwise E-PRD-006."""
    major, minor = (int(part) for part in BUNDLE_SCHEMA_VERSION.split("."))
    match = re.fullmatch(r"(\d+)\.(\d+)", str(found))
    if match is None or int(match[1]) != major or int(match[2]) > minor:
        raise PipelineError.of("E-PRD-006", f"bundle {path.name} has schema_version {found}; this engine reads "
                               f"{major}.0 to {BUNDLE_SCHEMA_VERSION}", found=str(found),
                               supported=f"{major}.x (minor <= {minor})")


def verified_bytes(path: Path) -> tuple[bytes, str]:
    """The bundle bytes and their SHA-256 after the sidecar check (SEC-01)."""
    sidecar = path.with_name(path.name + ".sha256")
    if not path.is_file() or not sidecar.is_file():
        missing = path if not path.is_file() else sidecar
        raise PipelineError.of("E-PRD-001", f"{missing.name} is missing", path=str(missing))
    try:
        data = path.read_bytes()
        expected = sidecar.read_text(encoding="ascii").strip().lower()
    except (OSError, UnicodeDecodeError) as exc:
        raise PipelineError.of("E-PRD-001", f"{path.name} or its sidecar is unreadable: {exc}", path=str(path)) from None
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise PipelineError.of("E-SEC-002", f"{path.name} does not match its .sha256 sidecar; it was not unpickled",
                               path=str(path), expected_sha256=expected, actual_sha256=actual)
    return data, actual


def load_bundle(path: Path) -> tuple[dict[str, Any], str]:
    """Load a bundle after the SEC-01 check, the version check and the embedded-plugin check.

    Returns:
        The bundle dictionary and the SHA-256 of its bytes.

    Raises:
        PipelineError: E-PRD-001, E-SEC-002 or E-PRD-006.
    """
    data, sha256 = verified_bytes(path)
    bundle, stubbed = unpickle(data, probe=True)
    if not isinstance(bundle, dict) or "schema_version" not in bundle:
        raise PipelineError.of("E-PRD-006", f"{path.name} is not a model bundle dictionary", path=str(path))
    check_bundle_version(bundle["schema_version"], path)
    for plugin in bundle.get("plugins") or []:
        register_source(plugin["source"], plugin["filename"], plugin["sha256"])
    if stubbed:
        bundle, _ = unpickle(data, probe=False)
    return bundle, sha256
