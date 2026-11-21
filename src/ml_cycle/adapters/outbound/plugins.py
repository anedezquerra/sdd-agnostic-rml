"""Project plugin modules registered under stable, content-addressed names (FR-FE-06, SEC-10).

Fitted plugin transformers are pickled by reference to their module, so the module must have the same
name at training and inference time. The name is derived from the source's SHA-256, so two different
plugin sources never share a name inside one process.
"""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path
from typing import Any

PREFIX = "ml_cycle_feature_plugins_"


def module_name_for(sha256: str) -> str:
    return PREFIX + sha256[:16]


def register_source(source: str, filename: str, sha256: str | None = None) -> str:
    """Execute plugin source as a module registered in ``sys.modules``; return the module name."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if sha256 is not None and digest != sha256:
        from ml_cycle.shared.errors import PipelineError

        raise PipelineError.of("E-SEC-002", f"embedded plugin source {filename} does not match its SHA-256")
    name = module_name_for(digest)
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__file__ = filename
        sys.modules[name] = module
        try:
            exec(compile(source, filename, "exec"), module.__dict__)  # noqa: S102 - trusted project code (SEC-02)
        except BaseException:
            del sys.modules[name]
            raise
    return name


def register_file(path: Path) -> tuple[str, dict[str, Any]]:
    """Register a project plugin file; return its module name and the bundle ``plugins`` entry."""
    source = path.read_bytes().decode("utf-8")
    sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    name = register_source(source, path.name)
    return name, {"module_name": name, "filename": path.name, "sha256": sha256, "source": source}
