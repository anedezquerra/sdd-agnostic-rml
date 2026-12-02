"""PreToolUse hook: block Claude's file tools from editing generated files.

Generated files are rewritten by their generators, so a hand edit is lost or causes drift. The
generators themselves still run (they write through Python, not through Claude's file tools).
Exit code 2 blocks the tool call and shows the message on stderr to Claude.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()

# path (relative to the repository root) -> the command that regenerates it
GENERATED = {
    "src/ml_cycle/generated": "python tools/generators/codegen.py (make codegen) after changing specs/",
    "tests/fixtures/invalid/config": "python tools/generators/make_invalid_fixtures.py (make fixtures)",
    "assets/pipeline_config_intake_template.xlsx": "python tools/generators/make_intake_template.py (make intake-template)",
}


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0  # not a tool call this hook understands: let it through
    tool_input = payload.get("tool_input") or {}
    target = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not target:
        return 0
    path = Path(target)
    if not path.is_absolute():
        path = Path(payload.get("cwd") or ROOT) / path
    try:
        rel = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return 0  # outside the repository
    for prefix, how in GENERATED.items():
        if rel == prefix or rel.startswith(prefix + "/"):
            print(f"{rel} is a generated file; do not edit it by hand. Change its source and regenerate: {how}.",
                  file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
