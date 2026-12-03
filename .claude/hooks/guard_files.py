"""PreToolUse hook for Claude Code's file tools (Edit, Write, MultiEdit, NotebookEdit).

* Generated files: refused (permission "deny"), with the generator to run instead.
* Rule files (checks, CI, gates, hooks, instructions): the user is asked first (permission "ask"),
  so a guardrail is never loosened without a person seeing it.
Anything else: no decision, the normal permission rules apply.
"""

from __future__ import annotations

import json
import sys

from guard_paths import GENERATED, RULE_FILES, match, relative


def decide(payload: dict) -> tuple[str, str] | None:
    tool_input = payload.get("tool_input") or {}
    target = tool_input.get("file_path") or tool_input.get("notebook_path")
    rel = relative(target, payload.get("cwd")) if target else None
    if rel is None:
        return None
    hit = match(rel, GENERATED)
    if hit:
        return "deny", (f"{rel} is a generated file; do not edit it by hand. Change its source and regenerate: "
                        f"{hit[1]}.")
    hit = match(rel, RULE_FILES)
    if hit:
        return "ask", (f"{rel} is a guardrail file ({hit[1]}). Changing it can weaken a check, so the user "
                       "approves each change.")
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0
    decision = decide(payload)
    if decision:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": decision[0],
                                                 "permissionDecisionReason": decision[1]}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
