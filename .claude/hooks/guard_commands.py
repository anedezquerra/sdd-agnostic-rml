"""PreToolUse hook for shell commands (Bash and PowerShell tools).

Permission rules match command prefixes only (`git push --force` but not `git push origin x --force`),
so the decisions that must hold whatever the spelling are made here, from the whole command:

deny  force pushes, pushes to main, skipping git hooks (--no-verify, core.hooksPath), history rewrites
      (filter-branch, filter-repo), turning off Claude Code hooks;
ask   every other push, destructive git and file commands, and shell writes that touch a generated or
      guardrail file (the file-tool hook cannot see those).
Anything else: no decision, the normal permission rules apply.
"""

from __future__ import annotations

import json
import re
import sys

from guard_paths import GENERATED, RULE_FILES

DENY = [
    (r"\bgit\b[^;&|\n]*\bpush\b[^;&|\n]*(?:\s--force(?:-with-lease)?\b|\s-[a-zA-Z]*f\b|\s\+\S)",
     "force pushes are not allowed; push a new commit instead"),
    (r"\bgit\b[^;&|\n]*\bpush\b[^;&|\n]*(?:\s|:)(?:refs/heads/)?main\b",
     "main is protected: push a branch and merge it through a pull request"),
    (r"\bgit\b[^;&|\n]*\s--no-verify\b", "git hooks must not be skipped (--no-verify)"),
    (r"\bgit\b[^;&|\n]*core\.hooksPath", "git hooks must not be redirected (core.hooksPath)"),
    (r"\bgit\b[^;&|\n]*\b(?:filter-branch|filter-repo)\b", "history rewrites need the maintainer, not Claude"),
    (r"disableAllHooks", "Claude Code hooks must not be turned off"),
]
ASK = [
    (r"\bgit\b[^;&|\n]*\bpush\b", "pushing publishes commits; the user approves each push"),
    (r"\bgit\b[^;&|\n]*\breset\b[^;&|\n]*--hard\b", "git reset --hard discards work"),
    (r"\bgit\b[^;&|\n]*\bclean\b[^;&|\n]*\s-[a-zA-Z]*f", "git clean deletes untracked files"),
    (r"\bgit\b[^;&|\n]*\bbranch\b[^;&|\n]*\s-D\b", "git branch -D deletes a branch that may not be merged"),
    (r"\bgit\b[^;&|\n]*\b(?:checkout|restore)\b[^;&|\n]*\s--\s", "this discards uncommitted changes"),
    (r"\bgit\b[^;&|\n]*\bstash\b[^;&|\n]*\b(?:drop|clear)\b", "this deletes stashed work"),
    (r"\bgit\b[^;&|\n]*\b(?:reflog\s+expire|gc\b[^;&|\n]*--prune)", "this makes deleted commits unrecoverable"),
    (r"\brm\s+(?:-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r)\b", "rm -rf deletes files permanently"),
    (r"\bRemove-Item\b[^;&|\n]*-Recurse", "Remove-Item -Recurse deletes files permanently"),
]
WRITE_VERBS = re.compile(
    r"\bsed\b[^;&|\n]*\s-i|\btee\b|\b(?:mv|cp|rm|truncate|chmod)\s|\b(?:Set-Content|Add-Content|Out-File|"
    r"Remove-Item|Move-Item|Copy-Item|New-Item|Clear-Content)\b|(?<![0-9&])>{1,2}(?!&)")


def decide(command: str) -> tuple[str, str] | None:
    for pattern, reason in DENY:
        if re.search(pattern, command):
            return "deny", reason
    if WRITE_VERBS.search(command):
        text = command.replace("\\", "/")
        for table, label in ((GENERATED, "a generated file"), (RULE_FILES, "a guardrail file")):
            hit = next((p for p in table if p.rstrip("/") in text), None)
            if hit:
                return "ask", (f"this shell command may write {label} ({hit}); file-tool hooks cannot see shell "
                               "writes, so the user approves it")
    for pattern, reason in ASK:
        if re.search(pattern, command):
            return "ask", reason
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0
    command = (payload.get("tool_input") or {}).get("command") or ""
    decision = decide(command)
    if decision:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": decision[0],
                                                 "permissionDecisionReason": decision[1]}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
