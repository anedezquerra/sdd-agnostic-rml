"""Breaking-change detector for the JSON Schemas (ADR-008), run by `make spec-diff`.

Compares each schema in the working tree with its version on a base git ref,
classifies every difference as breaking or additive, and fails when the matching
contract version was not bumped accordingly.

Usage:
    python tools/validators/spec_diff.py [--base origin/main]
    python tools/validators/spec_diff.py --old old.json --new new.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FIXTURE = "tests/fixtures/valid/pipeline_config.yaml"
# schema path -> how its version is found ("config" = project.config_version in the fixture)
SCHEMAS = {
    "specs/data/schemas/pipeline_config.schema.json": "config",
    "specs/data/schemas/hitl_overrides.schema.json": "config",
    "specs/data/schemas/run_manifest.schema.json": "manifest",
}

LOWER_BOUNDS = ("minimum", "exclusiveMinimum", "minLength", "minItems", "minProperties")
UPPER_BOUNDS = ("maximum", "exclusiveMaximum", "maxLength", "maxItems", "maxProperties")
IGNORED = {"description", "title", "$comment", "examples", "$schema", "$id"}


@dataclass(frozen=True)
class Change:
    path: str
    breaking: bool
    message: str

    def __str__(self) -> str:
        return f"[{'BREAKING' if self.breaking else 'additive'}] {self.path}: {self.message}"


def _types(node: dict[str, Any]) -> set[str] | None:
    t = node.get("type")
    if t is None:
        return None
    return {t} if isinstance(t, str) else set(t)


def diff(old: Any, new: Any, path: str = "#") -> list[Change]:
    """Return the classified differences between two JSON Schema nodes."""
    if not isinstance(old, dict) or not isinstance(new, dict):
        return [] if old == new else [Change(path, True, "schema node replaced")]
    out: list[Change] = []

    old_props, new_props = old.get("properties", {}), new.get("properties", {})
    old_req, new_req = set(old.get("required", [])), set(new.get("required", []))
    for name in sorted(set(old_props) - set(new_props)):
        out.append(Change(f"{path}/properties/{name}", True, "property removed"))
    for name in sorted(set(new_props) - set(old_props)):
        required = name in new_req
        out.append(Change(f"{path}/properties/{name}", required, "required property added" if required else "optional property added"))
    for name in sorted((new_req - old_req) & set(old_props)):
        out.append(Change(f"{path}/required", True, f"existing property '{name}' became required"))
    for name in sorted(old_req - new_req):
        out.append(Change(f"{path}/required", False, f"property '{name}' no longer required"))
    for name in sorted(set(old_props) & set(new_props)):
        out += diff(old_props[name], new_props[name], f"{path}/properties/{name}")

    if "enum" in old or "enum" in new:
        o, n = old.get("enum"), new.get("enum")
        if o is None:
            out.append(Change(f"{path}/enum", True, "enum restriction added"))
        elif n is None:
            out.append(Change(f"{path}/enum", False, "enum restriction removed"))
        else:
            removed = [v for v in o if v not in n]
            added = [v for v in n if v not in o]
            if removed:
                out.append(Change(f"{path}/enum", True, f"values removed: {removed}"))
            if added:
                out.append(Change(f"{path}/enum", False, f"values added: {added}"))
    if old.get("const", ...) != new.get("const", ...):
        out.append(Change(f"{path}/const", True, f"const changed from {old.get('const')!r} to {new.get('const')!r}"))

    ot, nt = _types(old), _types(new)
    if ot != nt:
        if ot is None:
            out.append(Change(f"{path}/type", True, f"type restriction added: {sorted(nt or [])}"))
        elif nt is None or nt > ot:
            out.append(Change(f"{path}/type", False, f"type widened to {sorted(nt) if nt else 'any'}"))
        else:
            out.append(Change(f"{path}/type", True, f"type changed from {sorted(ot)} to {sorted(nt)}"))

    for key in LOWER_BOUNDS + UPPER_BOUNDS:
        o, n = old.get(key), new.get(key)
        if o == n:
            continue
        tighter = (o is None) or (n is not None and ((n > o) if key in LOWER_BOUNDS else (n < o)))
        out.append(Change(f"{path}/{key}", tighter, f"{key} {o} -> {n}"))

    if old.get("pattern") != new.get("pattern"):
        out.append(Change(f"{path}/pattern", new.get("pattern") is not None, f"pattern {old.get('pattern')!r} -> {new.get('pattern')!r}"))

    if "default" in old or "default" in new:
        if "default" not in new:
            out.append(Change(f"{path}/default", True, "default removed"))
        elif "default" not in old:
            out.append(Change(f"{path}/default", False, f"default {new['default']!r} added"))
        elif old["default"] != new["default"]:
            out.append(Change(f"{path}/default", True, f"default changed from {old['default']!r} to {new['default']!r}"))

    oa, na = old.get("additionalProperties", True), new.get("additionalProperties", True)
    if isinstance(oa, dict) and isinstance(na, dict):
        out += diff(oa, na, f"{path}/additionalProperties")
    elif oa != na:
        stricter = na is False or (oa is True and isinstance(na, dict))
        out.append(Change(f"{path}/additionalProperties", stricter, f"{oa!r} -> {na!r}"))

    for key in ("items", "not", "if", "then", "else", "propertyNames"):
        if key in old and key in new:
            out += diff(old[key], new[key], f"{path}/{key}")
        elif key in new:
            out.append(Change(f"{path}/{key}", True, f"'{key}' constraint added"))
        elif key in old:
            out.append(Change(f"{path}/{key}", False, f"'{key}' constraint removed"))

    for key in ("allOf", "anyOf", "oneOf"):
        o, n = old.get(key, []), new.get(key, [])
        for i in range(min(len(o), len(n))):
            out += diff(o[i], n[i], f"{path}/{key}/{i}")
        if len(n) > len(o):
            out.append(Change(f"{path}/{key}", key == "allOf", f"{len(n) - len(o)} branch(es) added"))
        elif len(o) > len(n):
            out.append(Change(f"{path}/{key}", key != "allOf", f"{len(o) - len(n)} branch(es) removed"))

    od, nd = old.get("$defs", {}), new.get("$defs", {})
    for name in sorted(set(od) - set(nd)):
        out.append(Change(f"{path}/$defs/{name}", True, "definition removed"))
    for name in sorted(set(od) & set(nd)):
        out += diff(od[name], nd[name], f"{path}/$defs/{name}")

    known = {"properties", "required", "enum", "const", "type", "pattern", "default", "additionalProperties",
             "items", "not", "if", "then", "else", "propertyNames", "allOf", "anyOf", "oneOf", "$defs", "$ref",
             "format", "uniqueItems", *LOWER_BOUNDS, *UPPER_BOUNDS, *IGNORED}
    if old.get("$ref") != new.get("$ref"):
        out.append(Change(f"{path}/$ref", True, f"$ref {old.get('$ref')} -> {new.get('$ref')}"))
    if old.get("uniqueItems", False) != new.get("uniqueItems", False):
        out.append(Change(f"{path}/uniqueItems", bool(new.get("uniqueItems")), "uniqueItems changed"))
    for key in sorted((set(old) | set(new)) - known):
        if old.get(key) != new.get(key):
            out.append(Change(f"{path}/{key}", True, f"unclassified keyword '{key}' changed (treated as breaking)"))
    return out


def parse_version(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)\.(\d+)", text.strip())
    if not m:
        raise ValueError(f"not a major.minor version: {text!r}")
    return int(m.group(1)), int(m.group(2))


def version_problem(changes: list[Change], old_v: tuple[int, int], new_v: tuple[int, int]) -> str | None:
    """Return why the version bump is insufficient for the changes, or None if it is fine."""
    if not changes:
        return None
    if any(c.breaking for c in changes):
        return None if new_v[0] > old_v[0] else f"breaking change requires a major bump (version {old_v} -> {new_v})"
    return None if new_v > old_v else f"additive change requires at least a minor bump (version {old_v} -> {new_v})"


def _git_show(ref: str, rel: str) -> str | None:
    try:
        return subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=ROOT, capture_output=True, text=True, check=True, encoding="utf-8").stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _config_version(fixture_text: str) -> tuple[int, int]:
    m = re.search(r'^\s*config_version:\s*"?(\d+\.\d+)"?', fixture_text, re.MULTILINE)
    if not m:
        raise ValueError("project.config_version not found in the reference fixture")
    return parse_version(m.group(1))


def _manifest_version(schema: dict[str, Any]) -> tuple[int, int]:
    return parse_version(schema["properties"]["schema_version"]["const"])


def compare_with_base(base: str) -> int:
    old_fixture = _git_show(base, CONFIG_FIXTURE)
    if old_fixture is None:
        print(f"[skip] base ref '{base}' not available (no commits or not fetched); nothing to compare")
        return 0
    failed = False
    for rel, kind in SCHEMAS.items():
        old_text = _git_show(base, rel)
        if old_text is None:
            print(f"[new ] {rel} (not on {base})")
            continue
        old, new = json.loads(old_text), json.loads((ROOT / rel).read_text(encoding="utf-8"))
        changes = diff(old, new)
        if kind == "config":
            old_v, new_v = _config_version(old_fixture), _config_version((ROOT / CONFIG_FIXTURE).read_text(encoding="utf-8"))
        else:
            old_v, new_v = _manifest_version(old), _manifest_version(new)
        problem = version_problem(changes, old_v, new_v)
        print(f"[{'FAIL' if problem else 'ok'}] {rel}: {len(changes)} change(s)")
        for c in changes:
            print(f"    {c}")
        if problem:
            print(f"    -> {problem}")
            failed = True
    return 1 if failed else 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="origin/main", help="git ref to compare against")
    parser.add_argument("--old", help="old schema file (pairwise mode)")
    parser.add_argument("--new", help="new schema file (pairwise mode)")
    args = parser.parse_args(argv)
    if args.old or args.new:
        if not (args.old and args.new):
            parser.error("--old and --new must be given together")
        changes = diff(json.loads(Path(args.old).read_text(encoding="utf-8")), json.loads(Path(args.new).read_text(encoding="utf-8")))
        for c in changes:
            print(c)
        print(f"{len(changes)} change(s), {sum(c.breaking for c in changes)} breaking")
        return 0
    return compare_with_base(args.base)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
