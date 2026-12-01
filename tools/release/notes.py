#!/usr/bin/env python3
"""Prints one version's section of the extension's CHANGELOG, without its heading: the release notes for it.

    tools/release/notes.py 0.1.0 [--allow-undated]

A section starts at `## [x.y.z] - YYYY-MM-DD` and runs to the next `## ` heading. No section, an empty one, or one not
dated (`- unreleased`) is an error, so a release can't go out with blank or unfinished notes; --allow-undated, for the
release workflow's dry run, drops the date check alone.
"""
import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parents[2] / "exts" / "cognitive3d.isaac" / "docs" / "CHANGELOG.md"


def section(version, allow_undated=False):
    text = CHANGELOG.read_text()
    m = re.search(rf"^## \[{re.escape(version)}\](.*)$", text, re.M)
    if m is None:
        sys.exit(f"{CHANGELOG.name} has no section for {version}")
    if not allow_undated and not re.fullmatch(r" - \d{4}-\d{2}-\d{2}", m.group(1)):
        sys.exit(f"{CHANGELOG.name}'s {version} heading isn't dated (## [{version}] - YYYY-MM-DD): {m.group(0)}")
    rest = text[m.end():]
    end = re.search(r"^## ", rest, re.M)
    body = (rest[:end.start()] if end else rest).strip()
    if not body:
        sys.exit(f"{CHANGELOG.name}'s {version} section is empty")
    return body


if __name__ == "__main__":
    args = sys.argv[1:]
    print(section(args[0], "--allow-undated" in args[1:]))
