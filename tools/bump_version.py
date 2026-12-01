#!/usr/bin/env python3
"""Set, or check, every declaration of the plugin's version.

    tools/bump_version.py 0.2.0            rewrite every declaration to 0.2.0
    tools/bump_version.py --check          exit non-zero unless every declaration says the same version
    tools/bump_version.py --check 0.2.0    ... and that version is 0.2.0 (the release workflow, against its tag)

The declarations: the package's version in pyproject.toml, `__version__` in the package (what sessions and models
record), and the extension's version in its extension.toml. CHANGELOG.md isn't one: its section is added by hand.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DECLARATIONS = [  # (file, the declaration's line: its first match in the file is the one)
    ("pyproject.toml", re.compile(r'^version = "([^"]*)"$', re.M)),
    ("src/cognitive3d_isaac/__init__.py", re.compile(r'^__version__ = "([^"]*)"$', re.M)),
    ("exts/cognitive3d.isaac/config/extension.toml", re.compile(r'^version = "([^"]*)"$', re.M)),
]
VERSION = re.compile(r"^\d+\.\d+\.\d+$")


def declared():
    out = {}
    for name, pattern in DECLARATIONS:
        m = pattern.search((ROOT / name).read_text())
        if m is None:
            sys.exit(f"{name} declares no version")
        out[name] = m.group(1)
    return out


def main(argv):
    check = argv[:1] == ["--check"]
    args = argv[1:] if check else argv
    if len(args) > 1 or (not check and not args) or (args and not VERSION.match(args[0])):
        sys.exit("usage: bump_version.py <x.y.z> | --check [x.y.z]")
    want = args[0] if args else None
    found = declared()
    if check:
        want = want or found[DECLARATIONS[0][0]]
        wrong = {n: v for n, v in found.items() if v != want}
        for n, v in wrong.items():
            print(f"{n} declares {v}, not {want}", file=sys.stderr)
        if wrong:
            sys.exit("bump with tools/bump_version.py, merge, and only then tag")
        print(f"every declaration says {want}")
        return
    if len(set(found.values())) > 1:
        sys.exit("the declarations disagree before the bump; fix them by hand first: " +
                 ", ".join(f"{n} {v}" for n, v in found.items()))
    for name, pattern in DECLARATIONS:
        path = ROOT / name
        text = path.read_text()
        m = pattern.search(text)
        path.write_text(text[:m.start(1)] + want + text[m.end(1):])
    print(f"bumped {found[DECLARATIONS[0][0]]} -> {want}. Add the CHANGELOG section, merge, then tag v{want}.")


if __name__ == "__main__":
    main(sys.argv[1:])
