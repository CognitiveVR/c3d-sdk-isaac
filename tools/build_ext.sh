#!/usr/bin/env bash
# The extension's pip_prebundle: the cognitive3d_isaac package and the dependencies Isaac Sim's Python lacks, in one
# pip pass with Isaac Sim's own Python (ISAACLAB: the Isaac Lab checkout whose .venv has Isaac Sim; default
# ~/IsaacLab-3.0.0). --dev links the package to src/ instead of copying it, so edits show after Kit's reload.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
python="${ISAACLAB:-$HOME/IsaacLab-3.0.0}/.venv/bin/python"
out="$repo/exts/cognitive3d.isaac/pip_prebundle"
rm -rf "$out"
mkdir -p "$out"
# what Isaac Sim already has (numpy, h5py, watchdog) stays out: only the missing ones, resolved together
missing=$("$python" - <<'PY'
import importlib.metadata as m
need = {"zstandard": "zstandard>=0.22", "pycapnp": "pycapnp>=2", "keyring": "keyring>=24", "watchdog": "watchdog>=4"}
out = []
for dist, req in need.items():
    try:
        m.version(dist)
    except m.PackageNotFoundError:
        out.append(req)
print(" ".join(out))
PY
)
[ -n "$missing" ] && uv pip install --quiet --python "$python" --target "$out" $missing
# a dependency's own dependencies that Isaac Sim already has (cryptography, jinja2, ...) come out again: Isaac Sim's
# copies must win, never be shadowed by ours
"$python" - "$out" <<'PY'
import csv, importlib.metadata as m, shutil, sys
from pathlib import Path
out = Path(sys.argv[1])
for info in sorted(out.glob("*.dist-info")):
    name = m.Distribution.at(info).metadata["Name"]
    try:
        m.version(name)
    except m.PackageNotFoundError:
        continue
    for row in csv.reader((info / "RECORD").read_text().splitlines()):
        f = out / row[0]
        if f.is_file():
            f.unlink()
    shutil.rmtree(info, ignore_errors=True)
    print(f"left out {name}: Isaac Sim has it")
for d in sorted((p for p in out.rglob("*") if p.is_dir() and not p.is_symlink()),
                key=lambda p: len(p.parts), reverse=True):  # folders the removals emptied, deepest first
    if not any(d.iterdir()):
        d.rmdir()
PY
if [ "${1:-}" = "--dev" ]; then
  ln -s "$repo/src/cognitive3d_isaac" "$out/cognitive3d_isaac"
else
  uv pip install --quiet --python "$python" --target "$out" --no-deps "$repo"
fi
echo "pip_prebundle: $(ls "$out" | tr '\n' ' ')"
