#!/usr/bin/env bash
# Large files (tools/large_files.py) in Isaac Lab's Python, as tools/test_isaac.sh runs the local tests: the
# plugin from the repo and the side folder it fills. ISAACLAB: the Isaac Lab checkout (default ~/IsaacLab-3.0.0).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
python="${ISAACLAB:-$HOME/IsaacLab-3.0.0}/.venv/bin/python"
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$repo/src:$repo/.isaac-test-deps" exec "$python" "$repo/tools/large_files.py" "$@"
