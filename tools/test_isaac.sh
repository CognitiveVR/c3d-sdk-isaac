#!/usr/bin/env bash
# Tests marked `isaac`, in Isaac Lab's Python. pytest and the plugin's dependencies Isaac Lab lacks come from a side
# folder on PYTHONPATH, so Isaac Lab's venv is never changed. ISAACLAB: the Isaac Lab checkout (default
# ~/IsaacLab-3.0.0). Extra arguments go to pytest. ISAAC_TESTS: the test files to run (default every *_local.py file
# below). ISAAC_WORKERS (default 1): test files on that many workers at once, each file on one (--dist loadfile). Two
# were tried and were slower: two full model builds in Kit at once took minutes each instead of one.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
python="${ISAACLAB:-$HOME/IsaacLab-3.0.0}/.venv/bin/python"
deps="$repo/.isaac-test-deps"
# the plugin's own dependencies that Isaac Lab doesn't ship (pip install of the plugin brings them in) and pytest
[ -d "$deps/capnp" ] && [ -d "$deps/zstandard" ] && [ -d "$deps/_pytest" ] && [ -d "$deps/keyring" ] && \
  [ -d "$deps/xdist" ] || uv pip install --quiet --python "$python" --target "$deps" \
  pytest pytest-xdist "pycapnp>=2" "zstandard>=0.22" "keyring>=24"
workers="${ISAAC_WORKERS:-1}"
parallel=()
[ "$workers" -gt 1 ] && parallel=(-n "$workers" --dist loadfile)
cd "$repo"
files=(${ISAAC_TESTS:-tests/test_isaac_lab_local.py tests/test_models_local.py tests/test_session_local.py \
  tests/test_upload_local.py tests/test_watch_local.py tests/test_import_local.py tests/test_cameras_local.py})
[ "${#files[@]}" -lt "$workers" ] && parallel=()
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$repo/src:$deps" "$python" -m pytest -m isaac -p no:cacheprovider "${parallel[@]}" \
  "${files[@]}" "$@"
