#!/usr/bin/env bash
# The extension's own tests (exts/cognitive3d.isaac/cognitive3d/isaac/tests) in headless Isaac Sim, against the local
# stand-in for C3D: an empty record and model cache, the OS keyring off. ISAACLAB: the Isaac Lab checkout whose .venv
# has Isaac Sim (default ~/IsaacLab-3.0.0). Builds the extension's pip_prebundle (--dev) first if it isn't there.
# Kit's own caches (RTX shader data, Warp kernels, OmniGraph) stay in C3D_TEST_CACHE (default ~/.cache/c3d-isaac-tests)
# between runs: in an empty one Kit compiles about 300 MB of shader data first, about four minutes. One test (one
# window) with a pattern that starts with the module:
#   tools/test_ext.sh "--/exts/omni.kit.test/includeTests/0=cognitive3d.isaac.tests.test_window.TestWindow.test_check*"
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
lab="${ISAACLAB:-$HOME/IsaacLab-3.0.0}"
[ -d "$repo/exts/cognitive3d.isaac/pip_prebundle/keyring" ] || "$repo/tools/build_ext.sh" --dev
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cache="${C3D_TEST_CACHE:-$HOME/.cache/c3d-isaac-tests}"
mkdir -p "$work/data" "$cache"
rm -rf "$cache/cognitive3d-isaac"  # the plugin's model cache starts empty, as the record does
cd "$lab"
XDG_DATA_HOME="$work/data" XDG_CACHE_HOME="$cache" PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring \
  OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$repo/tests${PYTHONPATH:+:$PYTHONPATH}" \
  "$lab/.venv/bin/isaacsim" isaacsim.exp.base.kit --no-window --ext-folder "$repo/exts" --enable cognitive3d.isaac \
  --enable omni.kit.test --enable omni.kit.ui_test "--/exts/omni.kit.test/runTestsAndQuit=true" \
  "--/exts/omni.kit.test/includeTests/0=*cognitive3d*" "$@" > "$work/kit.log" 2>&1 || true
cp "$work/kit.log" "${TEST_EXT_LOG:-$repo/.test_ext.log}"
grep -E "^(test_|Ran |OK|FAILED)|Traceback|Error:|AssertionError" "$work/kit.log" | grep -v "^\[" || true
echo "log: ${TEST_EXT_LOG:-$repo/.test_ext.log}"
grep -qE "^OK" "$work/kit.log"
