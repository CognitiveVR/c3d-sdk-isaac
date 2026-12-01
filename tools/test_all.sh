#!/usr/bin/env bash
# The test suites at once, about 2-3 minutes for all three (the first run after a clean cache is slower: test_ext.sh
# says why). Arguments: which suites (default all three); tools/test_changed.sh picks them from what changed.
#   ci     tests not marked isaac, on every core (what GitHub runs, plus the formatter checks when there's a checkout)
#   isaac  tools/test_isaac.sh: tests marked isaac, in Isaac Lab's Python
#   ext    tools/test_ext.sh: the panel in headless Isaac Sim
# One line each: passed or failed, seconds, its last result line and its log. Exits 1 if any failed. PYTHON: the
# Python with the dev dependencies (default .venv/bin/python); C3D_TEST_LOGS: where the logs go (default a new
# temporary folder, kept).
set -uo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
python="${PYTHON:-$repo/.venv/bin/python}"
logs="${C3D_TEST_LOGS:-$(mktemp -d -t c3d-isaac-tests.XXXXXX)}"
mkdir -p "$logs"
cd "$repo"

run() {  # name command...: runs it, then writes "<exit code> <seconds>" to <name>.done
  local name=$1 start
  shift
  start=$(date +%s)
  "$@" > "$logs/$name.log" 2>&1
  echo "$? $(( $(date +%s) - start ))" > "$logs/$name.done"
}

if [ $# -gt 0 ]; then suites=("$@"); else suites=(ci isaac ext); fi
for name in "${suites[@]}"; do
  case "$name" in ci|isaac|ext) ;; *) echo "test_all.sh: no suite $name (ci, isaac, ext)" >&2; exit 2 ;; esac
done
echo "c3d-isaac tests: ${suites[*]} at once; logs in $logs"
for name in "${suites[@]}"; do
  case "$name" in
    ci) run ci "$python" -m pytest -m "not isaac" -n auto -q -p no:cacheprovider & ;;
    isaac) run isaac tools/test_isaac.sh -q & ;;
    ext) TEST_EXT_LOG="$logs/ext.kit.log" run ext tools/test_ext.sh & ;;
  esac
done
wait

failed=0
for name in "${suites[@]}"; do
  read -r code seconds < "$logs/$name.done"
  last=$(grep -E "[0-9]+ (passed|failed)|^Ran " "$logs/$name.log" | tail -1)
  if [ "$code" = 0 ]; then verdict=passed; else verdict=FAILED; failed=1; fi
  printf '%-6s %-7s %4ss  %s  (%s)\n' "$name" "$verdict" "$seconds" "$last" "$logs/$name.log"
done
exit "$failed"
