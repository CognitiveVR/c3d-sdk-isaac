#!/usr/bin/env bash
# Only the tests that cover what changed, at once (tools/test_all.sh runs them):
#   ci     any change to the package, the tests or the build: the CI suite on every core, about 40 s
#   isaac  code that runs inside Isaac (readers, models, sessions, uploads, the watcher, import): the Isaac test files
#          that use it, not all six
#   ext    the panel and what it shows (exts/, panel, account, the record, the watcher): the extension suite
# Docs (*.md) need none. A file it doesn't know runs all three.
#   tools/test_changed.sh                    what isn't committed yet (and new files)
#   tools/test_changed.sh --since origin/mvp  that, plus every commit since (before a push)
#   tools/test_changed.sh --dry-run           say what would run, and why, without running it
#   tools/test_changed.sh --files a.py b.py   as if these had changed
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
since="" dry=0 given=()
while [ $# -gt 0 ]; do
  case "$1" in
    --since) since="$2"; shift 2 ;;
    --dry-run) dry=1; shift ;;
    --files) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do given+=("$1"); shift; done ;;
    *) echo "test_changed.sh: unknown argument $1 (--since REV, --dry-run, --files ...)" >&2; exit 2 ;;
  esac
done

if [ ${#given[@]} -gt 0 ]; then
  changed=$(printf '%s\n' "${given[@]}" | sort -u)
else
  changed=$( { git diff --name-only ${since:+"$since"} HEAD; git diff --name-only; git diff --name-only --cached;
               git ls-files --others --exclude-standard; } | sort -u)
fi

L=tests/test_   # the Isaac test files, by what they use
READ="${L}isaac_lab_local.py ${L}models_local.py ${L}session_local.py ${L}upload_local.py"
MODELS="${L}models_local.py ${L}import_local.py ${L}upload_local.py"
SESSIONS="${L}session_local.py ${L}upload_local.py"
UPLOAD="${L}upload_local.py ${L}watch_local.py ${L}import_local.py"
ALL_ISAAC="$READ $MODELS ${L}watch_local.py"

ci=0 ext=0 isaac=""
why=()
need() {  # file, then what it needs: ci, ext, or Isaac test files
  local file=$1
  shift
  local parts=()
  for n in "$@"; do
    case "$n" in
      ci) ci=1; parts+=(ci) ;;
      ext) ext=1; parts+=(ext) ;;
      *) isaac="$isaac $n"; parts+=("isaac:$(basename "$n" .py | sed 's/^test_//; s/_local$//')") ;;
    esac
  done
  local said
  said=$(printf '%s\n' "${parts[@]}" | awk 'NF && !seen[$0]++' | tr '\n' ' ' | sed 's/ $//')
  why+=("$file -> ${said:-nothing}")
}

P=src/cognitive3d_isaac
for f in $changed; do
  case "$f" in
    *.md|docs/*|LICENSE*|.gitignore|.gitattributes) need "$f" ;;
    tools/fixtures/*|tools/large_files.py|tools/test_all.sh|tools/test_changed.sh) need "$f" ;;
    $P/readers/*|$P/recording.py|$P/hdf5.py) need "$f" ci $READ ${L}import_local.py ;;
    $P/models/*|$P/geometry.py|$P/usd_joints.py|$P/usd_fields/*|$P/schemas/*) need "$f" ci $MODELS ;;
    $P/session/*|$P/pose/*) need "$f" ci $SESSIONS ;;
    $P/uploader.py|$P/known.py|$P/c3d.py) need "$f" ci $UPLOAD ;;
    $P/watcher.py) need "$f" ci ${L}watch_local.py ext ;;
    $P/importer/*) need "$f" ci ${L}import_local.py ;;
    $P/state.py) need "$f" ci $UPLOAD ext ;;
    $P/panel.py|$P/account.py) need "$f" ci ext ;;
    $P/*) need "$f" ci ;;
    tests/test_*_local.py) need "$f" "$f" ;;
    tests/conftest.py|tests/fake_c3d.py|tests/fixtures/*|tests/c3d_test_tasks/*) need "$f" ci $ALL_ISAAC ext ;;
    tests/*) need "$f" ci ;;
    exts/*|tools/test_ext.sh|tools/build_ext.sh) need "$f" ext ;;
    tools/test_isaac.sh) need "$f" $ALL_ISAAC ;;
    pyproject.toml|.github/*) need "$f" ci ;;
    *) need "$f" ci $ALL_ISAAC ext ;;  # not known: everything
  esac
done

isaac=$(echo $isaac | tr ' ' '\n' | sed '/^$/d' | sort -u | tr '\n' ' ' | sed 's/ $//')
suites=()
[ "$ci" = 1 ] && suites+=(ci)
[ -n "$isaac" ] && suites+=(isaac)
[ "$ext" = 1 ] && suites+=(ext)

[ -n "$changed" ] || { echo "Nothing changed${since:+ since $since}: no tests to run."; exit 0; }
printf '%s\n' "${why[@]}"
if [ ${#suites[@]} -eq 0 ]; then
  echo "Nothing to test for these changes."
  exit 0
fi
echo "Runs: ${suites[*]}${isaac:+ (isaac: $(echo $isaac | sed 's#tests/##g'))}"
[ "$dry" = 1 ] && exit 0
ISAAC_TESTS="$isaac" exec "$repo/tools/test_all.sh" "${suites[@]}"
