#!/usr/bin/env bash
# Every test, several files at a time (under a minute instead of four). Shows only the results and what failed.
#   BLENDER_PYTHON=... CHROMIUM_PATH=... scripts/test_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
one() { python -m pytest -q -p no:cacheprovider "${@:2}" > "$out/$1.txt" 2>&1; echo $? > "$out/$1.code"; }
# test_video is the slow one: its tests go to three processes
mapfile -t slow < <(python -m pytest -q -p no:cacheprovider --collect-only tests/test_video.py 2>/dev/null | grep "::")
for part in 0 1 2; do
  mine=(); for i in "${!slow[@]}"; do [ $((i % 3)) = $part ] && mine+=("${slow[$i]}"); done
  [ ${#mine[@]} -gt 0 ] && one "video-$part" "${mine[@]}" &
done
for f in tests/test_*.py; do [ "$f" = tests/test_video.py ] || one "$(basename "$f" .py)" "$f" & done
wait
bad=0
for f in "$out"/*.txt; do
  echo "$(basename "$f" .txt): $(tail -1 "$f")"
  [ "$(cat "${f%.txt}.code")" = 0 ] || { bad=1; grep -E "^(FAILED|ERROR|E  )" "$f" | head -20; }
done
exit $bad
