#!/usr/bin/env bash
# Commits the agent's memory (data/) back to the repo after a run.
set -euo pipefail
git config user.name "content-agent[bot]"
git config user.email "content-agent@users.noreply.github.com"
git add data/
if git diff --cached --quiet; then
  echo "No memory changes."
  exit 0
fi
git commit -m "${1:-Update agent memory}"
for i in 1 2 3; do
  if git pull --rebase --quiet; then git push && exit 0; else git rebase --abort || true; fi
  sleep $((i * 5))
done
echo "Couldn't push memory changes" >&2
exit 1
