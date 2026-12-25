#!/bin/bash
# preview_branch.sh NAME FOLDER: put a folder's files on the `previews` branch, in previews/NAME.
# The branch only holds test results, nothing that's posted. Several runs may save at once, so it tries again after a clash.
set -euo pipefail
name=$1 files=$(realpath "$2")
work=$(mktemp -d)
git worktree add -q --detach "$work"
trap 'git worktree remove --force "$work"' EXIT
cd "$work"
for try in 1 2 3 4 5; do
  if git fetch -q --depth=1 origin previews; then
    git checkout -q --detach FETCH_HEAD
  else
    git checkout -q --orphan previews-new && git rm -rqf .
  fi
  mkdir -p "previews/$name" && cp -r "$files"/. "previews/$name/"
  git add -f "previews/$name"
  git -c user.name="content-agent[bot]" -c user.email="content-agent@users.noreply.github.com" commit -qm "Preview $name"
  if git push -q origin HEAD:refs/heads/previews; then exit 0; fi
  sleep $((try * 3))
done
echo "Couldn't save to the previews branch" >&2
exit 1
