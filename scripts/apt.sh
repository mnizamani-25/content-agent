#!/usr/bin/env bash
# scripts/apt.sh PACKAGES...: install Ubuntu packages on GitHub's machines. It normally takes half a minute, but now and then
# the download server hangs or crawls. So we stop waiting after a while and start again, at the latest from another server.
# Only downloading gets cut off (what's in stays in), never the installing itself: that leaves a mess nobody can install over.
set -u
opts=(-o Acquire::http::Timeout=15 -o Acquire::https::Timeout=15 -o Acquire::Retries=2 -o DPkg::Lock::Timeout=60)
export DEBIAN_FRONTEND=noninteractive
for try in 1 2 3; do
  if [ "$try" = 3 ]; then # the machines prefer one server: leave it out
    sudo sed -i '/azure\.archive\.ubuntu\.com/d' /etc/apt/apt-mirrors.txt 2>/dev/null || true
  fi
  if sudo timeout -k 10 "${APT_WAIT:-90}" apt-get "${opts[@]}" update -q &&
    sudo timeout -k 10 "${APT_WAIT:-150}" apt-get "${opts[@]}" install -yq --no-install-recommends --download-only "$@" &&
    sudo apt-get "${opts[@]}" install -yq --no-install-recommends "$@"; then
    exit 0
  fi
  echo "::warning::Installing $* didn't work (try $try of 3)"
  sudo dpkg --configure -a || true # finish what was cut off halfway
done
exit 1
