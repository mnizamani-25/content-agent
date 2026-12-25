#!/usr/bin/env bash
# Tells the owner on Telegram that a run broke, with a link to it.
# Needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID; without them it only prints.
set -uo pipefail
text="❌ $1
$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
if [ -z "${TELEGRAM_BOT_TOKEN:-}" ] || [ -z "${TELEGRAM_CHAT_ID:-}" ]; then echo "$text"; exit 0; fi
curl -sf "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/sendMessage" -o /dev/null \
  --data-urlencode "chat_id=$TELEGRAM_CHAT_ID" --data-urlencode "text=$text" || echo "Couldn't reach Telegram."
