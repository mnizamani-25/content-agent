# content-agent

A team of AI agents that makes one short vertical video a day and posts it to
Instagram Reels, TikTok and YouTube Shorts. It runs on GitHub Actions on a timer, so nothing
needs to be running on your computer.

## What happens each day

| Time (your time zone) | What runs | |
|---|---|---|
| ~5–6am | **Make today's reel** | Research → outliers → hooks → strategy → script → fact check → video → frame check → cover + caption → sends it to your Telegram |
| whenever you're free | **You** | Tap **✅ Approve** or **⏭ Skip** in Telegram |
| every 2 hours | **Approvals, replies and analytics** | Confirms your tap, replies to comments, DMs the guide to anyone who comments the keyword, checks posts that are 3 days old |
| 7pm | **Post today's reel** | Posts the approved reel to every platform that's set up, then messages you the links |

**The agents**
1. **Research** reads the last 30 reels from each account in `config.yaml` → `research_accounts`.
2. **Outlier finder** keeps reels with 10x that account's usual views (3x if nothing hits 10x).
3. **Hook agent** looks at how each outlier opens and saves it to `data/hook_bank.json`.
4. **Strategy agent** picks a topic that won for others and that you haven't made, using the content map, hook bank and lessons.
5. **Script agent** writes 5–8 scenes around a proven hook.
6. **Fact checker** searches the web for every claim. Anything without a source goes back to be rewritten.
7. **Video agent** makes a styled image per scene, animates it, adds a voiceover, and times captions to each line. Any `.mp3` you put in `assets/music/` gets mixed in quietly.
8. **Frame check** looks at every scene and regenerates any that are broken (six fingers, melted faces).
9. **Cover + caption** picks the best frame for the cover and writes the caption and hashtags.
10. **Approval**: you get the video on Telegram. After **12 approvals in a row** with no skips, it posts without asking. One skip turns approval back on until there's a new streak. Change this in `config.yaml` → `approval`.
11. **Posting** at 7pm. AI content is labeled where the platform supports it (TikTok `is_aigc`, YouTube "altered or synthetic content").
12. **Reply agent** answers genuine comments on Instagram and YouTube and ignores spam. TikTok's API doesn't allow comment replies.
13. **Analytics agent**, 3 days after each post: a **hit** (2x your normal) adds its hook as proven and writes 3 variants to test. A **flop** (0.5x) becomes one lesson in `data/lessons.md`, which the strategy agent reads every morning.

Everything the agents learn is in `data/` and is committed back to the repo after each run.

## Setup, one step at a time

Each piece turns on as soon as its secrets are added. Until then it's skipped.
Add secrets in GitHub: **Settings → Secrets and variables → Actions → New repository secret**.

| # | What | Secrets | Unlocks |
|---|---|---|---|
| 1 | Claude API key ([console.anthropic.com](https://console.anthropic.com)) | `ANTHROPIC_API_KEY` | every agent |
| 2 | Runway API key ([dev.runwayml.com](https://dev.runwayml.com)), with credits | `RUNWAYML_API_SECRET` | video generation |
| 3 | Telegram bot (see below) | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | approval on your phone |
| 4 | Apify account ([apify.com](https://apify.com)) | `APIFY_TOKEN` | studying other accounts' reels |
| 5 | Instagram Business/Creator account + Meta app | `IG_USER_ID`, `IG_ACCESS_TOKEN` | posting, replies, DMs, analytics on Instagram |
| 6 | Google Cloud project with YouTube Data API | `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN` | posting, replies, analytics on YouTube |
| 7 | TikTok developer app | `TIKTOK_CLIENT_KEY`, `TIKTOK_CLIENT_SECRET`, `TIKTOK_REFRESH_TOKEN` | posting and analytics on TikTok |

**Telegram bot:** in Telegram, message **@BotFather** → `/newbot` → copy the token. Then send your new
bot any message, open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser, and copy
`"chat":{"id": ...}`. That number is `TELEGRAM_CHAT_ID`.

**Then edit `config.yaml`:** your time zone, the 10 accounts to study, your niches, and the guide link
for keyword DMs.

## Running it by hand

In GitHub → **Actions**, pick a workflow → **Run workflow**:
- **Make today's reel** (tick *dry run* to make a video without sending it to Telegram)
- **Post today's reel** (tick *now* to post immediately instead of waiting for 7pm)

Locally: `pip install -r requirements.txt`, set the secrets as environment variables, then
`python -m content_agent status` / `create --dry-run` / `post --now` / `engage`.
Tests: `pip install pytest && pytest`.

## Costs

Each video uses paid Claude tokens and Runway credits (one image, one clip and one voice line per scene),
and Apify charges per reel scraped. GitHub Actions minutes are free on a public repo and within the free
allowance on a private one. Check each provider's pricing page before turning on the daily schedule.
