# content-agent

A team of AI agents that makes three short vertical videos a day and posts them to
Instagram Reels, TikTok and YouTube Shorts. It runs on GitHub Actions on a timer, so nothing
needs to be running on your computer.

## What happens each day

| Time (your time zone) | What runs | |
|---|---|---|
| ~5am, 10:40am, 3:40pm | **Make today's reel** | Research → outliers → hooks → strategy → script → fact check → video → frame check → cover + caption |
| only if you turn approval on | **You** | Tap **✅ Approve** or **⏭ Skip** in Telegram. The Telegram listener answers within seconds and uploads an approved reel right away (`post_on_approval` in config.yaml) |
| every 2 hours | **Approvals, replies and analytics** | Confirms your tap, replies to comments, DMs the guide to anyone who comments the keyword, checks posts that are 3 days old |
| noon, 4pm, 7pm | **Post approved reels** | Posts the next finished video by itself, then messages you the link |

**The agents**
1. **Research** (free) searches YouTube Shorts for your `research_queries` and compares each Short's views with
   its channel's average. Optional: Instagram reels from `research_accounts` through Apify (paid).
2. **Outlier finder** keeps videos with 10x their account's usual views (3x if nothing hits 10x).
3. **Hook agent** looks at how each outlier opens and saves it to `data/hook_bank.json`, which starts with
   15 proven hook formulas so it works from day one.
4. **Strategy agent** picks a topic that won for others and that you haven't made, using the content map, hook bank and lessons.
5. **Script agent** writes about 10 quick scenes for a skit (one line each), or 5–8 for the other videos, around a proven hook.
6. **Fact checker** searches the web for every claim. Anything without a source goes back to be rewritten.
7. **Our own studio** makes the video with code, so **it costs nothing**: no AI video credits and no extra accounts.
   Skits are filmed in 3D with Blender (`content_agent/studio/`): characters who act, furnished rooms, soft light, a camera
   that cuts every 1–3 seconds, lips that match the words, and public-domain sounds. Several of GitHub's free computers film
   one video together (`film.yml`). Tips, lists and stories are animated pages (big headlines, chats, checklists, charts),
   recorded frame by frame by a headless browser.
   Voices: Google's free voices act out every line with a stage direction ("deadpan, bored"); when their free requests for the
   day are used up, open-source voices on GitHub's machine take over.
   Music: made in code, or drop royalty-free tracks into `assets/music/<mood>/` (see the README there).
8. **Looks**: 5 color themes in `config.yaml` (Midnight, Paper, Neon, Mint, Sunset), rotated daily.
9. **Cover + caption**: the hook scene is the cover; Claude writes the caption and hashtags.
10. **Approval** is off: videos post by themselves. To check them first, set `config.yaml` → `approval` → `mode: always`: you then get each video on Telegram with a ✅ and a ⏭.
11. **Posting** one video at noon, 4pm and 7pm (`post_hours`). AI content is labeled where the platform supports it (TikTok `is_aigc`, YouTube "altered or synthetic content").
12. **Reply agent** answers genuine comments on Instagram and YouTube and ignores spam. TikTok's API doesn't allow comment replies.
13. **Analytics agent**, 3 days after each post: a **hit** (2x your normal) adds its hook as proven and writes 3 variants to test. A **flop** (0.5x) becomes one lesson in `data/lessons.md`, which the strategy agent reads every morning.

Everything the agents learn is in `data/` and is committed back to the repo after each run.

## Setup, one step at a time

Each piece turns on as soon as its secrets are added. Until then it's skipped.
Add secrets in GitHub: **Settings → Secrets and variables → Actions → New repository secret**.

| # | What | Secrets | Unlocks |
|---|---|---|---|
| 1 | Claude subscription token: on your computer run `claude setup-token` (Claude Code, signed in with your Pro/Max plan) | `CLAUDE_CODE_OAUTH_TOKEN` | everything Claude does: the daily videos (research, plan, script, fact check, storyboard), learning, comment replies and analytics, all on your plan |
| 2 | Telegram bot (see below) | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | approval on your phone |
| 3 | Google Cloud project with YouTube Data API (free) | `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN` | free research, plus posting, replies, analytics on YouTube |
| 4 | Instagram and TikTok through [Buffer](https://buffer.com) (free plan, up to 3 accounts; see below) | `BUFFER_API_KEY` | posting on Instagram and TikTok, and their view counts |
| – | Instead of Buffer: your own Meta app + Instagram Business/Creator account | `IG_USER_ID`, `IG_ACCESS_TOKEN` | posting, replies, DMs, analytics on Instagram |
| – | Instead of Buffer: your own TikTok developer app (TikTok hides posts from apps it hasn't checked) | `TIKTOK_CLIENT_KEY`, `TIKTOK_CLIENT_SECRET`, `TIKTOK_REFRESH_TOKEN` | posting and analytics on TikTok |
| 5 | Gemini key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey), free as long as you don't set up billing for it | `GEMINI_API_KEY` | voices that act, and Gemini watches the 3 biggest Shorts each morning (hook, pacing, captions, voice) so Claude learns the format |
| – | Optional, free: re-run `scripts/youtube_auth.py` (adds read-only YouTube Analytics) and replace `YT_REFRESH_TOKEN` | – | analytics sees the second viewers swipe away and turns it into a lesson |
| – | Optional: Apify ([apify.com](https://apify.com)), paid | `APIFY_TOKEN` | studying specific Instagram accounts |

Video making needs no secrets at all.

**Telegram bot:** in Telegram, message **@BotFather** → `/newbot` → copy the token. Then send your new
bot any message, open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser, and copy
`"chat":{"id": ...}`. That number is `TELEGRAM_CHAT_ID`.

**Instagram and TikTok:**
1. Make the accounts in the apps. Instagram: Settings → Account type and tools → switch to a professional account (Creator).
   Buffer can't post to a personal one. TikTok: leave it a personal account; its Creator Rewards program doesn't take business ones.
2. Sign up at [buffer.com](https://buffer.com) (free plan), confirm your email, and connect both under Channels, with automatic
   publishing. Be logged into the new accounts in that browser first: Buffer takes whichever account is logged in.
3. In Buffer: Settings → API → Personal Access → New Key. Leave all permissions ticked and let it last 1 year (the most there
   is). Copy it right away: it's shown once. When it runs out, Telegram tells you; make a new one and save it over the old one.
4. Save the key here as the secret `BUFFER_API_KEY`, then run **Check setup**: it says "ready" for each account.

From then on every video goes to YouTube, TikTok and Instagram. One that refuses a video doesn't hold up the
others: it's tried again within two hours, and nothing is ever posted twice.

**Then edit `config.yaml`:** your time zone, the 10 accounts to study, your niches, and the guide link
for keyword DMs.

## Running it by hand

In GitHub → **Actions**, pick a workflow → **Run workflow**:
- **Make today's reel** (tick *dry run* for a test video: it's sent to Telegram marked as a test and never posted; type a *topic* to pick it yourself).
  The finished video is attached to the run under **Artifacts**.
- **Film a video**: films a script file from this repo and puts the result on the `previews` branch. To film it again
  with the same voices, type the first try's name under *voices*.
- **Post approved reels** (tick *now* to post immediately instead of waiting for the next slot)
- **Swap or remove a video on the channel**: takes extra copies down, or puts a better version of a posted video up and then takes the old one down

Locally: `pip install -r requirements.txt`, set the secrets as environment variables, then
`python -m content_agent status` / `create --dry-run` / `post --now` / `engage`.
Tests: `pip install pytest && pytest`.

## Making or fixing a video by chatting with Claude

Open this repo in Claude Code (or the Claude app with Code) and say something like
*"make a reel about 3 free AI tools for budgeting"* or *"make scene 2 a chat and use the Neon theme"*.
The `make-reel` skill (`.claude/skills/make-reel/SKILL.md`) has Claude write the script file and run
`python -m content_agent render`, which uses no API credits. Example script: `examples/script.json`.
Preview every layout: `python scripts/preview.py`.

## Costs

Nothing here can send a bill, and a test (`tests/test_free.py`) fails if a change could.

- GitHub Actions: standard machines are free without limit for public repos. We only use those (`ubuntu-latest`), never the
  paid "larger runners". If you ever make the repo private, minutes start to count.
- Claude: everything runs on your Claude subscription (it counts toward your plan's limits, no API credits). No workflow gets
  an `ANTHROPIC_API_KEY`: if you saved one as a secret, you can delete it. Only `python -m content_agent create`, the older
  version of the daily run for your own computer, uses paid API credits.
- Google (voices, watching Shorts): the free tier. When it's used up for the day, Google just says no and our own voices take
  over. It stays free as long as you never set up billing for that key in Google AI Studio.
- YouTube: free, within YouTube's daily quota. Buffer: free plan.
- Video, music and sounds: made with free, open-source tools and public-domain recordings.
- Apify (optional) is the only paid service in here. It's off unless you add its key.

## Clipping (separate from the daily videos)

Actions → **Clip a stream or video** → paste a link (Twitch/Kick VOD or clip, Google Drive/Dropbox link from a
clipping campaign, or a direct .mp4), how many clips, and the campaign's rules. It downloads the video, transcribes it
for free (faster-whisper), finds the loud moments, and Claude (your subscription) picks the best ones. Then each clip
is cut to 9:16 (blurred fit, center crop, or facecam-over-gameplay), gets word-by-word captions and a hook title, and
is sent to Telegram and saved to the `previews` branch. Nothing is posted automatically.

**Automatic:** list the channels you're allowed to clip in `data/clip_sources.yaml` (with what the permission is).
Every night at about 7:15pm Central, the workflow takes the newest stream from a listed channel that hasn't been
clipped yet, finds its busiest 40 minutes, makes the clips and sends them to Telegram. `data/clips_done.json`
remembers what was clipped.

Only clip content you have permission to use (clipping campaigns, streamers who allow it, your own footage), credit
the creator, and post clips on a separate account from your original-content channel.

## Teach the agents from YouTube

Actions → **Learn from YouTube** → Run workflow → paste one or more YouTube links. For each video:

1. Gemini (free) watches it and writes down everything that's said, twice, and everything that's shown. If too much is
   missing, it's tried again later.
2. Claude (your subscription, at max effort) studies that and improves the rulebooks: one per job in
   `data/skills/`, for research, strategy, script, visuals, sound, packaging, clips, replies, analytics, AI business and trading.
3. Every agent reads the rulebooks for its job before it works, starting with the next video. So do chat sessions and any
   sub-agents they start (see `CLAUDE.md`). On style and pacing the rules win over the agents' built-in instructions; on
   safety, facts and campaign rules the built-in instructions win.

Or let the agents pick: type a number under **find** and they search YouTube for the most-watched videos of the last year on
each of `learn_topics` in `config.yaml` (content creation, building a business using AI, stock trading) and learn from that many.

Links wait in a queue until they're learned. If Gemini is busy or your Claude limit is used up, it tries again every 3
hours. Telegram tells you about anything that failed, and when the whole queue is done.

`data/skills/videos/` has notes on each video: what it teaches, what we took from it, and which claims nobody checked. To make
the agents forget a rule, delete its line. `python -m content_agent rules` prints everything they've learned.
