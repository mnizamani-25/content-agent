# content-agent

Daily short-video pipeline (research → strategy → script → fact check → animated video → Telegram
approval → posting → replies → analytics). See README.md.

- **Before you do a job for this channel, read its rulebook**, `data/skills/<job>.md`: research, strategy, script, visuals,
  sound, packaging, clips, replies, analytics, business (for AI and money topics) or trading (for stock market topics). It's what we learned from YouTube videos (examples in quotes only show
  what a rule means: come up with your own, never reuse them). It applies to sub-agents too: if you're a sub-agent, read
  the rulebooks for your task before you start; if you start one, tell it which to read.
- To make or change a video in chat, use the `make-reel` skill (`.claude/skills/make-reel/SKILL.md`). To teach the agents
  from a YouTube link, use the `learn-from-youtube` skill. TikTok and Instagram links: `watch.yml` (Gemini's notes; what's worth
  keeping goes in `data/playbook.md`). To message the owner on Telegram from a chat: `message.yml`.
- 3D skits are filmed by our own studio in Blender (`content_agent/studio/`); other scenes are animated HTML
  (`content_agent/scenes.py`) recorded by headless Chromium. Voices act with Google's free voices (`content_agent/voices.py`),
  or local ones as a fallback. `film.yml` films a script on several computers at once. No video credits.
- Agent memory lives in `data/` and is committed by the workflows; don't hand-edit `posts.json` while a run is going.
- Before you call a change done, follow the `verify` skill (`.claude/skills/verify/SKILL.md`). Tests: `scripts/test_all.sh`. Locally, Chromium may need `CHROMIUM_PATH` set.
