# content-agent

Daily short-video pipeline (research → strategy → script → fact check → animated video → Telegram
approval → posting → replies → analytics). See README.md.

- To make or change a video in chat, use the `make-reel` skill (`.claude/skills/make-reel/SKILL.md`).
- Videos are animated HTML scenes (`content_agent/scenes.py`) recorded by headless Chromium
  (`content_agent/render.py`) with a free local voice (`content_agent/tts.py`). No video credits.
- Agent memory lives in `data/` and is committed by the workflows; don't hand-edit `posts.json` while a run is going.
- Tests: `pytest`. Locally, Chromium may need `CHROMIUM_PATH` set.
- Owner preference: when something should repeat or run on its own, build it in Zapier (Zap workflows)
  rather than other schedulers, unless they say otherwise.
