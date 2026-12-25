---
name: make-reel
description: Make, preview or fix a short vertical video (Reel/TikTok/Short) for this channel from a one-line idea, or change an existing one ("make the hook punchier", "use a chat scene", "switch to the Paper theme"). Use whenever the user asks for a video, reel, short, or a change to one.
---

# Make a reel

Videos here are animated with code: a script file describes each scene, and
`python -m content_agent render` turns it into an MP4 with a free local voice and captions.
Rendering makes no AI or paid calls, so you (Claude) can write and fix scripts directly.

## Steps

0. **Read the rulebooks**: `data/skills/script.md`, `visuals.md` and `sound.md` (and `strategy.md` if you're picking the
   topic, `packaging.md` for the title and caption). They're what we learned from YouTube videos. Check the script against
   them before you render.
1. **Write the script** as JSON in `media/<slug>.json`, following `examples/script.json`:
   - `title`, `music_mood` (hype | chill | funny | dramatic | inspiring), `sources_needed` (factual claims).
   - `voice`: a preset name from `voices` in `config.yaml`; pick by the video's mood (see each `use_for`).
   - `scenes`: 5–8 items, each `{"narration": "...", "visual": {...}}`. Narration max ~20 words, plain spoken English.
     Skits and dialogue: about 12 scenes instead, each with one line of about 9 words, because the shot stays the same
     until its line ends.
   - The first scene is the hook: pick a pattern from `data/hook_bank.json` (prefer `"status": "proven"`).
   - Read `data/lessons.md` and follow every lesson.
   - Visual layouts and their fields are documented in `LAYOUT_GUIDE` in `content_agent/scenes.py`.
     Mark 1–2 key words in a headline with `*asterisks*`. Vary layouts between scenes.
   - 3D layouts: `skit3d` (3D cartoon characters in a set, with lip sync and camera moves) and `cutaway`
     (CAD see-through machine with glowing energy flow). Code: `content_agent/scenes3d.py`; example:
     `examples/skit3d.json`. 3D frames render slower (~0.25 s per frame), so keep 3D videos under 40 s.
   - No real brand logos or lookalike app screens; say "an AI chatbot", not a product's branded UI.
2. **Check facts**: search the web for every item in `sources_needed`. Remove or fix anything you can't source.
3. **Render**: `python -m content_agent render --script media/<slug>.json --theme <Midnight|Paper|Neon|Mint|Sunset>`
   (first run downloads the voice model, ~120 MB).
4. **Look at it**: every render also saves a still of every scene in `media/<slug>-scenes-1.jpg` (and `-scenes-2.jpg` when
   there are more than 8). Look at all of them: text fits and is readable, nothing overlaps or is cut off at the edges, and
   nobody changes sides. For a closer look: `ffmpeg -ss <sec> -i media/<slug>.mp4 -frames:v 1 media/<slug>-<sec>.jpg`.
5. **Fix what the user asks** by editing the JSON and rendering again. Keep their wording where they gave it.

## Changing how everything looks
- Colors and voice: `config.yaml` (`themes`, `voice`, `voice_speed`).
- Layout design and the mascot: `CSS` in `content_agent/scenes.py`. Preview all layouts with
  `python scripts/preview.py` (writes `previews/*.jpg`).

## Posting
The **Make today's reel** workflow runs Claude Code on the owner's Claude subscription: it writes
`media/brief.md`, Claude follows this skill to make `media/<id>.json`, renders it, and writes
`media/<id>.post.json` (plan, caption, hashtags, youtube_title, sources). `python -m content_agent finish`
then saves the post and sends it to Telegram. To post a video made here, run that workflow with a topic.

## Game-screen music edits (campaigns)
Set `"hud": true` for an open-world-game screen (mini-map, health, wanted stars, `objective` per scene and a
`banner` of passed / wasted / busted on the last scene). Set `"soundtrack"` to a song file or link (e.g. a
campaign's official sound) for a music-only edit: no voiceover, each scene lasts its `seconds` (cut on the beat),
`narration` is optional on-screen text, `soundtrack_start` picks where in the song to begin.
New 3D sets: `street` (city street, palm trees, red car) and `store` (supermarket).
