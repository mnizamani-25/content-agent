---
name: make-reel
description: Make, preview or fix a short vertical video (Reel/TikTok/Short) for this channel from a one-line idea, or change an existing one ("make the hook punchier", "use a chat scene", "switch to the Paper theme"). Use whenever the user asks for a video, reel, short, or a change to one.
---

# Make a reel

A script file (JSON) describes every scene. Our own studio turns it into an MP4: skits are filmed in 3D with characters who
act (Blender), flat scenes are animated in the browser, the voices act out their stage directions, and sound effects, foley,
room tone and music are mixed in. All free: no AI or paid calls, so you (Claude) can write and fix scripts directly.

## Steps

0. **Read the rulebooks**: `data/skills/script.md`, `visuals.md` and `sound.md` (and `strategy.md` if you're picking the
   topic, `packaging.md` for the title and caption). They're what we learned from YouTube videos. Check the script against
   them before you film.
1. **Write the script** as JSON in `media/<slug>.json`. Follow `examples/helpdesk_christmas.json` for a skit (the format we
   make most), `examples/car_engine.json` for "how it works" (a machine cut open) and `examples/script.json` for tips,
   lists and stories without characters:
   - `title`, `music_mood` (hype | chill | funny | dramatic | inspiring), `sources_needed` (factual claims).
   - `voice`: the narrator, a preset name from `voices` in `config.yaml`; pick by the video's mood (see each `use_for`).
     Characters have their own voices.
   - `scenes`: each `{"narration": "...", "speaker": "...", "how": "...", "visual": {...}}`. In a skit one scene is one line
     of about 8 words (or a silent look), 9-12 scenes. Otherwise 5-8 scenes of max ~20 words. Plain spoken English.
   - The first scene is the hook: pick a pattern from `data/hook_bank.json` (prefer `"status": "proven"`).
   - Read `data/lessons.md` and follow every lesson.
   - Every layout and field is explained in `LAYOUT_GUIDE` (`content_agent/scenes.py`) and `GUIDE`
     (`content_agent/scenes3d.py`: skits and machines in 3D, read that one twice). Mark 1-2 key words with `*asterisks*`.
   - No real brand logos or lookalike app screens; say "an AI chatbot", not a product's branded UI.
2. **Direct it like a comedy.** The words are half of it. For every line decide: who do we look at, what's the listener's
   face doing, what are the hands doing, how does the voice say it? Change at least two of those from one scene to the next.
   Give the punchline a tiny `pause` before it and a silent reaction after it. Let the thing they talk about be IN the
   picture: `props` (56 things, also in heaps: "duck*40"; they fall in right on the word that names them), `holds`, `signs`,
   `state`, an "insert". Someone who watches without sound should get the joke. `ready/allowance.json` shows how.
3. **Check facts**: search the web for every item in `sources_needed`. Remove or fix anything you can't source.
4. **Make a storyboard**: `python -m content_agent storyboard --script media/<slug>.json --theme <Midnight|Paper|Neon|Mint|Sunset>`
   It takes about two minutes, says how long the video will be, and puts a picture of every shot (with its captions) on
   `media/<slug>-board-1.jpg`, `-board-2.jpg`... Look at all of them, like an editor: would someone get the joke with the
   sound off? Do faces and poses fit the line? Does any text cover a face or run off the edge? Does anyone change sides?
   Fix the script and run it again. Skits: 20-35 seconds, or 12-18 for one single gag.
5. **Film it.** On GitHub: commit the script (as `ready/<slug>.json`: `media/` isn't kept) and run the **Film a video** workflow
   on it (`gh workflow run film.yml -f script=ready/<slug>.json`); five computers film it in about 10 minutes and the video lands on the `previews` branch. On this
   computer: `python -m content_agent render --script media/<slug>.json --theme ...` (3D skits only get the new look when
   `BLENDER_PYTHON` points at a Python with `bpy`; one computer needs about a minute per second of 3D).
   The daily workflow films by itself after the script is handed over, so don't render there.
6. **Fix what the user asks** by editing the JSON and filming again. Keep their wording where they gave it.

## Changing how everything looks
- The studio is `content_agent/studio/`: `cast.py` (the characters), `moods.py` (their faces), `act.py` (poses, motion and
  the camera plan), `sets.py` (the places), `props.py` and `things.py` (what the jokes are about: how things look, where they stand and
  how they fall), `machines.py` and `workshop.py` (the machines of "how it works"
  videos), `shoot.py` (light and filming), `director.py` (puts it all together).
- Voices: `acting_voices` (Google's, with stage directions) and `voices` (local) in `config.yaml`. Sounds: `content_agent/sound.py`
  and `assets/sounds/` (every recording is public domain: see `LICENSES.md` there before you add one).
- Flat scenes and the colour themes: `CSS` in `content_agent/scenes.py`, `themes` in `config.yaml`. Preview all layouts with
  `python scripts/preview.py` (writes `previews/*.jpg`).

## Posting
The **Make today's reel** workflow runs Claude Code on the owner's Claude subscription: it writes `media/brief.md`, Claude
follows this skill to make `media/<id>.json`, checks a storyboard, and writes `media/<id>.post.json` (plan, caption,
hashtags, youtube_title, sources). `python -m content_agent hand-over` checks both files, the studio films the script on
several computers, and `python -m content_agent finish` saves the post. It goes out by itself at the next free time in `post_hours` (config.yaml → `approval`).

To post a video made here: put its script in `ready/<slug>.json` with `ready/<slug>.post.json` beside it (topic, niche, angle,
funny, hook_pattern, hook_line, style, why, caption, hashtags, youtube_title, sources), commit both, and run
`gh workflow run create.yml -f script=ready/<slug>.json`. It's filmed as it is and posted by itself at the next free time in `post_hours`.

## Game-screen music edits (campaigns)
Set `"hud": true` for an open-world-game screen (mini-map, health, wanted stars, `objective` per scene and a
`banner` of passed / wasted / busted on the last scene). Set `"soundtrack"` to a song file or link (e.g. a
campaign's official sound) for a music-only edit: no voiceover, each scene lasts its `seconds` (cut on the beat),
`narration` is optional on-screen text, `soundtrack_start` picks where in the song to begin. These have no storyboard: use
`render` and look at the stills it saves (`media/<slug>-scenes-1.jpg`...).
