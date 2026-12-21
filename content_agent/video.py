"""Video agent: turns a script into a finished reel, with no paid video generation.

1. Voiceover for each scene with the free local voice (tts.py).
2. Word timings, so captions highlight each word as it's spoken.
3. Each scene becomes an animated page (scenes.py) recorded frame by frame (render.py).
4. Voice + optional music from assets/music/<mood>/ are mixed in.
5. Cover frame + caption + hashtags.
"""
from __future__ import annotations

import json
import logging
import random
import subprocess
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from . import llm, render, scenes, tts
from .config import ROOT, Config
from .script import Script
from .strategy import Plan

log = logging.getLogger(__name__)

SCENE_PAD = 0.35  # silence after each line
END_PAD = 0.8  # extra hold on the last scene


def _ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def duration_of(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def theme_for(cfg: Config, name: str) -> dict:
    for t in cfg["themes"]:
        if t["name"].lower() == (name or "").lower():
            return t
    return cfg["themes"][0]


def pick_music(mood: str) -> Path | None:
    base = ROOT / "assets" / "music"
    tracks = sorted((base / mood).glob("*.mp3")) if mood else []
    tracks = tracks or sorted(base.rglob("*.mp3"))
    return random.choice(tracks) if tracks else None


def build(script: Script, theme: dict, cfg: Config, work: Path, out: Path) -> list[dict]:
    """Make the video file. Returns the timeline: [{index, start, end, words}]."""
    import soundfile as sf

    work.mkdir(parents=True, exist_ok=True)
    voice = tts.preset(cfg, script.voice)
    log.info("Voice: %s", voice["name"])
    audio_parts, pages, timeline, t = [], [], [], 0.0
    n = len(script.scenes)
    for i, scene in enumerate(script.scenes):
        who = scene.speaker if scene.speaker != "narrator" else ""
        line_voice = tts.preset(cfg, (cfg.get("cast") or {}).get(who)) if who else voice
        samples = tts.say(scene.narration, line_voice, work / "tts")
        spoken = len(samples) / tts.SAMPLE_RATE
        seconds = spoken + SCENE_PAD + (END_PAD if i == n - 1 else 0)
        words = tts.word_times(scene.narration, spoken)
        pad = np.zeros(int(round(seconds * tts.SAMPLE_RATE)) - len(samples), dtype=np.float32)
        audio_parts.append(np.concatenate([samples, pad]))
        pages.append((scenes.scene_html(scene.visual, theme, words, seconds, i, n, t, script.timer, script.captions,
                                       scene.speaker, script.series, script.chapters, scene.chapter), seconds))
        timeline.append({"index": i, "start": t, "end": t + seconds, "words": words})
        t += seconds
    (work / "timeline.json").write_text(json.dumps(timeline))
    voice_wav = work / "voice.wav"
    sf.write(voice_wav, np.concatenate(audio_parts), tts.SAMPLE_RATE)

    silent = work / "silent.mp4"
    render.render(pages, silent, int(cfg.get("fps", render.FPS)))

    track = pick_music(script.music_mood)
    if track:
        _ff("-i", str(silent), "-i", str(voice_wav), "-stream_loop", "-1", "-i", str(track),
            "-filter_complex", "[1:a]loudnorm=I=-15:TP=-1.5:LRA=11[v];[2:a]volume=0.10[m];[v][m]amix=inputs=2:duration=first:normalize=0[a]",
            "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest",
            "-movflags", "+faststart", str(out))
    else:
        _ff("-i", str(silent), "-i", str(voice_wav), "-map", "0:v", "-map", "1:a", "-af", "loudnorm=I=-15:TP=-1.5:LRA=11", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out))
    return timeline


class Packaging(BaseModel):
    caption: str  # post caption, 1-3 short lines, ends with the CTA
    hashtags: list[str]  # 3-6, without '#'
    youtube_title: str  # under 90 characters


def package(script: Script, cfg: Config) -> dict:
    keyword = cfg["replies"]["keyword"]
    guide = bool(cfg["replies"].get("guide_url"))
    narration = "\n".join(s.narration for s in script.scenes)
    p = llm.ask(
        Packaging, "You package short videos for Instagram, TikTok and YouTube Shorts.",
        f"Title: {script.title}\nNarration:\n{narration}\n\nWrite the caption"
        + (f", ending with: Comment \"{keyword}\" and I'll DM you the guide." if guide else ".")
        + " No hashtag spam, at most 2 emojis.",
        model=cfg.model, effort="low", max_tokens=3000,
    )
    tags = " ".join("#" + h.lstrip("#") for h in p.hashtags)
    return {"caption": f"{p.caption}\n\n{tags}", "youtube_title": p.youtube_title}


def cover_ms(timeline: list[dict]) -> int:
    """The cover frame: the hook scene, once its words are in."""
    first = timeline[0]
    return int(min(first["end"] - 0.1, first["start"] + 1.4) * 1000)


def make_video(plan: Plan, script: Script, cfg: Config, work: Path, out: Path) -> dict:
    theme = theme_for(cfg, plan.style)
    timeline = build(script, theme, cfg, work, out)
    return {"seconds": round(duration_of(out), 1), "theme": theme["name"], "cover_ms": cover_ms(timeline), **package(script, cfg)}
