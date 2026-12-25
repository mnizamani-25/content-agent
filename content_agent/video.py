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

from . import llm, render, scenes, sfx, skills, tts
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
    if not script.soundtrack:
        from .studio import director
        return director.build(script, theme, cfg, work, out)
    import soundfile as sf

    work.mkdir(parents=True, exist_ok=True)
    voice = tts.preset(cfg, script.voice)
    log.info("Voice: %s", voice["name"])
    audio_parts, pages, timeline, t = [], [], [], 0.0
    cues: list[tuple[float, str]] = []
    n = len(script.scenes)
    for i, scene in enumerate(script.scenes):
        who = scene.speaker if scene.speaker != "narrator" else ""
        if script.soundtrack:  # music edit: no voice, scenes cut to the song
            seconds = scene.seconds or 2.0
            samples = np.zeros(0, dtype=np.float32)
            words = tts.word_times(scene.narration, seconds * 0.8) if scene.narration.strip() else []
        else:
            line_voice = tts.preset(cfg, (cfg.get("cast") or {}).get(who)) if who else voice
            samples = tts.say(scene.narration, line_voice, work / "tts")
            spoken = len(samples) / tts.SAMPLE_RATE
            seconds = spoken + SCENE_PAD + (END_PAD if i == n - 1 else 0)
            words = tts.word_times(scene.narration, spoken)
        pad = np.zeros(int(round(seconds * tts.SAMPLE_RATE)) - len(samples), dtype=np.float32)
        audio_parts.append(np.concatenate([samples, pad]))
        pages.append((scenes.scene_html(scene.visual, theme, words, seconds, i, n, t, script.timer, script.captions,
                                       scene.speaker, script.series, script.chapters, scene.chapter, script.hud), seconds))
        timeline.append({"index": i, "start": t, "end": t + seconds, "words": words})
        cues += sfx.cues_for_scene(scene, t, seconds, script.scenes[i - 1] if i else None)
        t += seconds
    (work / "timeline.json").write_text(json.dumps(timeline))
    voice_wav = work / "voice.wav"
    sf.write(voice_wav, np.concatenate(audio_parts), tts.SAMPLE_RATE)

    silent = work / "silent.mp4"
    render.render(pages, silent, int(cfg.get("fps", render.FPS)))

    total = t
    effects = sfx.track(cues, total, work / "sfx.wav") if cfg.get("sound_effects", True) else None
    if script.soundtrack:
        song = _soundtrack_file(script.soundtrack, work)
        inputs = ["-i", str(silent), "-ss", f"{script.soundtrack_start:.2f}", "-i", str(song)]
        graph = f"[1:a]aresample=44100,atrim=0:{total:.2f},afade=t=out:st={max(0, total - 0.6):.2f}:d=0.6,volume=0.9[m]"
        mixes = "[m]"
        if effects:
            inputs += ["-i", str(effects)]
            graph += f";[2:a]volume={cfg.get('sfx_volume', 0.7) * 0.6:.2f}[s]"
            mixes += "[s]"
        graph += f";{mixes}amix=inputs={mixes.count('[')}:duration=first:normalize=0,alimiter=limit=0.95[a]" if effects else f";{mixes}anull[a]"
        _ff(*inputs, "-filter_complex", graph, "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", str(out))
        return timeline
    track = pick_music(script.music_mood)
    if not track and cfg.get("generated_music", True):
        track = sfx.music(script.music_mood, total, work / "music.wav", seed=len(script.title))
    inputs = ["-i", str(silent), "-i", str(voice_wav)]
    idx = 1
    graph = "[1:a]loudnorm=I=-15:TP=-1.5:LRA=11,aresample=44100,asplit=2[v][key];"
    mixes = "[v]"
    if track:
        inputs += ["-stream_loop", "-1", "-i", str(track)]
        idx += 1
        # music ducks under the voice
        graph += f"[{idx}:a]aresample=44100,volume={cfg.get('music_volume', 0.3)}[m0];" \
                 "[m0][key]sidechaincompress=threshold=0.02:ratio=6:attack=10:release=300[m];"
        mixes += "[m]"
    else:
        graph += "[key]anullsink;"
    if effects:
        inputs += ["-i", str(effects)]
        idx += 1
        graph += f"[{idx}:a]volume={cfg.get('sfx_volume', 0.7)}[s];"
        mixes += "[s]"
    n_in = mixes.count("[")
    graph += f"{mixes}amix=inputs={n_in}:duration=first:normalize=0,alimiter=limit=0.95[a]" if n_in > 1 else f"{mixes}anull[a]"
    _ff(*inputs, "-filter_complex", graph, "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
        "-shortest", "-movflags", "+faststart", str(out))
    return timeline


def _soundtrack_file(src: str, work: Path) -> Path:
    """A local song file, or a link (TikTok/IG/YouTube sound or a direct file) downloaded with yt-dlp.
    Links are fetched at render time, so a campaign's song is never stored in the repo."""
    if not src.startswith("http"):
        p = Path(src)
        return p if p.is_absolute() else ROOT / p
    out = work / "soundtrack"
    got = list(work.glob("soundtrack.*"))
    if not got:
        subprocess.run(["yt-dlp", "-x", "--audio-format", "mp3", "--no-playlist", "--no-progress",
                        "-o", str(out) + ".%(ext)s", src], check=True)
        got = list(work.glob("soundtrack.*"))
    if not got:
        raise RuntimeError(f"Couldn't download the soundtrack from {src}")
    return got[0]


class Packaging(BaseModel):
    caption: str  # post caption, 1-3 short lines, ends with the CTA
    hashtags: list[str]  # 3-6, without '#'
    youtube_title: str  # under 90 characters


def package(script: Script, cfg: Config) -> dict:
    keyword = cfg["replies"]["keyword"]
    guide = bool(cfg["replies"].get("guide_url"))
    narration = "\n".join(s.narration for s in script.scenes)
    p = llm.ask(
        Packaging, "You package short videos for Instagram, TikTok and YouTube Shorts." + skills.section("packaging"),
        f"Title: {script.title}\nNarration:\n{narration}\n\nWrite the caption"
        + (f", ending with: Comment \"{keyword}\" and I'll DM you the guide." if guide else ".")
        + " No hashtag spam, at most 2 emojis.",
        model=cfg.model, effort="low", max_tokens=3000,
    )
    tags = " ".join("#" + h.lstrip("#") for h in p.hashtags)
    return {"caption": f"{p.caption}\n\n{tags}", "youtube_title": p.youtube_title}


def stills(path: Path, timeline: list[dict]) -> list[Path]:
    """Pictures with a still of every scene (number and time in the corner), 8 to a picture, so a frame check sees them all."""
    sheets = []
    for k in range(0, len(timeline), 8):
        inputs, graph = [], ""
        for i, scene in enumerate(timeline[k:k + 8]):
            at = scene["start"] + 0.6 * (scene["end"] - scene["start"])
            inputs += ["-ss", f"{at:.2f}", "-i", str(path)]
            graph += (f"[{i}:v]trim=end_frame=1,scale=390:-2,setsar=1,drawtext=fontfile={ROOT / 'assets/fonts/Anton-Regular.ttf'}:"
                      f"text='{k + i + 1}   {int(at // 60)}\\:{int(at % 60):02d}':x=8:y=6:fontsize=30:fontcolor=white:box=1:"
                      f"boxcolor=black@0.7:boxborderw=5[s{i}];")
        n = i + 1
        graph += "".join(f"[s{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0,tile=4x{(n + 3) // 4}:padding=6"
        sheets.append(path.with_name(f"{path.stem}-scenes-{k // 8 + 1}.jpg"))
        _ff(*inputs, "-filter_complex", graph, "-frames:v", "1", "-q:v", "3", str(sheets[-1]))
    return sheets


def cover_ms(timeline: list[dict]) -> int:
    """The cover frame: the hook scene, once its words are in."""
    first = timeline[0]
    return int(min(first["end"] - 0.1, first["start"] + 1.4) * 1000)


def make_video(plan: Plan, script: Script, cfg: Config, work: Path, out: Path) -> dict:
    theme = theme_for(cfg, plan.style)
    timeline = build(script, theme, cfg, work, out)
    return {"seconds": round(duration_of(out), 1), "theme": theme["name"], "cover_ms": cover_ms(timeline), **package(script, cfg)}
