"""Video agent, frame check, and cover + caption.

For each scene: an image (Runway gen4_image, styled and kept consistent with the first scene),
animated into a 5 or 10 second clip (gen4_turbo), plus a voiceover line (text to speech).
Each clip is trimmed to its voiceover, captions are timed to each line, then everything is joined.
The frame checker looks at every scene and regenerates any with broken frames (extra fingers,
melted faces, garbled text).
"""
from __future__ import annotations

import logging
import random
import subprocess
from pathlib import Path

import requests
from pydantic import BaseModel

from . import llm
from .config import ROOT, Config
from .script import Script
from .strategy import Plan

log = logging.getLogger(__name__)

W, H = 720, 1280
VOICE = "Mark"


def _runway():
    from runwayml import RunwayML

    return RunwayML()


def _download(url: str, dest: Path) -> Path:
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return dest


def duration_of(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def _ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def style_prompt(cfg: Config, style_name: str) -> str:
    for s in cfg["video_styles"]:
        if s["name"].lower() == style_name.lower():
            return s["prompt"]
    return cfg["video_styles"][0]["prompt"]


# ---------- generation ----------

def gen_image(prompt: str, reference_url: str | None, seed: int) -> str:
    kwargs = dict(model="gen4_image", prompt_text=prompt, ratio="720:1280", seed=seed)
    if reference_url:
        kwargs["reference_images"] = [{"uri": reference_url, "tag": "look"}]
        kwargs["prompt_text"] = prompt + ". Same characters, palette and art style as @look."
    task = _runway().text_to_image.create(**kwargs).wait_for_task_output()
    return task.output[0]


def gen_clip(image_url: str, motion: str, seconds: int, seed: int) -> str:
    task = _runway().image_to_video.create(
        model="gen4_turbo", prompt_image=image_url, prompt_text=motion,
        ratio="720:1280", duration=seconds, seed=seed,
    ).wait_for_task_output()
    return task.output[0]


def gen_voice(text: str) -> str:
    task = _runway().text_to_speech.create(
        model="eleven_multilingual_v2", prompt_text=text,
        voice={"type": "runway-preset", "preset_id": VOICE},
    ).wait_for_task_output()
    return task.output[0]


# ---------- captions ----------

def _ass_time(t: float) -> str:
    h, rem = divmod(max(t, 0), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def caption_events(text: str, start: float, end: float, words_per_chunk: int = 3) -> list[tuple[float, float, str]]:
    """Split a line into short chunks, timed in proportion to their length."""
    words = text.split()
    chunks = [" ".join(words[i:i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]
    if not chunks:
        return []
    total = sum(len(c) + 1 for c in chunks)
    events, t = [], start
    for c in chunks:
        d = (end - start) * (len(c) + 1) / total
        events.append((t, t + d, c))
        t += d
    return events


def _ass_text(t: str) -> str:
    return t.replace("{", "(").replace("}", ")").replace("\n", " ").replace("\\", "/")


def write_ass(scenes: list[dict], path: Path) -> None:
    """scenes: [{start, end, narration, on_screen_text}]"""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,DejaVu Sans,58,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,1,0,0,0,100,100,0,0,1,5,2,2,40,40,330,1
Style: Top,DejaVu Sans,54,&H0000E5FF,&H00FFFFFF,&H00000000,&H64000000,1,0,0,0,100,100,0,0,1,5,2,8,40,40,170,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for sc in scenes:
        for s, e, txt in caption_events(sc["narration"], sc["start"], sc["end"]):
            lines.append(f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},Cap,,0,0,0,,{_ass_text(txt.upper())}")
        if sc.get("on_screen_text"):
            lines.append(f"Dialogue: 0,{_ass_time(sc['start'])},{_ass_time(sc['end'])},Top,,0,0,0,,{_ass_text(sc['on_screen_text'])}")
    path.write_text(header + "\n".join(lines) + "\n")


# ---------- assembly ----------

def make_scene(i: int, scene, style: str, ref_url: str | None, work: Path, seed: int) -> dict:
    voice = _download(gen_voice(scene.narration), work / f"voice{i}.mp3")
    seconds = duration_of(voice) + 0.25
    clip_len = 5 if seconds <= 5 else 10
    image_url = gen_image(f"{scene.visual}. {style}. Vertical 9:16, no text, no logos.", ref_url, seed)
    clip = _download(gen_clip(image_url, scene.visual, clip_len, seed), work / f"clip{i}.mp4")
    seg = work / f"seg{i}.mp4"
    # Trim (or freeze the last frame) to the voiceover length.
    _ff("-i", str(clip), "-i", str(voice),
        "-filter_complex",
        f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,fps=30,"
        f"tpad=stop_mode=clone:stop_duration=10[v];[1:a]apad[a]",
        "-map", "[v]", "-map", "[a]", "-t", f"{seconds:.2f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100", "-ac", "2", str(seg))
    return {"index": i, "image_url": image_url, "segment": str(seg), "seconds": seconds,
            "narration": scene.narration, "on_screen_text": scene.on_screen_text, "seed": seed}


def assemble(parts: list[dict], work: Path, out: Path) -> list[dict]:
    t, timeline = 0.0, []
    for p in parts:
        timeline.append({**p, "start": t, "end": t + p["seconds"]})
        t += p["seconds"]
    concat = work / "concat.txt"
    concat.write_text("".join(f"file '{p['segment']}'\n" for p in timeline))
    joined = work / "joined.mp4"
    _ff("-f", "concat", "-safe", "0", "-i", str(concat), "-c", "copy", str(joined))

    ass = work / "captions.ass"
    write_ass(timeline, ass)
    music = sorted((ROOT / "assets" / "music").glob("*.mp3"))
    if music:
        track = random.choice(music)
        _ff("-i", str(joined), "-stream_loop", "-1", "-i", str(track),
            "-filter_complex", f"[0:v]ass={ass}[v];[1:a]volume=0.12[m];[0:a][m]amix=inputs=2:duration=first[a]",
            "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-movflags", "+faststart", str(out))
    else:
        _ff("-i", str(joined), "-vf", f"ass={ass}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart", str(out))
    return timeline


# ---------- frame check ----------

class SceneVerdict(BaseModel):
    scene: int
    broken: bool
    problem: str


class FrameReport(BaseModel):
    scenes: list[SceneVerdict]


def sample_frames(video: Path, timeline: list[dict], work: Path) -> list[tuple[int, Path]]:
    frames = []
    for sc in timeline:
        for k, frac in enumerate((0.2, 0.5, 0.85)):
            t = sc["start"] + (sc["end"] - sc["start"]) * frac
            f = work / f"check_{sc['index']}_{k}.jpg"
            _ff("-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1", "-vf", "scale=360:-1", str(f))
            frames.append((sc["index"], f))
    return frames


def frame_check(video: Path, timeline: list[dict], work: Path, cfg: Config) -> list[int]:
    """Returns indices of scenes with broken frames."""
    content: list = []
    for idx, f in sample_frames(video, timeline, work):
        content += [{"type": "text", "text": f"Scene {idx}:"}, llm.image_block(f)]
    content.append({"type": "text", "text": (
        "These frames are from an AI-generated video. For each scene, is anything visibly broken? "
        "Look for: extra or missing fingers, warped hands, melted or duplicated faces, limbs merging "
        "into objects, garbled fake text in the image, sudden morphing. Ignore the burned-in captions "
        "(white text at the bottom, yellow text at the top); those are intended. Only flag clear defects.")})
    report = llm.ask(FrameReport, "You are a meticulous video QA reviewer.", content,
                     model=cfg.model, effort="medium", max_tokens=6000)
    broken = [v.scene for v in report.scenes if v.broken]
    for v in report.scenes:
        if v.broken:
            log.info("Frame check: scene %d broken: %s", v.scene, v.problem)
    return broken


# ---------- cover + caption ----------

class Packaging(BaseModel):
    cover_scene: int  # scene whose frame makes the best cover
    caption: str  # post caption, 1-3 short lines, ends with the CTA
    hashtags: list[str]  # 3-6, without '#'
    youtube_title: str  # under 90 characters


def package(script: Script, timeline: list[dict], video: Path, work: Path, cfg: Config) -> dict:
    content: list = []
    for sc in timeline:
        f = work / f"cover_{sc['index']}.jpg"
        t = sc["start"] + (sc["end"] - sc["start"]) * 0.5
        _ff("-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1", "-vf", "scale=360:-1", str(f))
        content += [{"type": "text", "text": f"Scene {sc['index']}:"}, llm.image_block(f)]
    keyword = cfg["replies"]["keyword"]
    guide = bool(cfg["replies"].get("guide_url"))
    content.append({"type": "text", "text": (
        f"Video title: {script.title}\nNarration:\n" + "\n".join(s.narration for s in script.scenes) +
        "\n\nPick the frame that makes the most clickable cover (clear subject, emotion, readable at small size). "
        "Write the caption" + (f" ending with: Comment \"{keyword}\" and I'll DM you the guide." if guide else ".") +
        " No hashtag spam, no emojis overload.")})
    p = llm.ask(Packaging, "You package short videos for Instagram, TikTok and YouTube Shorts.", content,
                model=cfg.model, effort="medium", max_tokens=4000)
    sc = next((s for s in timeline if s["index"] == p.cover_scene), timeline[0])
    cover_ms = int((sc["start"] + (sc["end"] - sc["start"]) * 0.5) * 1000)
    tags = " ".join("#" + h.lstrip("#") for h in p.hashtags)
    return {"caption": f"{p.caption}\n\n{tags}", "youtube_title": p.youtube_title, "cover_ms": cover_ms}


# ---------- the whole video step ----------

def make_video(plan: Plan, script: Script, cfg: Config, work: Path, out: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    style = style_prompt(cfg, plan.style)
    parts: list[dict] = []
    ref_url = None
    for i, scene in enumerate(script.scenes):
        part = make_scene(i, scene, style, ref_url, work, seed=random.randint(1, 2**31 - 1))
        ref_url = ref_url or part["image_url"]  # keep later scenes consistent with the first
        parts.append(part)
        log.info("Scene %d/%d done (%.1fs)", i + 1, len(script.scenes), part["seconds"])

    timeline = assemble(parts, work, out)
    broken = frame_check(out, timeline, work, cfg)
    if broken:
        for i in broken:
            if 0 <= i < len(parts):
                parts[i] = make_scene(i, script.scenes[i], style, ref_url, work, seed=random.randint(1, 2**31 - 1))
        timeline = assemble(parts, work, out)
        still_broken = frame_check(out, timeline, work, cfg)
    else:
        still_broken = []

    packaging = package(script, timeline, out, work, cfg)
    return {
        "seconds": round(timeline[-1]["end"], 1),
        "regenerated_scenes": broken,
        "frame_issues_remaining": still_broken,
        **packaging,
    }
