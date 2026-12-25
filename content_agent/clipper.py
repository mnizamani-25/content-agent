"""Clipper: turns a long video (a stream VOD, a podcast, a campaign's source file) into vertical Shorts.

Only clip content you have permission to use: a clipping campaign's source files, a streamer who allows
clipping, or your own footage. Unedited reposts also earn nothing on YouTube (reused content), so every
clip gets a hook title, word-by-word captions and a vertical edit.

1. prep:   download (yt-dlp), transcribe with word timings (faster-whisper, free, CPU), find loud moments,
           grab a few frames, and write media/clips/brief.md.
2. (Claude, on the subscription, reads the brief and frames and writes media/clips/plan.json.)
3. render: cut each clip, reframe to 1080x1920 (fit / center / stack facecam over gameplay), burn captions.
"""
from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from . import skills
from .config import ROOT, Config

log = logging.getLogger(__name__)

WORK = ROOT / "media" / "clips"
FONTS = ROOT / "assets" / "fonts"


class Clip(BaseModel):
    start: float  # seconds into the source
    end: float  # 15-60 s after start; end on the payoff
    title: str  # hook text on screen for the first 3 seconds, max 8 words
    caption: str  # post caption (1-2 lines) including the credit the campaign asks for
    hashtags: list[str] = Field(default_factory=list)  # 3-5, no '#'
    layout: Literal["fit", "center", "stack"] = "fit"  # fit: whole frame on a blurred background;
    # center: crop the middle (good for a person talking); stack: facecam on top, gameplay below
    focus_x: float = 0.5  # center/stack: horizontal center of the crop, 0 = left edge, 1 = right edge
    cam: list[float] = Field(default_factory=list)  # stack: facecam box [x, y, w, h] as fractions of the frame
    why: str = ""  # why this moment will hold attention


class ClipPlan(BaseModel):
    source_title: str = ""
    credit: str = ""  # e.g. "@streamer on Twitch"
    clips: list[Clip]


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def _probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    num, den = (s.get("r_frame_rate") or "30/1").split("/")
    return {"w": int(s["width"]), "h": int(s["height"]), "fps": float(num) / float(den or 1),
            "duration": float(d["format"]["duration"])}


def fetch(url: str, work: Path, start: str = "", end: str = "") -> tuple[Path, dict]:
    """Download with yt-dlp (Twitch/Kick VODs and clips, Google Drive and Dropbox links, direct files...)."""
    work.mkdir(parents=True, exist_ok=True)
    if Path(url).exists():
        return Path(url), {"title": Path(url).stem}
    cmd = ["yt-dlp", "-f", "bv*[height<=1080]+ba/b[height<=1080]/b", "--merge-output-format", "mp4",
           "-o", str(work / "source.%(ext)s"), "--write-info-json", "--no-playlist", "--no-progress"]
    if start or end:
        cmd += ["--download-sections", f"*{start or '0'}-{end or 'inf'}", "--force-keyframes-at-cuts"]
    _run(cmd + [url])
    src = next(p for p in work.glob("source.*") if p.suffix in (".mp4", ".mkv", ".webm"))
    info = {}
    if (work / "source.info.json").exists():
        raw = json.loads((work / "source.info.json").read_text())
        info = {k: raw.get(k) for k in ("title", "uploader", "channel", "webpage_url", "duration", "upload_date")}
    return src, info


def transcribe(src: Path, work: Path, model: str = "base.en") -> list[dict]:
    """Words with times: [{"w", "s", "e"}]. faster-whisper runs free on the CPU."""
    from faster_whisper import WhisperModel

    audio = work / "audio.wav"
    _run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(audio)])
    m = WhisperModel(model, device="cpu", compute_type="int8")
    segments, _ = m.transcribe(str(audio), word_timestamps=True, vad_filter=True, beam_size=1)
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append({"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2)})
    return words


def loud_moments(work: Path, top: int = 15) -> list[dict]:
    """Seconds where the audio jumps well above normal: yelling, laughing, hype."""
    import soundfile as sf

    x, sr = sf.read(work / "audio.wav")
    n = len(x) // sr
    if n < 5:
        return []
    rms = np.array([np.sqrt(np.mean(x[i * sr:(i + 1) * sr] ** 2)) + 1e-9 for i in range(n)])
    db = 20 * np.log10(rms)
    base = np.median(db)
    order = np.argsort(-db)
    picked: list[int] = []
    for i in order:
        if db[i] - base < 6:
            break
        if all(abs(i - j) > 20 for j in picked):
            picked.append(int(i))
        if len(picked) >= top:
            break
    return [{"t": i, "db_above_normal": round(float(db[i] - base), 1)} for i in sorted(picked)]


def _ts(s: float) -> str:
    s = max(0.0, s)
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:05.2f}"


def transcript_lines(words: list[dict], gap: float = 0.8, max_words: int = 18) -> list[str]:
    lines, cur = [], []
    for w in words:
        if cur and (w["s"] - cur[-1]["e"] > gap or len(cur) >= max_words):
            lines.append(f"[{cur[0]['s']:.1f}] " + " ".join(x["w"] for x in cur))
            cur = []
        cur.append(w)
    if cur:
        lines.append(f"[{cur[0]['s']:.1f}] " + " ".join(x["w"] for x in cur))
    return lines


def prep(cfg: Config, url: str, count: int, rules: str, start: str = "", end: str = "") -> Path:
    work = WORK
    work.mkdir(parents=True, exist_ok=True)
    src, info = fetch(url, work, start, end)
    meta = _probe(src)
    log.info("Source: %s (%dx%d, %.0f s)", src.name, meta["w"], meta["h"], meta["duration"])
    words = transcribe(src, work, cfg.get("clip_whisper_model", "base.en"))
    (work / "words.json").write_text(json.dumps(words))
    loud = loud_moments(work)
    for k, frac in enumerate((0.1, 0.35, 0.6, 0.85), 1):
        _run(["ffmpeg", "-v", "error", "-y", "-ss", str(meta["duration"] * frac), "-i", str(src), "-frames:v", "1",
              "-vf", "scale=960:-2", str(work / f"frame-{k}.jpg")])
    (work / "source.json").write_text(json.dumps({"path": str(src), **meta, **info}))
    lines = transcript_lines(words)
    brief = f"""# Clip brief

Source: {info.get('title', src.name)} by {info.get('uploader') or info.get('channel') or 'unknown'}
URL: {info.get('webpage_url') or url}
Size: {meta['w']}x{meta['h']}, {meta['duration']:.0f} seconds. Frames to look at: media/clips/frame-1.jpg ... frame-4.jpg

Make {count} clips.

## Campaign / permission rules (follow exactly)
{rules or '(none given: credit the creator in every caption)'}

## What makes a clip work (from the most-viewed Shorts)
- The first second already has something happening: start on a reaction, a wild line or the moment the
  situation turns. Never start on "so", "um" or a setup nobody understands yet.
- One moment, one payoff. 15-45 seconds is the sweet spot; end right on the punchline or reaction, not after.
- The title on screen is a hook in 3-8 words that makes people stay ("He did NOT expect this 💀",
  "Chat broke him"), not a summary. No clickbait the clip doesn't pay off.
- Prefer moments with big reactions (the loud moments below), funny exchanges, hot takes, fails, wins.
- Skip anything hateful, sexual, about minors, private info, or that the rules forbid.
- Gameplay streams (GTA 6 etc.): the best clips are the streamer's reaction to chaos (police chases, physics
  fails, crashes, wild NPCs, chat trolling them). Avoid long story cutscenes and ending spoilers, which campaigns
  and Rockstar both dislike; a clip is the streamer's moment, not a replay of the game's story.
{skills.section("clips", "packaging")}
## Loud moments (seconds where the audio jumps: yelling, laughing, hype)
{json.dumps(loud)}

## Transcript ([start seconds] words)
""" + "\n".join(lines)
    (work / "brief.md").write_text(brief)
    log.info("Wrote %s (%d words, %d loud moments)", work / "brief.md", len(words), len(loud))
    return work / "brief.md"


# ---------- rendering ----------

def _ass_color(hex_rgb: str) -> str:
    h = hex_rgb.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def captions_ass(words: list[dict], clip: Clip, out: Path, accent: str = "#FFD23F", per: int = 2) -> Path:
    """Word-by-word captions (current word highlighted) + the hook title for the first 3 seconds."""
    hi = _ass_color(accent)
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Anton,104,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,0,0,0,0,100,100,1,0,1,7,3,2,60,60,560,1
Style: Title,Anton,84,&H00FFFFFF,&H00FFFFFF,&H00000000,&HC8000000,0,0,0,0,100,100,1,0,3,18,0,8,70,70,210,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ws = [w for w in words if w["e"] > clip.start and w["s"] < clip.end]
    ev = []
    for k in range(0, len(ws), per):
        chunk = ws[k:k + per]
        for j, w in enumerate(chunk):
            s = max(0.0, w["s"] - clip.start)
            e = (chunk[j + 1]["s"] if j + 1 < len(chunk) else (ws[k + per]["s"] if k + per < len(ws) else w["e"] + 0.3)) - clip.start
            e = min(e, w["e"] - clip.start + 0.6, clip.end - clip.start)
            if e <= s:
                continue
            text = " ".join((f"{{\\c{hi}}}{x['w'].upper()}{{\\c&H00FFFFFF&}}" if x is w else x["w"].upper()) for x in chunk)
            ev.append(f"Dialogue: 0,{_ts(s)},{_ts(e)},Cap,,0,0,0,,{text}")
    title = clip.title.replace("\n", " ").replace("{", "(").replace("}", ")")
    ev.append(f"Dialogue: 1,{_ts(0)},{_ts(min(3.2, clip.end - clip.start))},Title,,0,0,0,,{{\\fad(0,250)}}{title}")
    out.write_text(head + "\n".join(ev) + "\n")
    return out


def _layout_filter(clip: Clip, w: int, h: int) -> str:
    if clip.layout == "center":
        sw = round(w * 1920 / h)
        x = int(min(max(clip.focus_x * sw - 540, 0), max(sw - 1080, 0)))
        return f"[0:v]scale={sw}:1920,crop=1080:1920:{x}:0,setsar=1[v0]"
    if clip.layout == "stack" and len(clip.cam) == 4:
        cx, cy, cw, ch = (max(0.0, min(1.0, v)) for v in clip.cam)
        # facecam: crop to 1080:640 shape around the box
        bw, bh = cw * w, ch * h
        if bw / max(bh, 1) > 1080 / 640:
            bh = bw * 640 / 1080
        else:
            bw = bh * 1080 / 640
        bx = min(max(cx * w + cw * w / 2 - bw / 2, 0), w - min(bw, w))
        by = min(max(cy * h + ch * h / 2 - bh / 2, 0), h - min(bh, h))
        bw, bh = min(bw, w), min(bh, h)
        gw = round(w * 1280 / h)
        gx = int(min(max(clip.focus_x * gw - 540, 0), max(gw - 1080, 0)))
        return (f"[0:v]split[a][b];[a]crop={int(bw)}:{int(bh)}:{int(bx)}:{int(by)},scale=1080:640,setsar=1[top];"
                f"[b]scale={gw}:1280,crop=1080:1280:{gx}:0,setsar=1[bot];[top][bot]vstack[v0]")
    return ("[0:v]split[a][b];[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
            "boxblur=24:2,eq=brightness=-0.12[bg];[b]scale=1080:-2,setsar=1[fg];[bg][fg]overlay=0:(H-h)/2[v0]")


def render_clip(src: Path, meta: dict, words: list[dict], clip: Clip, out: Path, accent: str = "#FFD23F") -> Path:
    ass = captions_ass(words, clip, out.with_suffix(".ass"), accent)
    fps = min(60, round(meta.get("fps") or 30))
    graph = _layout_filter(clip, meta["w"], meta["h"]) + \
        f";[v0]subtitles={ass.as_posix()}:fontsdir={FONTS.as_posix()},fps={fps}[v]"
    _run(["ffmpeg", "-v", "error", "-y", "-ss", f"{clip.start:.2f}", "-to", f"{clip.end:.2f}", "-i", str(src),
          "-filter_complex", graph, "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast",
          "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-af", "loudnorm=I=-14:TP=-1.5",
          "-movflags", "+faststart", str(out)])
    return out


def render(cfg: Config) -> list[dict]:
    work = WORK
    plan = ClipPlan.model_validate_json((work / "plan.json").read_text())
    meta = json.loads((work / "source.json").read_text())
    words = json.loads((work / "words.json").read_text())
    src = Path(meta["path"])
    out = []
    for k, clip in enumerate(plan.clips, 1):
        clip.end = min(clip.end, meta["duration"])
        if clip.end - clip.start < 3:
            log.warning("Skipping clip %d: too short", k)
            continue
        path = work / f"clip-{k:02d}.mp4"
        render_clip(src, meta, words, clip, path, cfg.get("clip_accent", "#FFD23F"))
        tags = " ".join("#" + t.lstrip("#") for t in clip.hashtags)
        out.append({"file": path.name, "title": clip.title, "caption": f"{clip.caption}\n\n{tags}".strip(),
                    "start": clip.start, "end": clip.end, "why": clip.why})
        log.info("Clip %d: %s (%.0f-%.0f s)", k, clip.title, clip.start, clip.end)
    (work / "clips.json").write_text(json.dumps({"source": meta.get("title"), "credit": plan.credit, "clips": out}, indent=1))
    return out


def send(out: list[dict]) -> None:
    from . import approval
    from .config import feature_ready

    if not feature_ready("telegram"):
        return
    for c in out:
        approval.send_video(WORK / c["file"], f"✂️ CLIP: {c['title']}\n\n{c['caption']}\n\n({c['start']:.0f}-{c['end']:.0f} s) {c['why']}"[:1000])


# ---------- automatic runs ----------
# data/clip_sources.yaml lists the channels you're allowed to clip. Each night the Clip workflow takes the newest
# video from a source that hasn't been clipped yet, picks its busiest stretch, and makes clips from it.

SOURCES = ROOT / "data" / "clip_sources.yaml"
DONE = ROOT / "data" / "clips_done.json"


def sources(today: str | None = None) -> list[dict]:
    """Sources with permission written down and not past their end date, least recently clipped first."""
    import datetime as dt
    import yaml

    if not SOURCES.exists():
        return []
    today = today or dt.date.today().isoformat()
    raw = yaml.safe_load(SOURCES.read_text()) or {}
    live = [s for s in raw.get("sources") or [] if s.get("url") and s.get("permission")
            and not (s.get("expires") and str(s["expires"]) < today)]
    last = {}
    for info in done().values():
        last[info.get("source")] = max(last.get(info.get("source"), ""), info.get("at", ""))
    return sorted(live, key=lambda s: last.get(s.get("name", s["url"]), ""))


def done() -> dict:
    return json.loads(DONE.read_text()) if DONE.exists() else {}


def mark_done(video_url: str, info: dict) -> None:
    import datetime as dt

    d = done()
    d[video_url] = {**info, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes")}
    DONE.write_text(json.dumps(d, indent=1))


def newest_videos(channel_url: str, n: int = 5) -> list[dict]:
    """The channel's latest uploads/VODs, newest first, without downloading anything."""
    out = subprocess.run(["yt-dlp", "--flat-playlist", "-J", "--playlist-end", str(n), channel_url],
                         capture_output=True, text=True, timeout=180)
    if out.returncode != 0:
        log.warning("Couldn't list %s: %s", channel_url, out.stderr.strip()[-300:])
        return []
    data = json.loads(out.stdout)
    entries = data.get("entries") or [data]
    vids = []
    for e in entries:
        url = e.get("url") or e.get("webpage_url")
        if url and not url.startswith("http"):
            url = e.get("webpage_url") or url
        if url:
            vids.append({"url": url, "title": e.get("title"), "duration": e.get("duration"),
                         "timestamp": e.get("timestamp") or e.get("release_timestamp")})
    return vids


def busiest_window(url: str, work: Path, minutes: int) -> tuple[str, str]:
    """For a long VOD: download only the audio, then find the stretch with the most loud moments."""
    work.mkdir(parents=True, exist_ok=True)
    for p in work.glob("scan.*"):
        p.unlink()
    _run(["yt-dlp", "-f", "ba/b", "-x", "--audio-format", "wav", "--postprocessor-args", "ffmpeg:-ac 1 -ar 8000",
          "-o", str(work / "scan.%(ext)s"), "--no-playlist", "--no-progress", url])
    import soundfile as sf

    x, sr = sf.read(work / "scan.wav")
    secs = len(x) // sr
    win = minutes * 60
    if secs <= win:
        return "", ""
    rms = np.sqrt(np.mean(x[: secs * sr].reshape(secs, sr) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    loud = (db - np.median(db) > 6).astype(float)
    talk = (db - np.median(db) > -3).astype(float)  # skip stretches of silence / AFK
    score = np.convolve(loud * 3 + talk, np.ones(win), "valid")
    start = int(np.argmax(score))
    (work / "scan.wav").unlink()
    fmt = lambda s: f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return fmt(start), fmt(start + win)


def next_job(max_minutes: int = 40) -> dict | None:
    """The next thing to clip: the newest not-yet-clipped video from the sources list."""
    seen = done()
    for s in sources():
        for v in newest_videos(s["url"]):
            if v["url"] in seen:
                continue
            if (v.get("duration") or 0) and v["duration"] < 60:
                continue
            age_h = s.get("max_age_hours", 72)
            if v.get("timestamp") and time.time() - v["timestamp"] > age_h * 3600:
                continue  # old streams: clips from them are rarely accepted and the moment has passed
            start, end = "", ""
            if not v.get("duration") or v["duration"] > max_minutes * 60:
                start, end = busiest_window(v["url"], WORK, s.get("window_minutes", max_minutes))
            rules = "\n".join(x for x in [f"Permission: {s['permission']}", s.get("rules", ""),
                                            f"Credit line to put in every caption: {s['credit']}" if s.get("credit") else ""] if x)
            return {"source": s.get("name", s["url"]), "url": v["url"], "title": v.get("title"),
                    "count": s.get("count", 3), "rules": rules, "start": start, "end": end}
    return None


def auto_prep(cfg: Config) -> bool:
    job = next_job(cfg.get("clip_window_minutes", 40))
    if not job:
        log.info("Nothing new to clip (add channels you may clip to data/clip_sources.yaml).")
        return False
    log.info("Clipping %s from %s (%s-%s)", job["title"], job["source"], job["start"] or "start", job["end"] or "end")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "job.json").write_text(json.dumps(job, indent=1))
    prep(cfg, job["url"], job["count"], job["rules"], job["start"], job["end"])
    return True


def finish_auto() -> None:
    """After the clips are sent: remember this video so it isn't clipped again."""
    job_file = WORK / "job.json"
    if not job_file.exists():
        return
    job = json.loads(job_file.read_text())
    clips = json.loads((WORK / "clips.json").read_text())["clips"] if (WORK / "clips.json").exists() else []
    mark_done(job["url"], {"source": job["source"], "title": job.get("title"), "clips": len(clips),
                           "titles": [c["title"] for c in clips]})
