"""Watch TikToks and Instagram reels someone sent us, and note why they work. Free: yt-dlp fetches the public video, Gemini watches.

    LINKS="https://www.tiktok.com/... https://www.instagram.com/reel/..." python scripts/watch_link.py > notes.md

The video itself is thrown away afterwards: only our own notes stay. No logging in: if a site only shows a video to its members, we
say so, and a screen recording of it can be sent in the chat instead."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from content_agent import gemini  # noqa: E402
from content_agent.config import load_config  # noqa: E402

SITES = ("tiktok.com", "instagram.com")
ASK = """Watch and LISTEN to this short video. We make our own funny 3D and animated Shorts and want to learn from it, never copy it.
Only report what you really see or hear. Under 350 words, plain text, no transcript:
WHAT HAPPENS: two sentences.
FIRST SECOND: what's on screen and what's heard.
HOW IT BUILDS: what changes or grows, with times.
LOOK AND SOUND: how long shots last, text on screen, voices, music, effects.
ENDING: the last picture and why it lands.
WHY IT WORKS: the one thing that makes people watch or send it.
TOOLS AND CLAIMS: every tool, website, GitHub project (owner/name), setting and number it names or shows, spelled exactly, and what
it promises. Say what sounds too good, or is an ad.
FOR US: two concrete ideas for our own characters (boss, help desk guy, customer, little robot, mom and kid)."""


ASK_SLIDES = """These are the slides of one Instagram post, in order: pictures of 4 seconds each, and maybe short videos. Read ALL the text on them carefully. We make our
own funny 3D and animated Shorts, with AI agents, and want to learn from it, never copy it. Only report what you really see.
Under 450 words, plain text:
WHAT IT IS: two sentences.
SLIDE BY SLIDE: the point of each one in your own words. Name every tool, website, repo, setting or number it mentions exactly.
CLAIMS TO CHECK: anything that sounds too good, or is an ad.
WHY IT WORKS: the one thing that makes people save or send it.
FOR US: up to three concrete things we could use or make."""


def links(text: str) -> list[str]:
    """Only TikTok and Instagram links; anything else is left out."""
    out = []
    for url in re.findall(r"https://[^\s,<>\"']+", text):
        host = urlsplit(url).hostname or ""
        if any(host == s or host.endswith("." + s) for s in SITES):
            out.append(url)
    return list(dict.fromkeys(out))


def fetch(url: str, folder: Path) -> tuple[Path, bool]:
    """The video, small enough for Gemini. A post with pictures becomes one video of all its slides in order (and True)."""
    base = ["yt-dlp", "--ignore-config", "--no-playlist", "--no-progress", "--ignore-errors"]
    r = subprocess.run([*base, "--max-filesize", "200M", "-S", "res:720,ext:mp4", "--merge-output-format", "mp4",
                        "-o", str(folder / "%(playlist_index|0)03d.%(ext)s"), "--", url], capture_output=True, text=True, timeout=240)
    said = r.stderr.strip().splitlines()
    if "No video formats" in r.stderr:  # some or all of the slides are pictures
        subprocess.run([*base, "--skip-download", "--ignore-no-formats-error", "--write-thumbnail", "--convert-thumbnails", "jpg",
                        "-o", str(folder / "%(playlist_index|0)03d.%(ext)s"), "--", url], capture_output=True, text=True, timeout=240)
    slides: dict[str, Path] = {}
    for f in sorted(folder.glob("[0-9]*.*")):
        if f.suffix == ".mp4" and f.stat().st_size > 10_000 or f.suffix == ".jpg" and f.stem not in slides:
            slides[f.stem] = f
    if not slides:
        raise RuntimeError((said or ["nothing to download"])[-1][:300])
    todo, stills = [slides[k] for k in sorted(slides)][:20], any(f.suffix == ".jpg" for f in slides.values())
    # single videos stay as they are; slides all get the same shape, so they fit behind each other
    look = "scale=1080:1350:force_original_aspect_ratio=decrease,pad=1080:1350:-1:-1,setsar=1,fps=12" if len(todo) > 1 or stills else "scale=540:-2,fps=24"
    parts = []
    for i, f in enumerate(todo):
        still = f.suffix == ".jpg"
        source = ["-loop", "1", "-t", "4", "-i", str(f)] if still else ["-t", "180" if len(todo) == 1 else "40", "-i", str(f)]
        parts.append(folder / f"part{i:03d}.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", *source, "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-map", "0:v:0",
                        "-map", "1:a" if still or not has_sound(f) else "0:a:0", "-shortest", "-vf", look, "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "96k", "-ar", "44100", "-ac", "2", str(parts[-1])], check=True, timeout=300)
    if len(parts) == 1:
        return parts[0], stills
    (folder / "list.txt").write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(folder / "list.txt"), "-c", "copy", str(folder / "all.mp4")], check=True, timeout=120)
    print(f"({len(parts)} slides, {sum(f.suffix == '.jpg' for f in todo)} of them pictures)", flush=True)
    return folder / "all.mp4", True


def has_sound(f: Path) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(f)], capture_output=True, text=True, timeout=60)
    return bool(r.stdout.strip())


def main() -> int:
    todo, failed = links(os.environ.get("LINKS", "")), 0
    if not todo:
        print("No TikTok or Instagram link found.")
        return 1
    names = gemini.models(load_config())
    for url in todo[:10]:
        print(f"\n## {url}\n", flush=True)
        with tempfile.TemporaryDirectory() as d:
            try:
                video, slides = fetch(url, Path(d))
                print(f"(opened, {video.stat().st_size / 1e6:.1f} MB)\n", flush=True)
                text, model = gemini.ask(video, ASK_SLIDES if slides else ASK, names, time.time() + 420, exact=slides, sharp=slides)
                print(f"{text.strip()}\n\n_{model}_", flush=True)
            except Exception as e:  # the others still get their turn
                failed += 1
                print(f"Couldn't watch it: {type(e).__name__}: {str(e)[:300]}", flush=True)
    return 1 if failed == len(todo[:10]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
