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
Only report what you really see or hear. Under 250 words, plain text, no transcript:
WHAT HAPPENS: two sentences.
FIRST SECOND: what's on screen and what's heard.
HOW IT BUILDS: what changes or grows, with times.
LOOK AND SOUND: how long shots last, text on screen, voices, music, effects.
ENDING: the last picture and why it lands.
WHY IT WORKS: the one thing that makes people watch or send it.
FOR US: two concrete ideas for our own characters (boss, help desk guy, customer, little robot, mom and kid)."""


def links(text: str) -> list[str]:
    """Only TikTok and Instagram links; anything else is left out."""
    out = []
    for url in re.findall(r"https://[^\s,<>\"']+", text):
        host = urlsplit(url).hostname or ""
        if any(host == s or host.endswith("." + s) for s in SITES):
            out.append(url)
    return list(dict.fromkeys(out))


def fetch(url: str, folder: Path) -> Path:
    r = subprocess.run(["yt-dlp", "--ignore-config", "--no-playlist", "--no-progress", "--max-filesize", "200M", "-S", "res:720,ext:mp4", "--merge-output-format", "mp4",
                        "-o", str(folder / "video.%(ext)s"), "--", url], capture_output=True, text=True, timeout=180)
    got = [p for p in folder.glob("video.*") if p.stat().st_size > 10_000]
    if r.returncode or not got:
        raise RuntimeError((r.stderr.strip().splitlines() or ["nothing to download"])[-1][:300])
    small = folder / "small.mp4"  # Gemini takes 19 MB
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-t", "180", "-i", str(got[0]), "-vf", "scale=540:-2,fps=24", "-c:v", "libx264", "-crf", "28",
                    "-c:a", "aac", "-b:a", "96k", str(small)], check=True, timeout=300)
    return small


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
                video = fetch(url, Path(d))
                print(f"(opened, {video.stat().st_size / 1e6:.1f} MB)\n", flush=True)
                text, model = gemini.ask(video, ASK, names, time.time() + 420)
                print(f"{text.strip()}\n\n_{model}_", flush=True)
            except Exception as e:  # the others still get their turn
                failed += 1
                print(f"Couldn't watch it: {type(e).__name__}: {str(e)[:300]}", flush=True)
    return 1 if failed == len(todo[:10]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
