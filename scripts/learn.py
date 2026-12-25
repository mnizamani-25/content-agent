"""Learn a skill from YouTube videos: Gemini (free) watches each one and writes data/skills/<name>.md.

The daily brief puts every file in data/skills/ in front of the video agents, so what they learn here
shapes every video after it. Usage: python scripts/learn.py --name hooks URL [URL ...]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from content_agent.config import load_config, secret  # noqa: E402

SKILLS = ROOT / "data" / "skills"

PROMPT = """You are teaching a set of AI agents that make short vertical videos (YouTube Shorts / Reels) for a
faceless channel. The videos are animated HTML/CSS and three.js scenes with captions, a free local voice,
sound effects and music; topics are AI, tech, business, money and comedy skits.

Watch this video closely: frames and speech together, as one timeline. Extract every technique it teaches
or shows that would make our videos better (hooks, scripting, pacing, editing, captions, visuals, sound,
retention, titles, posting, replies, analytics). Skip anything about the creator's own product or course,
and anything our setup can't do (filming a face, paid tools) unless there's a version we can do.

Answer in Markdown, nothing else:
# <short skill name>
Source: <video title> (<channel>)
## What it teaches (one paragraph)
## Rules to follow
Numbered, specific, imperative rules an agent can apply to a script or edit. Give numbers when the video
does (seconds, words per caption, cuts per second). Cite the timestamp [m:ss] each rule comes from.
## Examples from the video
Short quotes or descriptions, with timestamps.
## How to use it on our channel
3-6 bullets that map the rules onto our scene layouts, captions, voice and sounds.
Mark anything you inferred rather than saw or heard as (inferred)."""


def watch(url: str, model: str) -> str:
    """Gemini is often busy (429/500/503): retry with backoff, then try backup models."""
    import time
    last = None
    for m in dict.fromkeys([model, "gemini-2.5-flash", "gemini-flash-lite-latest"]):
        for wait in (0, 20, 60, 120):
            time.sleep(wait)
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                    headers={"x-goog-api-key": secret("GEMINI_API_KEY")},
                    json={"contents": [{"parts": [{"file_data": {"file_uri": url}}, {"text": PROMPT}]}]},
                    timeout=600,
                )
            except requests.RequestException as e:
                last = e
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"{r.status_code} from {m}"
                print(f"  Gemini busy ({last}), retrying", file=sys.stderr)
                continue
            r.raise_for_status()
            break
        else:
            continue
        break
    else:
        raise RuntimeError(f"Gemini stayed busy: {last}")
    return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"]).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="", help="file name for the skill (default: from the first title)")
    ap.add_argument("urls", nargs="+")
    a = ap.parse_args()
    if not secret("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is missing", file=sys.stderr)
        return 1
    cfg = load_config()
    urls = [u for chunk in a.urls for u in re.split(r"[\s,]+", chunk) if u.startswith("http")]
    parts, failed = [], []
    for url in urls:
        try:
            parts.append(f"<!-- {url} -->\n" + watch(url, cfg.get("gemini_model", "gemini-flash-latest")))
            print(f"learned from {url}")
        except Exception as e:
            failed.append(url)
            print(f"couldn't watch {url}: {e}", file=sys.stderr)
    if not parts:
        return 1
    first = re.search(r"^#\s+(.+)$", parts[0], re.M)
    slug = re.sub(r"[^a-z0-9]+", "-", (a.name or (first.group(1) if first else "skill")).lower()).strip("-")[:50]
    SKILLS.mkdir(parents=True, exist_ok=True)
    path = SKILLS / f"{slug}.md"
    path.write_text(f"<!-- learned {dt.date.today()} from {json.dumps(urls)} -->\n\n" + "\n\n---\n\n".join(parts) + "\n")
    print(f"saved {path.relative_to(ROOT)}" + (f" ({len(failed)} video(s) failed)" if failed else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
