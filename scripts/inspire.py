"""Study the most popular Shorts in a few styles and write a playbook (data/inspiration.md).

Run by .github/workflows/inspire.yml. Uses the YouTube Data API (YT_* secrets) to find the most-viewed
Shorts per style, and the free Gemini API (GEMINI_API_KEY) to watch the top ones. Without Gemini it still
writes the list with views, titles and links.

    python scripts/inspire.py [--watch 7] [--months 12]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from content_agent.config import feature_ready, load_config, secret  # noqa: E402
from content_agent.publishers import youtube  # noqa: E402

log = logging.getLogger("inspire")

THEMES = {
    "call_center": ["call center skit animation", "customer service funny animation", "call center funny",
                    "tech support skit", "customer support comedy animated", "help desk funny skit"],
    "cad_cutaway": ["how engine works 3d animation", "3d animation how it works", "cutaway animation machine",
                    "jet engine 3d animation", "how it works mechanical animation", "satisfying mechanism animation"],
    "comedy_3d": ["3d animation funny", "animated comedy skit", "office comedy animation", "boss vs employee animation",
                  "funny ai animation", "relatable animation funny"],
}
BLOCK = ("gun", "rifle", "pistol", "suppressor", "silencer", "ammo", "bullet", "firearm", "glock", "ar-15", "ak-47",
         "weapon", "shotgun", "sniper")

WATCH = """You are a short-form video strategist studying a viral YouTube Short for a faceless channel that makes
3D cartoon comedy skits (a young guy with round glasses, his white-haired boss, a friendly robot and a
customer with curly orange hair, in an office, call center, living room or stage) and CAD-style see-through
"how it works" machine animations with glowing energy flow. Watch the whole video and answer in JSON:
{"summary": "what happens, beat by beat, in 2-4 sentences",
 "hook": "exact first words and what is on screen in the first 2 seconds",
 "format": "skit / dialogue / POV / storytime / explainer / satisfying loop / other",
 "joke_structure": "setup -> escalation -> punchline, or how the payoff works (for non-comedy: the reveal)",
 "scene_count": 0, "length_seconds": 0,
 "visual_style": "art style, colors, how characters look and move, camera moves, how often shots change",
 "audio": "voices (how many, how they sound), music, sound effects, any trending sound",
 "captions": "on-screen text style: words per screen, size, position, colors",
 "ending": "how it ends: twist, loop back to the start, question, call to action",
 "why_it_went_viral": "1-2 sentences",
 "copy_for_us": "one concrete thing to copy, written as an instruction for our 3D characters or our cutaway style",
 "our_version": "one original video idea for our channel inspired by the FORMAT (not the content)"}"""

PLAYBOOK = """You are a short-form video strategist. Below are notes on the most-viewed YouTube Shorts in the
"{theme}" style. Our channel (funbruhhs) makes 3D cartoon comedy skits with 4 characters (a young guy with
round glasses, his white-haired boss, a friendly robot, a customer with curly orange hair; sets: office,
call center, living room, stage) and CAD see-through "how it works" machine animations with glowing energy
flow. Never weapons. Write a playbook in Markdown:
## What the winners have in common (6-10 bullets: hooks, length, pacing, joke structure, visuals, audio, captions, endings)
## Hook formulas that work (5 fill-in-the-blank templates with an example each)
## 10 original video ideas for our channel (each: title, the hook line, 3-5 beats, the punchline or reveal, which characters/set or which machine)
## Mistakes to avoid (3-5 bullets)

Notes:
{notes}"""


def gemini(parts: list[dict], model: str, as_json: bool) -> str:
    import requests

    cfg = {"responseMimeType": "application/json"} if as_json else {}
    for attempt in range(4):
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                          headers={"x-goog-api-key": secret("GEMINI_API_KEY")},
                          json={"contents": [{"parts": parts}], "generationConfig": cfg}, timeout=300)
        if r.status_code in (429, 500, 503):  # free tier rate limit: wait and retry
            time.sleep(20 * (attempt + 1))
            continue
        r.raise_for_status()
        return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"])
    r.raise_for_status()
    return ""


def search(yt, queries: list[str], after: str) -> list[dict]:
    ids: list[str] = []
    for q in queries:
        res = yt.search().list(part="id", q=q, type="video", videoDuration="short", order="viewCount",
                               publishedAfter=after, maxResults=25, relevanceLanguage="en").execute()
        ids += [i["id"]["videoId"] for i in res.get("items", [])]
    ids = list(dict.fromkeys(ids))
    out = []
    for k in range(0, len(ids), 50):
        res = yt.videos().list(part="snippet,statistics,contentDetails", id=",".join(ids[k:k + 50])).execute()
        for v in res.get("items", []):
            title = v["snippet"].get("title", "")
            text = (title + " " + v["snippet"].get("description", "")[:300]).lower()
            if any(b in text for b in BLOCK):
                continue
            st = v["statistics"]
            views = int(st.get("viewCount", 0) or 0)
            out.append({"id": v["id"], "url": f"https://youtube.com/shorts/{v['id']}", "title": title,
                        "channel": v["snippet"].get("channelTitle", ""), "published": v["snippet"].get("publishedAt", "")[:10],
                        "views": views, "likes": int(st.get("likeCount", 0) or 0),
                        "comments": int(st.get("commentCount", 0) or 0)})
    out.sort(key=lambda r: r["views"], reverse=True)
    per_channel: dict[str, int] = {}
    top = []
    for r in out:  # at most 2 per channel so one big channel doesn't fill the list
        if per_channel.get(r["channel"], 0) >= 2:
            continue
        per_channel[r["channel"]] = per_channel.get(r["channel"], 0) + 1
        top.append(r)
    return top[:20]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=int, default=7, help="videos per style for Gemini to watch")
    ap.add_argument("--months", type=int, default=12)
    args = ap.parse_args()
    cfg = load_config()
    if not feature_ready("youtube"):
        log.error("YouTube secrets are missing")
        return 1
    model = cfg.get("gemini_model", "gemini-flash-latest")
    use_gemini = feature_ready("gemini")
    if not use_gemini:
        log.warning("GEMINI_API_KEY isn't set: listing the top Shorts without watching them")
    old = {}
    prev = ROOT / "data" / "inspiration.json"
    if prev.exists():  # keep notes from earlier runs: only watch what's new
        for th in json.loads(prev.read_text()).get("themes", {}).values():
            for r in th.get("top", []):
                if r.get("notes"):
                    old[r["id"]] = r["notes"]
    quota_hits = 0
    after = (datetime.now(timezone.utc) - timedelta(days=30 * args.months)).strftime("%Y-%m-%dT%H:%M:%SZ")
    result = {"made": datetime.now(timezone.utc).isoformat(timespec="minutes"), "themes": {}}
    md = [f"# Inspiration: what the most popular Shorts do\n\n_Made {result['made']} by scripts/inspire.py "
          f"from the most-viewed Shorts of the last {args.months} months._\n"]
    for theme, queries in THEMES.items():
        top = search(youtube._service(), queries, after)  # fresh connection: the last theme may have taken a while
        log.info("%s: %d Shorts, top has %s views", theme, len(top), f"{top[0]['views']:,}" if top else 0)
        watched = []
        if use_gemini:
            for r in top[: args.watch]:
                if r["id"] in old:
                    r["notes"] = old[r["id"]]
                    watched.append(r)
                    continue
                if quota_hits >= 3:
                    break  # the free daily limit is used up: keep what we have, re-run tomorrow to finish
                try:
                    notes = json.loads(gemini([{"file_data": {"file_uri": r["url"]}}, {"text": WATCH}], model, True))
                    r["notes"] = notes
                    watched.append(r)
                    log.info("  watched %s (%s views)", r["title"][:60], f"{r['views']:,}")
                    quota_hits = 0
                    result["themes"][theme] = {"top": top, "playbook": ""}
                    _save(result, md)
                except Exception as e:
                    quota_hits += "429" in str(e)
                    log.warning("  couldn't watch %s: %s", r["url"], str(e)[:200])
                time.sleep(7)
        playbook = ""
        if watched:
            try:
                playbook = gemini([{"text": PLAYBOOK.format(theme=theme.replace("_", " "), notes=json.dumps(
                    [{"title": w["title"], "views": w["views"], **w["notes"]} for w in watched], indent=1))}], model, False)
            except Exception as e:
                log.warning("playbook failed for %s: %s", theme, str(e)[:200])
        result["themes"][theme] = {"top": top, "playbook": playbook}
        md.append(f"\n# {theme.replace('_', ' ').title()}\n")
        md.append(playbook.strip() + "\n" if playbook else "")
        md.append("\n### Most-viewed Shorts\n\n| Views | Title | Channel | Notes |\n|---|---|---|---|\n")
        for r in top:
            n = r.get("notes", {})
            note = (n.get("why_it_went_viral", "") + " " + ("Copy: " + n["copy_for_us"] if n.get("copy_for_us") else "")).strip()
            md.append(f"| {r['views']:,} | [{r['title'].replace('|', '/')[:70]}]({r['url']}) | {r['channel'].replace('|', '/')} | "
                      f"{note.replace('|', '/').replace(chr(10), ' ')[:300]} |\n")
    _save(result, md)
    log.info("Wrote data/inspiration.md")
    return 0


def _save(result: dict, md: list[str]) -> None:
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "inspiration.json").write_text(json.dumps(result, indent=1))
    (ROOT / "data" / "inspiration.md").write_text("".join(md))


if __name__ == "__main__":
    raise SystemExit(main())
