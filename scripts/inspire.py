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
import re
import sys
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from content_agent import gemini, skills  # noqa: E402
from content_agent.config import feature_ready, load_config  # noqa: E402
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
flow. Never weapons. Skip notes that have nothing to do with that style. Write a playbook in Markdown, 450 words
at most, in plain words, with nothing in it that would be true of any video:
### What the winners have in common (5-7 bullets: hooks, length, pacing, joke structure, audio, endings; name the Shorts that do it)
### Hook formulas that work (5 fill-in-the-blank templates, one line each)
### 5 original video ideas for our channel (one line each: the hook line, then the twist or reveal)
### Mistakes to avoid (3 bullets)

Notes:
{notes}"""


def english(sn: dict) -> bool:
    lang = (sn.get("defaultAudioLanguage") or sn.get("defaultLanguage") or "")[:2]
    if lang and lang != "en":
        return False
    letters = [c for c in sn.get("title", "") if c.isalpha()]
    if letters and sum("LATIN" in unicodedata.name(c, "") for c in letters) / len(letters) < 0.9:
        return False
    # common romanized Hindi/Urdu/Indonesian words in titles of non-English skits
    return not re.search(r"\b(ka|ki|ke|hai|nahi|mein|bhai|ji|wala|yang|dan|ini|punya|kya|aur)\b", sn.get("title", "").lower())


def for_kids(v: dict) -> bool:
    """We don't make videos for kids, so theirs have nothing to teach us."""
    text = v["snippet"].get("title", "") + " " + v["snippet"].get("description", "")[:300]
    return v.get("status", {}).get("madeForKids") or bool(
        re.search(r"#(kids|toddler|nursery|forkids|kidsvideo|cartoonsforkids|learnenglish)\b|\b(nursery|rhymes?|baby songs?)\b", text, re.I))


def search(yt, queries: list[str], after: str) -> list[dict]:
    ids: list[str] = []
    for q in queries:
        res = yt.search().list(part="id", q=q, type="video", videoDuration="short", order="viewCount",
                               publishedAfter=after, maxResults=25, relevanceLanguage="en").execute()
        ids += [i["id"]["videoId"] for i in res.get("items", [])]
    ids = list(dict.fromkeys(ids))
    out = []
    for k in range(0, len(ids), 50):
        res = yt.videos().list(part="snippet,statistics,contentDetails,status", id=",".join(ids[k:k + 50])).execute()
        for v in res.get("items", []):
            title = v["snippet"].get("title", "")
            text = (title + " " + v["snippet"].get("description", "")[:300]).lower()
            if any(b in text for b in BLOCK) or for_kids(v) or not english(v["snippet"]):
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
    names, stop = gemini.models(cfg), time.time() + 90 * 60  # the workflow gives us 2 hours
    use_gemini = feature_ready("gemini")
    if not use_gemini:
        log.warning("GEMINI_API_KEY isn't set: listing the top Shorts without watching them")
    prev = ROOT / "data" / "inspiration.json"
    themes = json.loads(prev.read_text()).get("themes", {}) if prev.exists() else {}
    old = {r["id"]: r["notes"] for th in themes.values() for r in th.get("top", []) if r.get("notes")}  # only watch what's new
    after = (datetime.now(timezone.utc) - timedelta(days=30 * args.months)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for theme, queries in THEMES.items():
        top = search(youtube._service(), queries, after)  # fresh connection: the last theme may have taken a while
        log.info("%s: %d Shorts, top has %s views", theme, len(top), f"{top[0]['views']:,}" if top else 0)
        for r in top:
            if r["id"] in old:
                r["notes"] = old[r["id"]]
        themes[theme] = {"top": top, "playbook": themes.get(theme, {}).get("playbook", "")}
        for r in top[: args.watch] if use_gemini else []:
            if r.get("notes"):
                continue
            try:
                text, _ = gemini.ask(r["url"], WATCH + skills.section("research"), names, min(time.time() + 240, stop), as_json=True)
                old[r["id"]] = r["notes"] = json.loads(text)
                log.info("  watched %s (%s views)", r["title"][:60], f"{r['views']:,}")
                _save(themes, args.months)
            except Exception as e:  # if today's free requests are used up, run it again tomorrow to finish
                log.warning("  couldn't watch %s: %s", r["url"], str(e)[:200])
        if use_gemini and (watched := [r for r in top if r.get("notes")]):
            notes = json.dumps([{"title": w["title"], "views": w["views"], **w["notes"]} for w in watched], indent=1)
            prompt = PLAYBOOK.format(theme=theme.replace("_", " "), notes=notes) + skills.section("strategy", "script")
            try:
                themes[theme]["playbook"], _ = gemini.ask(None, prompt, names, time.time() + 300)
            except Exception as e:
                log.warning("playbook failed for %s: %s", theme, str(e)[:200])
        _save(themes, args.months)
    log.info("Wrote data/inspiration.md")
    return 0


def _save(themes: dict, months: int) -> None:
    """Write everything we have so far, so a run that breaks loses nothing."""
    made = datetime.now(timezone.utc).isoformat(timespec="minutes")
    md = [f"# Inspiration: what the most popular Shorts do\n\n_Made {made} by scripts/inspire.py "
          f"from the most-viewed Shorts of the last {months} months._\n"]
    for theme, found in themes.items():
        md.append(f"\n# {theme.replace('_', ' ').title()}\n")
        md.append(found["playbook"].strip() + "\n" if found["playbook"] else "")
        md.append("\n### Most-viewed Shorts\n\n| Views | Title | Channel | Notes |\n|---|---|---|---|\n")
        for r in found["top"]:
            n = r.get("notes", {})
            note = (n.get("why_it_went_viral", "") + " " + ("Copy: " + n["copy_for_us"] if n.get("copy_for_us") else "")).strip()
            md.append(f"| {r['views']:,} | [{r['title'].replace('|', '/')[:70]}]({r['url']}) | {r['channel'].replace('|', '/')} | "
                      f"{note.replace('|', '/').replace(chr(10), ' ')[:300]} |\n")
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "inspiration.json").write_text(json.dumps({"made": made, "themes": themes}, indent=1))
    (ROOT / "data" / "inspiration.md").write_text("".join(md))


if __name__ == "__main__":
    raise SystemExit(main())
