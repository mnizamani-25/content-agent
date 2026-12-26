"""What's popular RIGHT NOW, and how our videos compare (data/trending.md).

1. Finds the most-viewed Shorts of the last N days (default 30) in our kind of content: comedy skits,
   animated comedy, AI and tech, money, how-it-works animation, plus YouTube's trending chart (US).
2. Gemini (free) watches the top ones and writes notes.
3. Gemini watches our own video(s) and critiques them against the top ones: scores and concrete fixes.

    python scripts/trending.py --days 30 --top 15 --ours previews/<id>/<id>.mp4
Run by .github/workflows/trending.yml.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from content_agent import gemini, skills  # noqa: E402
from content_agent.config import feature_ready, load_config  # noqa: E402
from content_agent.publishers import youtube  # noqa: E402
from inspire import BLOCK, english, for_kids  # noqa: E402

log = logging.getLogger("trending")

QUERIES = [
    "funny skit", "comedy skit shorts", "animated comedy", "3d animation funny", "relatable funny",
    "office skit", "customer service funny", "AI funny", "ChatGPT funny", "tech funny",
    "money tips", "how it works animation", "satisfying animation", "POV skit", "funny animation shorts",
    "funny shorts", "comedy shorts", "life hacks", "did you know", "funny relatable",
]

# The same kind of video people scroll through as reels. (Instagram itself doesn't let programs list or watch its reels.)
REELS = [
    "instagram reels funny", "viral reels comedy", "funny reels skit", "3d animation reels funny", "ai animation story", "animated skit funny",
    "3d animated short comedy", "office humor animation", "boss vs employee funny", "customer service animation", "mom and son funny animation",
    "talking objects ai animation", "what would you choose animation", "in this world animation", "ai agent funny", "explained in 3d animation",
    "rich vs poor animation", "money animation story", "stock market funny", "trading meme funny",
]

WATCH = """You are a short-form video strategist. Watch this viral YouTube Short all the way through and answer in JSON:
{"summary": "what happens, beat by beat, 2-4 sentences",
 "hook": "first words and what's on screen in the first 2 seconds",
 "format": "skit / animated skit / POV / storytime / explainer / satisfying / reaction / other",
 "length_seconds": 0, "shots": 0,
 "pacing": "how often the picture changes and what keeps you watching",
 "visual_style": "live action or animation; style, colors, camera",
 "audio": "voices, music, sound effects, trending sound",
 "captions": "on-screen text style",
 "payoff": "the punchline, twist or reveal, and when it lands",
 "ending": "how it ends (loop, twist, question, call to action)",
 "why_it_went_viral": "1-2 sentences",
 "lesson": "one concrete lesson a faceless 3D-animated comedy/explainer channel can copy"}"""

CRITIQUE = """You are a tough, specific short-form video coach. First, here are notes on the {n} most popular
Shorts right now (they each got millions of views):

{notes}

Now watch OUR video (attached). Our channel is faceless: 3D cartoon characters (a guy with round glasses,
his boss, a robot, a customer; a separate Family series with a mom and kid) in skits, plus CAD-style
"how it works" cutaways, about AI, tech, money and comedy. Compare our video to the top Shorts and answer in
Markdown:
### Scores (1-10, with one line each)
Hook (first 2 seconds), Story/payoff, Pacing, Visuals, Voice & audio, Captions, Ending, Overall chance to go viral
### What the top videos do that ours doesn't (5-8 bullets, each naming the top video it comes from)
### What ours already does well (2-4 bullets)
### Fix list for the next video (8-12 concrete instructions, most important first; things we can change in
the script, the timing, the camera, the voices, the captions or the length)
### Rewrite our first 3 seconds (2 options)"""


PATTERNS = """Below are notes on the {n} most-viewed YouTube Shorts of the last month (comedy, skits,
animation, AI/tech, money, how-it-works, satisfying). Find the patterns. Answer in Markdown:
### The numbers (length, shots, how many are skits/animation/explainers, how many loop, how many have voice vs no voice; estimate from the notes)
### 10 patterns the winners share (each with 2-3 example titles)
### Hooks: the 8 most common first-2-second moves, with examples
### Payoffs and endings that work
### What's oversaturated or fading
### For a faceless channel with 3D cartoon characters and CAD "how it works" cutaways: the 10 formats to make next, each with a one-line example

Notes:
{notes}"""


def small(p: Path) -> Path:
    """Gemini only takes 19 MB."""
    if p.stat().st_size < 19_000_000:
        return p
    to = p.with_name("small-" + p.name)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-vf", "scale=720:-2,fps=30", "-crf", "24", "-c:a", "aac", "-b:a", "192k", str(to)], check=True)
    return to


def seconds(iso: str) -> int:
    m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso or "")
    return (int(m[1] or 0) * 3600 + int(m[2] or 0) * 60 + int(m[3] or 0)) if m else 0


def find(days: int, queries: list[str] = QUERIES, chart: bool = True, block: bool = True, skip: set[str] = frozenset()) -> list[dict]:
    yt = youtube._service()
    after = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ids: list[str] = []
    for q in queries:
        res = yt.search().list(part="id", q=q, type="video", videoDuration="short", order="viewCount",
                               publishedAfter=after, maxResults=50, relevanceLanguage="en", regionCode="US").execute()
        ids += [i["id"]["videoId"] for i in res.get("items", [])]
    if chart:
        res = yt.videos().list(part="id", chart="mostPopular", regionCode="US", maxResults=50).execute()
        ids += [v["id"] for v in res.get("items", [])]
    ids = [i for i in dict.fromkeys(ids) if i not in skip]
    vids = []
    for k in range(0, len(ids), 50):
        res = yt.videos().list(part="snippet,statistics,contentDetails,status", id=",".join(ids[k:k + 50])).execute()
        for v in res.get("items", []):
            sn, st = v["snippet"], v["statistics"]
            text = (sn.get("title", "") + " " + sn.get("description", "")[:300]).lower()
            if seconds(v["contentDetails"].get("duration")) > 180 or (block and any(re.search(rf"\b{b}s?\b", text) for b in BLOCK)):
                continue
            if sn.get("publishedAt", "") < after or for_kids(v) or not english(sn):
                continue
            views = int(st.get("viewCount", 0) or 0)
            vids.append({"id": v["id"], "url": f"https://youtube.com/shorts/{v['id']}", "title": sn.get("title", ""),
                         "channel": sn.get("channelTitle", ""), "published": sn.get("publishedAt", "")[:10],
                         "seconds": seconds(v["contentDetails"].get("duration")), "views": views,
                         "likes": int(st.get("likeCount", 0) or 0), "comments": int(st.get("commentCount", 0) or 0)})
    vids.sort(key=lambda r: r["views"], reverse=True)
    per, out = {}, []
    for r in vids:  # one per channel, so the list shows 15 different creators
        if per.get(r["channel"]):
            continue
        per[r["channel"]] = 1
        out.append(r)
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--ours", nargs="*", default=[])
    ap.add_argument("--queries", default="", help="comma-separated searches instead of the default ones, or `reels` for our reels list")
    ap.add_argument("--skip", nargs="*", default=[], help="leave out what these studies already watched, e.g. trending")
    ap.add_argument("--name", default="trending", help="output name: data/<name>.md and .json")
    args = ap.parse_args()
    names, stop = gemini.models(load_config()), time.time() + 240 * 60  # the workflow gives us 5 hours
    if not feature_ready("youtube"):
        log.error("YouTube secrets are missing")
        return 1
    qs = [q.strip() for q in args.queries.split(",") if q.strip()]
    reels = qs == ["reels"]
    seen = {r["id"] for n in args.skip if (f := ROOT / "data" / f"{n}.json").exists() for r in json.loads(f.read_text()).get("top", [])}
    top = find(args.days, REELS if reels else qs or QUERIES, chart=not qs, block=reels or not qs, skip=seen)[: args.top]
    log.info("Found %d top Shorts (top: %s views)", len(top), f"{top[0]['views']:,}" if top else 0)
    out = {"made": datetime.now(timezone.utc).isoformat(timespec="minutes"), "days": args.days, "top": top, "critiques": {}}
    save = lambda: (ROOT / "data" / f"{args.name}.json").write_text(json.dumps(out, indent=1))  # noqa: E731
    old = {}
    prev = ROOT / "data" / f"{args.name}.json"
    if prev.exists():  # reuse notes from earlier runs, so a big run can finish over several days
        for r in json.loads(prev.read_text()).get("top", []):
            if r.get("notes"):
                old[r["id"]] = r["notes"]
    if feature_ready("gemini"):
        for r in top:
            if r["id"] in old:
                r["notes"] = old[r["id"]]
                continue
            try:
                text, _ = gemini.ask(r["url"], WATCH + skills.section("research"), names, min(time.time() + 240, stop), as_json=True)
                r["notes"] = json.loads(text)
                log.info("watched %s", r["title"][:70])
                save()
            except Exception as e:  # if today's free requests are used up, run it again tomorrow to finish
                log.warning("couldn't watch %s: %s", r["url"], str(e)[:200])
        watched = [r for r in top if r.get("notes")]
        notes = json.dumps([{"title": r["title"], "views": r["views"], **r.get("notes", {})} for r in watched], indent=1)
        if len(watched) >= 20:
            try:
                out["patterns"], _ = gemini.ask(None, PATTERNS.format(n=len(watched), notes=notes) + skills.section("strategy", "research"),
                                                names, time.time() + 600)
                save()
            except Exception as e:
                log.warning("pattern summary failed: %s", str(e)[:200])
        for path in args.ours:
            p = ROOT / path
            if not p.exists():
                log.warning("skipping %s (it isn't there)", path)
                continue
            try:
                out["critiques"][p.name], _ = gemini.ask(small(p), CRITIQUE.format(n=len(watched), notes=notes) + skills.section("script", "visuals", "sound"),
                                                         names, time.time() + 600)
                log.info("critiqued %s", p.name)
                save()
            except Exception as e:
                log.warning("couldn't critique %s: %s", path, str(e)[:200])
    else:
        log.warning("GEMINI_API_KEY isn't set: listing without watching")
    save()
    md = [f"# {'Top reels' if reels else 'What is popular right now'}\n\n_Most-viewed Shorts of the last {args.days} days in our kind of content"
          f"{'' if qs else ', plus the US trending chart of YouTube'}. Made {out['made']}._\n\n| # | Views | Likes | Length | Title | Channel | Why it went viral |\n|---|---|---|---|---|---|---|\n"]
    for k, r in enumerate(top, 1):
        n = r.get("notes", {})
        md.append(f"| {k} | {r['views']:,} | {r['likes']:,} | {r['seconds']}s | [{r['title'].replace('|', '/')[:70]}]({r['url']}) | "
                  f"{r['channel'].replace('|', '/')} | {n.get('why_it_went_viral', '').replace('|', '/').replace(chr(10), ' ')} |\n")
    if out.get("patterns"):
        md.append(f"\n## Patterns across the top {len([r for r in top if r.get('notes')])}\n\n{out['patterns'].strip()}\n")
    md.append("\n## Lessons from each\n\n")
    for k, r in enumerate(top, 1):
        n = r.get("notes")
        if n:
            md.append(f"**{k}. {r['title'][:80]}**: hook: {n.get('hook', '')} / payoff: {n.get('payoff', '')} / "
                      f"lesson: {n.get('lesson', '')}\n\n")
    for name, text in out["critiques"].items():
        md.append(f"\n## Our video vs the top Shorts: {name}\n\n{text.strip()}\n")
    (ROOT / "data" / f"{args.name}.md").write_text("".join(md))
    log.info("Wrote data/%s.md", args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
