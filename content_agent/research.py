"""Research agent + outlier finder.

Searches your niches on YouTube through its Data API (free, same secrets as posting) and compares each Short's views with
its channel's average. Outliers = Shorts with >= outlier_multiplier x their channel's normal views. Gemini watches the
biggest ones, so the strategy and script agents know how they open and why they work.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone

from . import gemini, skills
from .config import Config, feature_ready

log = logging.getLogger(__name__)

def youtube_outliers(cfg: Config) -> list[dict]:
    """Shorts from the last 14 days in your niches that beat their channel's average views."""
    from .publishers import youtube

    yt = youtube._service()
    after = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ids: list[str] = []
    for q in cfg.get("research_queries", [])[:12]:  # each search costs 100 of the 10,000 free daily quota units
        res = yt.search().list(part="id", q=q, type="video", videoDuration="short", order="viewCount",
                               publishedAfter=after, maxResults=15, relevanceLanguage="en").execute()
        ids += [i["id"]["videoId"] for i in res.get("items", [])]
    ids = list(dict.fromkeys(ids))
    videos = []
    for k in range(0, len(ids), 50):
        res = yt.videos().list(part="snippet,statistics", id=",".join(ids[k:k + 50])).execute()
        videos += res.get("items", [])
    channel_ids = list({v["snippet"]["channelId"] for v in videos})
    avg = {}
    for k in range(0, len(channel_ids), 50):
        res = yt.channels().list(part="statistics", id=",".join(channel_ids[k:k + 50])).execute()
        for c in res.get("items", []):
            st = c["statistics"]
            n = int(st.get("videoCount", 0) or 0)
            if n >= 10:
                avg[c["id"]] = int(st.get("viewCount", 0) or 0) / n
    out = []
    for v in videos:
        ch, views = v["snippet"]["channelId"], int(v["statistics"].get("viewCount", 0) or 0)
        if avg.get(ch):
            out.append({
                "account": v["snippet"].get("channelTitle", ch), "url": f"https://youtube.com/shorts/{v['id']}",
                "views": views, "caption": (v["snippet"].get("title", "") + "\n" + v["snippet"].get("description", ""))[:1500],
                "account_median": round(avg[ch]), "ratio": round(views / avg[ch], 1), "platform": "youtube",
            })
    out = [r for r in out if r["views"] >= cfg.get("research_min_views", 0)]
    out.sort(key=lambda r: r["ratio"], reverse=True)
    strong = [r for r in out if r["ratio"] >= cfg["outlier_multiplier"]]
    return strong[:10] or [r for r in out if r["ratio"] >= cfg["outlier_fallback_multiplier"]][:5]


WATCH_PROMPT = """You are studying a viral YouTube Short for a faceless animated channel. Watch it and answer in JSON:
{"hook": "exact first words + what's on screen in the first 2 seconds",
 "format": "e.g. storytime skit, dialogue between characters, speedrun tutorial, list, explainer",
 "characters": "who is on screen, how they look and react (or 'none')",
 "pacing": "how often the picture changes, and anything that keeps it moving",
 "captions": "caption style: words per screen, size, colors",
 "voice": "how the voice sounds: energy, speed, tone",
 "ending": "how it ends (twist, loop, call to action)",
 "why_it_works": "one or two sentences",
 "steal_this": "one specific thing our channel should copy (format, not content)"}"""


def watch(url: str, cfg: Config, deadline: float | None = None) -> dict:
    """Have Gemini (free tier, GEMINI_API_KEY) watch a public YouTube video. Tries its models for up to 4 minutes."""
    text, _ = gemini.ask(url, WATCH_PROMPT + skills.section("research"), gemini.models(cfg), deadline or time.time() + 240,
                         as_json=True)
    return json.loads(text)


def watch_outliers(cfg: Config, outliers: list[dict], n: int = 3) -> list[dict]:
    if not feature_ready("gemini"):
        return []
    out = []
    deadline = time.time() + 360  # for all of them together: the day's video doesn't wait long for a busy Gemini
    for r in outliers[:n]:
        try:
            notes = watch(r["url"], cfg, deadline)
            if notes:
                out.append({"url": r["url"], "views": r["views"], "ratio": r["ratio"], **notes})
        except Exception as e:
            log.warning("Gemini couldn't watch %s: %s", r["url"], e)
    return out
