"""Research agent + outlier finder + hook agent.

Two sources (either or both):
- YouTube Shorts (free): searches your niches through the YouTube Data API and compares each
  Short's views with its channel's average. Uses the same YouTube secrets as posting.
- Instagram reels (optional, paid): reads the last N reels from each research account through
  Apify, because Instagram's official API doesn't give other accounts' reel views.

Outliers = videos with >= outlier_multiplier x their account's normal views. For each new one,
the hook agent looks at how it opens and saves the pattern into the hook bank.
"""
from __future__ import annotations

import logging
import statistics
import subprocess
import tempfile
from pathlib import Path

import requests
from pydantic import BaseModel

from . import llm, state
from datetime import datetime, timedelta, timezone

from .config import Config, feature_ready, secret

log = logging.getLogger(__name__)

APIFY_ACTOR = "apify~instagram-reel-scraper"


def fetch_reels(usernames: list[str], per_account: int) -> list[dict]:
    """Return a list of reels: {account, url, views, likes, comments, caption, video_url, posted_at}."""
    resp = requests.post(
        f"https://api.apify.com/v2/acts/{APIFY_ACTOR}/run-sync-get-dataset-items",
        headers={"Authorization": f"Bearer {secret('APIFY_TOKEN')}"},
        json={"username": usernames, "resultsLimit": per_account},
        timeout=900,
    )
    resp.raise_for_status()
    return [normalize(item) for item in resp.json()]


def _first(item: dict, *keys, default=None):
    for k in keys:
        if item.get(k) not in (None, ""):
            return item[k]
    return default


def normalize(item: dict) -> dict:
    return {
        "account": _first(item, "ownerUsername", "username", default="unknown"),
        "url": _first(item, "url", "inputUrl", default=""),
        "views": int(_first(item, "videoPlayCount", "videoViewCount", "playCount", "viewCount", default=0) or 0),
        "likes": int(_first(item, "likesCount", "likeCount", default=0) or 0),
        "comments": int(_first(item, "commentsCount", "commentCount", default=0) or 0),
        "caption": (_first(item, "caption", "text", default="") or "")[:1500],
        "video_url": _first(item, "videoUrl", "video_url"),
        "posted_at": _first(item, "timestamp", "takenAt"),
    }


def find_outliers(reels: list[dict], multiplier: float, fallback_multiplier: float) -> list[dict]:
    """Reels that did `multiplier` x better than their account's median views.

    If none reach `multiplier`, the best reels at >= `fallback_multiplier` are used instead.
    """
    by_account: dict[str, list[dict]] = {}
    for r in reels:
        by_account.setdefault(r["account"], []).append(r)

    scored = []
    for account_reels in by_account.values():
        views = [r["views"] for r in account_reels if r["views"] > 0]
        if len(views) < 5:
            continue  # too few reels to know what's normal
        median = statistics.median(views)
        if median <= 0:
            continue
        for r in account_reels:
            scored.append({**r, "account_median": median, "ratio": round(r["views"] / median, 1)})

    scored.sort(key=lambda r: r["ratio"], reverse=True)
    strong = [r for r in scored if r["ratio"] >= multiplier]
    if strong:
        return strong
    return [r for r in scored if r["ratio"] >= fallback_multiplier][:5]


class Hook(BaseModel):
    hook_text: str  # the opening line / on-screen text, in the creator's own framing
    pattern: str  # reusable template, e.g. "I let ChatGPT do X for a week"
    why_it_works: str
    topic: str
    niche: str


def opening_frames(video_url: str, out_dir: Path) -> list[Path]:
    """Download the first ~3 seconds of a reel and grab 3 frames."""
    frames = []
    for i, t in enumerate([0.2, 1.2, 2.5]):
        out = out_dir / f"f{i}.jpg"
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", video_url, "-frames:v", "1", "-vf", "scale=360:-1", str(out)]
        if subprocess.run(cmd, timeout=60).returncode == 0 and out.exists():
            frames.append(out)
    return frames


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
            thumbs = v["snippet"].get("thumbnails", {})
            out.append({
                "account": v["snippet"].get("channelTitle", ch), "url": f"https://youtube.com/shorts/{v['id']}",
                "views": views, "caption": (v["snippet"].get("title", "") + "\n" + v["snippet"].get("description", ""))[:1500],
                "thumbnail_url": (thumbs.get("high") or thumbs.get("default") or {}).get("url"),
                "account_median": round(avg[ch]), "ratio": round(views / avg[ch], 1), "platform": "youtube",
            })
    out = [r for r in out if r["views"] >= cfg.get("research_min_views", 0)]
    out.sort(key=lambda r: r["ratio"], reverse=True)
    strong = [r for r in out if r["ratio"] >= cfg["outlier_multiplier"]]
    return strong[:10] or [r for r in out if r["ratio"] >= cfg["outlier_fallback_multiplier"]][:5]


def extract_hook(reel: dict, cfg: Config) -> Hook:
    niches = ", ".join(n["name"] for n in cfg["niches"])
    content: list = []
    with tempfile.TemporaryDirectory() as d:
        if reel.get("video_url"):
            for f in opening_frames(reel["video_url"], Path(d)):
                content.append(llm.image_block(f))
        elif reel.get("thumbnail_url"):
            try:
                thumb = Path(d) / "thumb.jpg"
                thumb.write_bytes(requests.get(reel["thumbnail_url"], timeout=30).content)
                content.append(llm.image_block(thumb))
            except Exception as e:
                log.info("No thumbnail for %s: %s", reel["url"], e)
        content.append({
            "type": "text",
            "text": (
                f"This reel from @{reel['account']} got {reel['views']:,} views, "
                f"{reel['ratio']}x that account's normal.\n\nCaption:\n{reel['caption']}\n\n"
                "The images (if any) are its first seconds or its thumbnail. Describe how it hooks viewers: "
                "the opening line or on-screen text, the reusable pattern behind it, and why it works. "
                f"Assign it to one of these niches: {niches}."
            ),
        })
        return llm.ask(
            Hook,
            "You analyze short-form video hooks. Be concrete. Don't invent details you can't see or read.",
            content,
            model=cfg.model,
            effort="medium",
            max_tokens=4000,
        )


def run(cfg: Config) -> list[dict]:
    """Research + outliers + hooks. Returns this run's outliers. Updates hook bank and content map."""
    outliers: list[dict] = []
    if feature_ready("youtube") and cfg.get("research_queries"):
        try:
            found = youtube_outliers(cfg)
            log.info("YouTube research: %d outlier Shorts", len(found))
            outliers += found
        except Exception as e:
            log.warning("YouTube research failed: %s", e)

    accounts = [a for a in cfg.get("research_accounts", []) if a and not a.startswith("replace_me")]
    if feature_ready("research") and accounts:
        reels = fetch_reels(accounts, cfg["reels_per_account"])
        log.info("Fetched %d reels from %d accounts", len(reels), len(accounts))
        found = find_outliers(reels, cfg["outlier_multiplier"], cfg["outlier_fallback_multiplier"])
        log.info("Instagram research: %d outlier reels", len(found))
        outliers += found
    if not outliers:
        log.info("No new research today; the strategy agent uses the hook bank and content map.")

    hooks = state.hook_bank()
    seen = {h.get("source_url") for h in hooks}
    cm = state.content_map()
    for reel in outliers:
        if reel["url"] in seen:
            continue
        try:
            hook = extract_hook(reel, cfg)
        except Exception as e:  # one bad reel shouldn't stop the run
            log.warning("Hook extraction failed for %s: %s", reel["url"], e)
            continue
        hooks.append({
            **hook.model_dump(),
            "source": "outlier",
            "source_url": reel["url"],
            "account": reel["account"],
            "ratio": reel["ratio"],
            "status": "proven",
        })
        cm["topics"].append({
            "topic": hook.topic,
            "niche": hook.niche,
            "evidence": f"@{reel['account']} {reel['ratio']}x ({reel['views']:,} views)",
            "made_by_us": False,
        })
    state.save_hook_bank(hooks)
    state.save_content_map(cm)
    return outliers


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


def watch(url: str, model: str) -> dict | None:
    """Ask Gemini (free tier, GEMINI_API_KEY) to watch a public YouTube video."""
    import json
    import requests
    from .config import secret

    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": secret("GEMINI_API_KEY")},
        json={"contents": [{"parts": [{"file_data": {"file_uri": url}}, {"text": WATCH_PROMPT}]}],
              "generationConfig": {"responseMimeType": "application/json"}},
        timeout=180,
    )
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts)
    return json.loads(text)


def watch_outliers(cfg: Config, outliers: list[dict], n: int = 3) -> list[dict]:
    from .config import feature_ready

    if not feature_ready("gemini"):
        return []
    out = []
    for r in outliers[:n]:
        try:
            notes = watch(r["url"], cfg.get("gemini_model", "gemini-flash-latest"))
            if notes:
                out.append({"url": r["url"], "views": r["views"], "ratio": r["ratio"], **notes})
        except Exception as e:
            log.warning("Gemini couldn't watch %s: %s", r["url"], e)
    return out
