"""Research agent + outlier finder + hook agent.

1. Reads the last N reels from each research account (through Apify's Instagram scraper,
   because Instagram's official API doesn't give other accounts' reel views).
2. Finds outliers: reels with >= outlier_multiplier x that account's median views.
3. For each new outlier, the hook agent looks at its opening frames + caption and saves
   how it starts into the hook bank.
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
from .config import Config, secret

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


def extract_hook(reel: dict, cfg: Config) -> Hook:
    niches = ", ".join(n["name"] for n in cfg["niches"])
    content: list = []
    with tempfile.TemporaryDirectory() as d:
        if reel.get("video_url"):
            for f in opening_frames(reel["video_url"], Path(d)):
                content.append(llm.image_block(f))
        content.append({
            "type": "text",
            "text": (
                f"This reel from @{reel['account']} got {reel['views']:,} views, "
                f"{reel['ratio']}x that account's normal.\n\nCaption:\n{reel['caption']}\n\n"
                "The images (if any) are its first 3 seconds. Describe how it hooks viewers: "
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
    accounts = [a for a in cfg["research_accounts"] if a and not a.startswith("replace_me")]
    if not accounts:
        log.warning("No research accounts set in config.yaml; skipping research.")
        return []

    reels = fetch_reels(accounts, cfg["reels_per_account"])
    log.info("Fetched %d reels from %d accounts", len(reels), len(accounts))
    outliers = find_outliers(reels, cfg["outlier_multiplier"], cfg["outlier_fallback_multiplier"])
    log.info("Found %d outliers", len(outliers))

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
