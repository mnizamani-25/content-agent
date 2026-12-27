"""Takes extra copies off the channel, or swaps a posted video for a better version. Only run this after the owner said yes.

    python scripts/channel.py --remove "5bTtJIWFRs4 ESb__cA4Ltw"
    python scripts/channel.py --swap 2026-12-25-4 --video better.mp4
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from content_agent import approval, state  # noqa: E402
from content_agent.publishers import youtube  # noqa: E402

log = logging.getLogger("channel")


def look_up(api, ids: list[str]) -> dict[str, dict]:
    """{id: {title, views}} of these videos. Stops if one of them isn't on our own channel."""
    ours = api.channels().list(part="id", mine=True).execute()["items"][0]["id"]
    got = {v["id"]: v for v in api.videos().list(part="snippet,statistics", id=",".join(ids)).execute().get("items", [])}
    for i in ids:
        if i in got and got[i]["snippet"]["channelId"] != ours:
            raise SystemExit(f"{i} isn't on our channel. Nothing was changed.")
    return {i: {"title": v["snippet"]["title"], "views": int(v.get("statistics", {}).get("viewCount", 0))} for i, v in got.items()}


def remove(ids: list[str], most_views: int) -> list[str]:
    """Extra copies: videos on the channel that aren't the one we track for a post."""
    api, tracked = youtube._service(), {p["platforms"].get("youtube", {}).get("id") for p in state.posts()}
    if kept := [i for i in ids if i in tracked]:
        raise SystemExit(f"{', '.join(kept)}: this is the copy we track, not an extra one. Nothing was changed.")
    found = look_up(api, ids)
    if popular := [f"{i} ({v['views']} views)" for i, v in found.items() if v["views"] > most_views]:
        raise SystemExit(f"People are watching {', '.join(popular)}. Nothing was changed: ask the owner again.")
    done = []
    for i, v in found.items():
        api.videos().delete(id=i).execute()
        done.append(f"Removed the extra copy of “{v['title']}” ({i}, {v['views']} views).")
    return done + [f"{i} is already gone." for i in ids if i not in found]


def to_comedy() -> list[str]:
    """Files every video we've posted under Comedy. Title, description and tags stay as they are."""
    api, done = youtube._service(), []
    ids = [i for p in state.posts() if (i := ((p.get("platforms") or {}).get("youtube") or {}).get("id"))]
    look_up(api, ids[:50])  # stops if one isn't ours
    for v in api.videos().list(part="snippet", id=",".join(ids[:50])).execute()["items"]:
        s = v["snippet"]
        if s["categoryId"] == youtube.COMEDY:
            continue
        keep = {k: s[k] for k in ("title", "description", "tags", "defaultLanguage", "defaultAudioLanguage") if k in s}
        api.videos().update(part="snippet", body={"id": v["id"], "snippet": {**keep, "categoryId": youtube.COMEDY}}).execute()
        done.append(v["id"])
    now = {v["id"]: v["snippet"]["categoryId"] for v in api.videos().list(part="snippet", id=",".join(ids[:50])).execute()["items"]}
    return [f"{len(done)} videos moved to Comedy. {sum(c == youtube.COMEDY for c in now.values())} of {len(now)} are there now."]


def swap(post_id: str, video: Path) -> list[str]:
    """The better version goes up first; only when it's there, the old one comes down."""
    posts = state.posts()
    post = state.find_post(posts, post_id)
    old = (post or {}).get("platforms", {}).get("youtube")
    if not old:
        raise SystemExit(f"{post_id} isn't on YouTube. Nothing was changed.")
    was = look_up(youtube._service(), [old["id"]]).get(old["id"])
    new = youtube.publish(video, post["video"]["youtube_title"], post["video"]["caption"], replaces=old["id"])
    post["platforms"]["youtube"] = new
    post["posted_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    state.save_posts(posts)
    if was:
        youtube._service().videos().delete(id=old["id"]).execute()
    return [f"Swapped “{post['video']['youtube_title']}”: the new version is up, the old one ({was['views'] if was else 0} views) is gone.\n{new['url']}"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--remove", default="", help="ids of extra copies, separated by spaces")
    p.add_argument("--most-views", type=int, default=100, help="stop if one of them has more views than this")
    p.add_argument("--swap", default="", help="id of the post to swap")
    p.add_argument("--comedy", action="store_true", help="file every posted video under Comedy")
    p.add_argument("--video", type=Path, help="the better version")
    a = p.parse_args()
    if a.swap and not (a.video and a.video.stat().st_size > 100_000):
        raise SystemExit("There's no better version to put up. Nothing was changed.")
    said = (remove(a.remove.split(), a.most_views) if a.remove.split() else []) + (swap(a.swap, a.video) if a.swap else [])
    said += to_comedy() if a.comedy else []
    for line in said:
        log.info(line)
    if said:
        approval.notify("\n\n".join(said))
