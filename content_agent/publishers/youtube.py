"""YouTube Shorts through the YouTube Data API.

Needs: YT_CLIENT_ID, YT_CLIENT_SECRET, YT_REFRESH_TOKEN (get the refresh token once
with scripts/youtube_auth.py on your own computer).
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..config import secret

log = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.force-ssl"]

COMEDY, TECH = "23", "28"  # YouTube's own numbers for "Comedy" and "Science & Technology"

# Optional: re-run scripts/youtube_auth.py once to add this, so analytics can read where viewers swipe away.
ANALYTICS_SCOPE = "https://www.googleapis.com/auth/yt-analytics.readonly"


_channel = ""  # which of our channels we're signed in to: "" is the main one, "how" the one in config.yaml's `channels`


def use(channel: str | None) -> None:
    """Everything after this happens on that channel. Set it for every post, so nothing ever lands on the wrong one."""
    global _channel
    _channel = channel or ""


def token_name(channel: str | None = None) -> str:
    channel = _channel if channel is None else channel
    return "YT_REFRESH_TOKEN" + (f"_{channel.upper()}" if channel else "")


def signed_in(channel: str = "") -> bool:
    return bool(secret("YT_CLIENT_ID") and secret("YT_CLIENT_SECRET") and secret(token_name(channel)))


def _service(api: str = "youtube", version: str = "v3", scopes: list[str] | None = SCOPES):
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    if _channel and not secret(token_name()):  # never fall back to another channel
        raise RuntimeError(f"the login for the channel \"{_channel}\" isn't saved yet ({token_name()})")
    creds = Credentials(
        token=None,
        refresh_token=secret(token_name()),
        client_id=secret("YT_CLIENT_ID"),
        client_secret=secret("YT_CLIENT_SECRET"),
        token_uri="https://oauth2.googleapis.com/token",
        scopes=scopes,
    )
    return build(api, version, credentials=creds, cache_discovery=False)


def recent_uploads(days: int = 3) -> list[dict]:
    """What went up on the channel in the last few days, newest first (at most 25)."""
    import datetime as dt

    api = _service()
    channel = api.channels().list(part="contentDetails", mine=True).execute()["items"][0]
    items = api.playlistItems().list(part="snippet", maxResults=25,
                                     playlistId=channel["contentDetails"]["relatedPlaylists"]["uploads"]).execute()["items"]
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    return [{"title": s["title"].strip(), "id": s["resourceId"]["videoId"], "url": f"https://youtube.com/shorts/{s['resourceId']['videoId']}"}
            for s in (i["snippet"] for i in items) if dt.datetime.fromisoformat(s["publishedAt"].replace("Z", "+00:00")) > since]


def find_upload(title: str, days: int = 3) -> dict | None:
    """A video with this title that went up in the last few days, if there is one."""
    return next(({"id": u["id"], "url": u["url"]} for u in recent_uploads(days) if u["title"] == title.strip()), None)


def publish(video: Path, title: str, description: str, replaces: str = "", category: str = COMEDY) -> dict:
    """replaces: the id of an older version that comes down after this one is up (scripts/channel.py)."""
    from googleapiclient.http import MediaFileUpload

    title = title[:95] + " #Shorts"
    try:  # never the same video twice, whatever our own list says
        if (same := find_upload(title)) and same["id"] != replaces:
            log.warning("Already on the channel, not uploading again: %s", same["url"])
            return same
    except Exception as e:
        log.warning("Couldn't look for an earlier upload: %s", str(e)[:200])
    body = {
        "snippet": {"title": title, "description": description, "categoryId": category},
        # AI-generated visuals and voice: YouTube asks creators to disclose synthetic media.
        "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False, "containsSyntheticMedia": True},
    }
    req = _service().videos().insert(
        part="snippet,status", body=body,
        media_body=MediaFileUpload(str(video), mimetype="video/mp4", resumable=True, chunksize=8 << 20),
    )
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    return {"id": resp["id"], "url": f"https://youtube.com/shorts/{resp['id']}"}


def comments(video_id: str) -> list[dict]:
    data = _service().commentThreads().list(part="snippet", videoId=video_id, maxResults=50,
                                            order="time", textFormat="plainText").execute()
    out = []
    for t in data.get("items", []):
        top = t["snippet"]["topLevelComment"]
        out.append({"id": top["id"], "text": top["snippet"].get("textDisplay", ""),
                    "author": top["snippet"].get("authorDisplayName", "")})
    return out


def reply(comment_id: str, text: str) -> None:
    _service().comments().insert(part="snippet", body={"snippet": {"parentId": comment_id, "textOriginal": text}}).execute()


def comment(video_id: str, text: str) -> str:
    """The channel's own comment under a video. Returns its id."""
    got = _service().commentThreads().insert(part="snippet", body={"snippet": {"videoId": video_id, "topLevelComment": {"snippet": {"textOriginal": text}}}}).execute()
    return got["snippet"]["topLevelComment"]["id"]


def stats_many(video_ids: list[str]) -> dict[str, dict]:
    """{id: {views, likes, comments}} for up to 50 videos in one request."""
    items = _service().videos().list(part="statistics", id=",".join(video_ids[:50])).execute().get("items", [])
    names = {"views": "viewCount", "likes": "likeCount", "comments": "commentCount"}
    return {v["id"]: {k: int(v["statistics"].get(n, 0)) for k, n in names.items()} for v in items}


def stats(video_id: str) -> dict:
    data = _service().videos().list(part="statistics", id=video_id).execute()
    s = data["items"][0]["statistics"] if data.get("items") else {}
    return {"views": int(s.get("viewCount", 0)), "likes": int(s.get("likeCount", 0)),
            "comments": int(s.get("commentCount", 0))}


def retention(video_id: str, published: str, today: str) -> dict | None:
    """Where viewers drop off (needs the yt-analytics.readonly scope; returns None without it).

    curve: share of viewers still watching at 0%, 10%, ... 100% of the video (1.0 = everyone).
    """
    import datetime as dt

    published = (dt.date.fromisoformat(published) - dt.timedelta(days=1)).isoformat()  # YouTube's days are Pacific: ours can start a day late
    try:
        api = _service("youtubeAnalytics", "v2", scopes=None).reports()
        common = dict(ids="channel==MINE", startDate=published, endDate=today, filters=f"video=={video_id}")
        rows = api.query(metrics="audienceWatchRatio", dimensions="elapsedVideoTimeRatio", **common).execute().get("rows") or []
        avg = api.query(metrics="averageViewPercentage,averageViewDuration", **common).execute().get("rows") or []
    except Exception as e:
        log.info("No retention data for %s (%s)", video_id, str(e)[:120])
        return None
    if not rows:
        return None
    curve = {f"{round(r[0] * 100)}%": round(r[1], 2) for r in rows if round(r[0] * 100) % 10 == 0}
    out = {"curve": curve}
    if avg:
        out["average_percent_viewed"] = round(avg[0][0], 1)
        out["average_seconds_viewed"] = round(avg[0][1], 1)
    try:  # a Short counts a view the moment it starts; an engaged one lasted past the first seconds: the rest swiped away
        seen = api.query(metrics="views,engagedViews", **common).execute().get("rows") or []
        if seen and seen[0][0] >= 50:
            out["stayed_past_the_start"] = f"{round(100 * seen[0][1] / seen[0][0])}%"
    except Exception as e:
        log.info("No engaged views for %s (%s)", video_id, str(e)[:120])
    return out
