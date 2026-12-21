"""TikTok through the Content Posting API.

Needs: TIKTOK_CLIENT_KEY, TIKTOK_CLIENT_SECRET, TIKTOK_REFRESH_TOKEN
(scopes: user.info.basic, video.publish, video.list).
Until TikTok approves your app, posts must be SELF_ONLY (private).
TikTok's API has no comment replies, so the reply agent skips TikTok.
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import requests

from ..config import secret

log = logging.getLogger(__name__)

API = "https://open.tiktokapis.com/v2"
_access_token: str | None = None


def _token() -> str:
    global _access_token
    if _access_token:
        return _access_token
    r = requests.post(f"{API}/oauth/token/", data={
        "client_key": secret("TIKTOK_CLIENT_KEY"), "client_secret": secret("TIKTOK_CLIENT_SECRET"),
        "grant_type": "refresh_token", "refresh_token": secret("TIKTOK_REFRESH_TOKEN"),
    }, timeout=60)
    r.raise_for_status()
    body = r.json()
    if "access_token" not in body:
        raise RuntimeError(f"TikTok token refresh failed: {body}")
    if body.get("refresh_token") and body["refresh_token"] != secret("TIKTOK_REFRESH_TOKEN"):
        log.warning("TikTok issued a new refresh token. Update the TIKTOK_REFRESH_TOKEN secret soon.")
    _access_token = body["access_token"]
    return _access_token


def _post(path: str, payload: dict) -> dict:
    r = requests.post(f"{API}/{path}", json=payload, timeout=60,
                      headers={"Authorization": f"Bearer {_token()}", "Content-Type": "application/json; charset=UTF-8"})
    body = r.json()
    err = body.get("error", {})
    if r.status_code >= 400 or (err and err.get("code") not in (None, "ok")):
        raise RuntimeError(f"TikTok {path}: {r.status_code} {body}")
    return body.get("data", {})


def publish(video: Path, title: str, cover_ms: int, privacy: str) -> dict:
    creator = _post("post/publish/creator_info/query/", {})
    allowed = creator.get("privacy_level_options", [])
    if privacy not in allowed:
        log.warning("TikTok privacy %s not allowed for this account/app (allowed: %s); using SELF_ONLY", privacy, allowed)
        privacy = "SELF_ONLY"

    size = video.stat().st_size
    chunk = min(size, 10_000_000)
    count = max(1, math.floor(size / chunk))
    init = _post("post/publish/video/init/", {
        "post_info": {"title": title[:2200], "privacy_level": privacy, "video_cover_timestamp_ms": cover_ms,
                      "disable_comment": False, "disable_duet": False, "disable_stitch": False, "is_aigc": True},
        "source_info": {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": chunk, "total_chunk_count": count},
    })
    with open(video, "rb") as f:
        for i in range(count):
            start = i * chunk
            end = size - 1 if i == count - 1 else start + chunk - 1  # last chunk takes the remainder
            f.seek(start)
            data = f.read(end - start + 1)
            r = requests.put(init["upload_url"], data=data, timeout=300, headers={
                "Content-Type": "video/mp4", "Content-Length": str(len(data)),
                "Content-Range": f"bytes {start}-{end}/{size}"})
            if r.status_code >= 400:
                raise RuntimeError(f"TikTok upload chunk {i} failed: {r.status_code} {r.text}")

    publish_id = init["publish_id"]
    for _ in range(60):
        st = _post("post/publish/status/fetch/", {"publish_id": publish_id})
        if st.get("status") == "PUBLISH_COMPLETE":
            ids = st.get("publicaly_available_post_id") or []
            vid = str(ids[0]) if ids else None
            return {"id": vid, "publish_id": publish_id, "privacy": privacy,
                    "url": f"https://www.tiktok.com/video/{vid}" if vid else None}
        if st.get("status") == "FAILED":
            raise RuntimeError(f"TikTok publish failed: {st}")
        time.sleep(10)
    raise RuntimeError("TikTok publish timed out")


def stats(video_id: str) -> dict:
    r = requests.post(f"{API}/video/query/?fields=id,view_count,like_count,comment_count,share_count",
                      json={"filters": {"video_ids": [video_id]}}, timeout=60,
                      headers={"Authorization": f"Bearer {_token()}"})
    r.raise_for_status()
    videos = r.json().get("data", {}).get("videos", [])
    if not videos:
        return {}
    v = videos[0]
    return {"views": v.get("view_count", 0), "likes": v.get("like_count", 0),
            "comments": v.get("comment_count", 0), "shares": v.get("share_count", 0)}
