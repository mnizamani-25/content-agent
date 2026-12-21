"""Instagram Reels through the Instagram Graph API (Business or Creator account linked to a Facebook Page).

Needs: IG_USER_ID, IG_ACCESS_TOKEN (a long-lived token with instagram_basic,
instagram_content_publish, instagram_manage_comments, instagram_manage_insights,
instagram_manage_messages, pages_show_list, pages_read_engagement).
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import requests

from ..config import secret

log = logging.getLogger(__name__)

VERSION = os.environ.get("GRAPH_API_VERSION", "v23.0")
GRAPH = f"https://graph.facebook.com/{VERSION}"


def _token() -> str:
    return secret("IG_ACCESS_TOKEN")


def _get(path: str, **params):
    r = requests.get(f"{GRAPH}/{path}", params={**params, "access_token": _token()}, timeout=60)
    if r.status_code >= 400:
        raise RuntimeError(f"Instagram GET {path}: {r.status_code} {r.text}")
    return r.json()


def _post(path: str, **data):
    r = requests.post(f"{GRAPH}/{path}", data={**data, "access_token": _token()}, timeout=120)
    if r.status_code >= 400:
        raise RuntimeError(f"Instagram POST {path}: {r.status_code} {r.text}")
    return r.json()


def publish(video: Path, caption: str, cover_ms: int) -> dict:
    ig = secret("IG_USER_ID")
    container = _post(f"{ig}/media", media_type="REELS", upload_type="resumable",
                      caption=caption, thumb_offset=str(cover_ms), share_to_feed="true")
    cid = container["id"]
    size = video.stat().st_size
    with open(video, "rb") as f:
        r = requests.post(
            f"https://rupload.facebook.com/ig-api-upload/{VERSION}/{cid}",
            headers={"Authorization": f"OAuth {_token()}", "offset": "0", "file_size": str(size)},
            data=f, timeout=600,
        )
    if r.status_code >= 400:
        raise RuntimeError(f"Instagram upload failed: {r.status_code} {r.text}")

    for _ in range(60):  # Instagram processes the video before it can be published
        status = _get(cid, fields="status_code,status")
        if status.get("status_code") == "FINISHED":
            break
        if status.get("status_code") in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram processing failed: {status}")
        time.sleep(10)
    else:
        raise RuntimeError("Instagram processing timed out")

    media = _post(f"{ig}/media_publish", creation_id=cid)
    info = _get(media["id"], fields="permalink")
    return {"id": media["id"], "url": info.get("permalink")}


def comments(media_id: str) -> list[dict]:
    data = _get(f"{media_id}/comments", fields="id,text,username,timestamp", limit=50)
    return [{"id": c["id"], "text": c.get("text", ""), "author": c.get("username", "")} for c in data.get("data", [])]


def reply(comment_id: str, text: str) -> None:
    _post(f"{comment_id}/replies", message=text)


def dm_commenter(comment_id: str, text: str) -> None:
    """Private reply: sends a DM to the person who left the comment."""
    r = requests.post(
        f"{GRAPH}/{secret('IG_USER_ID')}/messages",
        params={"access_token": _token()},
        json={"recipient": {"comment_id": comment_id}, "message": {"text": text}},
        timeout=60,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Instagram DM failed: {r.status_code} {r.text}")


def stats(media_id: str) -> dict:
    metrics = "views,reach,likes,comments,shares,saved,total_interactions"
    data = _get(f"{media_id}/insights", metric=metrics)
    out = {}
    for m in data.get("data", []):
        values = m.get("values") or [{}]
        out[m["name"]] = values[0].get("value", m.get("total_value", {}).get("value"))
    return out
