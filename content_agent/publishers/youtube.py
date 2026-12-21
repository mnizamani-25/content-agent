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


def _service():
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials(
        token=None,
        refresh_token=secret("YT_REFRESH_TOKEN"),
        client_id=secret("YT_CLIENT_ID"),
        client_secret=secret("YT_CLIENT_SECRET"),
        token_uri="https://oauth2.googleapis.com/token",
        scopes=SCOPES,
    )
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def publish(video: Path, title: str, description: str) -> dict:
    from googleapiclient.http import MediaFileUpload

    body = {
        "snippet": {"title": title[:95] + " #Shorts", "description": description, "categoryId": "28"},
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


def stats(video_id: str) -> dict:
    data = _service().videos().list(part="statistics", id=video_id).execute()
    s = data["items"][0]["statistics"] if data.get("items") else {}
    return {"views": int(s.get("viewCount", 0)), "likes": int(s.get("likeCount", 0)),
            "comments": int(s.get("commentCount", 0))}
