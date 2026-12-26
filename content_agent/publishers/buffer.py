"""Instagram and TikTok through Buffer (buffer.com). Its free plan covers three accounts, and one key is all we need.

Why not directly: TikTok hides posts from apps that it hasn't checked, and it doesn't check apps made for your own account.
Instagram's own way needs a developer app and a new token every two months. Buffer has already done all of that.

Needs: BUFFER_API_KEY (Buffer -> Settings -> API). The free plan allows about 100 requests a day, so we ask sparingly.
"""
from __future__ import annotations

import base64
import datetime as dt
import functools
import logging
import re
import time
from pathlib import Path

import requests

from ..config import secret

log = logging.getLogger(__name__)

API, UPLOADS = "https://api.buffer.com", "https://uploads.buffer.com/uploads"
SERVICES = ("instagram", "tiktok")
MAX_FILE = 100 * 10 ** 6  # what Buffer takes in one go
WAITS = (10, 20, 30, 45, 60, 60, 75)  # seconds between looks at a post that's on its way


def _auth() -> dict:
    return {"Authorization": f"Bearer {secret('BUFFER_API_KEY')}"}


def _ask(query: str, **variables) -> dict:
    r = requests.post(API, json={"query": query, "variables": variables}, headers=_auth(), timeout=60)
    try:
        data = r.json()
    except ValueError:
        data = {}
    errors = "; ".join(str(e.get("message", e)) for e in data.get("errors") or [])
    if not r.ok or errors or not data.get("data"):
        hint = " (the key in BUFFER_API_KEY is wrong, was deleted or has run out: make a new one in Buffer and save it over the old one)" if r.status_code == 401 else ""
        raise RuntimeError(f"Buffer: {r.status_code} {errors[:300]}{hint}")
    return data["data"]


def _problem(c: dict) -> str:
    """What stops us from posting to this account, in words for the owner; "" if nothing does."""
    if c.get("isDisconnected"):
        return "Buffer lost the connection: open Buffer, go to Channels and reconnect it"
    if c.get("isLocked"):
        return "Buffer locked it because the free plan covers three accounts: remove one there"
    if c["service"] == "instagram" and c.get("type") == "profile":
        return "it's a personal account: switch it to a professional one in the Instagram app, then reconnect it in Buffer"
    return ""


@functools.lru_cache(maxsize=1)
def accounts() -> dict[str, dict]:
    """The accounts connected in Buffer: {"tiktok": {id, name, org, problem}}. The first one that works counts."""
    out: dict[str, dict] = {}
    for org in _ask("{ account { organizations { id } } }")["account"]["organizations"]:
        got = _ask("query($org: OrganizationId!) { channels(input: {organizationId: $org}) "
                   "{ id name displayName service type isDisconnected isLocked } }", org=org["id"])
        for c in got["channels"]:
            if c["service"] in SERVICES and out.get(c["service"], {"problem": "none yet"})["problem"]:
                out[c["service"]] = {"id": c["id"], "name": c.get("displayName") or c["name"], "org": org["id"], "problem": _problem(c)}
    return out


def connected(name: str) -> bool:
    if name not in SERVICES or not secret("BUFFER_API_KEY"):
        return False
    return name in accounts()


@functools.lru_cache(maxsize=4)
def _upload(video: Path, org: str) -> str:
    """Hands the video file to Buffer and returns its id. One upload does for both platforms."""
    size = video.stat().st_size
    if size > MAX_FILE:
        raise RuntimeError(f"The video is {size / 1e6:.0f} MB; Buffer takes 100 MB at most")

    def b64(text: str) -> str:
        return base64.b64encode(text.encode()).decode()

    with open(video, "rb") as f:
        r = requests.post(UPLOADS, data=f, timeout=900, headers={
            **_auth(), "Tus-Resumable": "1.0.0", "Upload-Length": str(size), "Content-Type": "application/offset+octet-stream",
            "Upload-Metadata": f"filename {b64(video.name)},organizationId {b64(org)}"})
    if not r.ok:
        hint = " (make a new key in Buffer that's allowed to add assets)" if r.status_code == 403 else ""
        raise RuntimeError(f"Buffer didn't take the video: {r.status_code} {r.text[:200]}{hint}")
    asset = r.json()
    for wait in (5, 10, 15, 30, 30, 60, 60, 0):
        if asset.get("status", "ready") == "ready":
            return asset["id"]
        if asset["status"] == "failed":
            break
        time.sleep(wait)
        found = _ask("query($org: OrganizationId!, $ids: [AssetId!]!) { assets(input: {organizationId: $org, ids: $ids}) { edges { node { id status } } } }",
                     org=org, ids=[asset["id"]])["assets"]["edges"]
        asset = found[0]["node"] if found else asset
    raise RuntimeError(f"Buffer couldn't use the video file ({asset.get('status')})")


def _same(a: str, b: str) -> bool:
    return re.sub(r"\s+", " ", a or "").strip() == re.sub(r"\s+", " ", b or "").strip()


def _find(account: dict, text: str) -> dict | None:
    """This very post, if it's already out or on its way (a run that stopped halfway, a second tap): never post twice."""
    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
    found = _ask("query($in: PostsInput!) { posts(first: 30, input: $in) { edges { node { id text status externalLink } } } }", **{"in": {
        "organizationId": account["org"], "sort": [{"field": "createdAt", "direction": "desc"}],
        "filter": {"channelIds": [account["id"]], "status": ["scheduled", "sending", "sent"], "startDate": since}}})["posts"]["edges"]
    return next((e["node"] for e in found if _same(e["node"]["text"], text)), None)


def caption_for(text: str, most: int = 5) -> str:
    """Both platforms take 2,200 characters and at most five hashtags."""
    seen = 0

    def keep(m: re.Match) -> str:
        nonlocal seen
        seen += 1
        return m.group(0) if seen <= most else ""

    return re.sub(r"[ \t]+(?=\n|$)", "", re.sub(r"[ \t]*#\w+", keep, text)).strip()[:2200]


def publish(name: str, video: Path, caption: str, cover_ms: int, ai: bool = True) -> dict:
    """Posts right now and waits for the link. ai: tell the platform that AI made it."""
    account = accounts()[name]
    if account["problem"]:
        raise RuntimeError(f"{account['name']}: {account['problem']}")
    text = caption_for(caption)
    post = _find(account, text)
    if post:
        log.warning("Already on %s, not posting it again: %s", name, post.get("externalLink") or post["status"])
    else:
        about = {"instagram": {"type": "reel", "shouldShareToFeed": True}, "tiktok": {}}[name]
        got = _ask("mutation($in: CreatePostInput!) { createPost(input: $in) { __typename ... on PostActionSuccess { post { id status } } ... on MutationError { message } } }",
                   **{"in": {"channelId": account["id"], "text": text, "schedulingType": "automatic", "mode": "shareNow",
                             "assets": [{"video": {"id": _upload(video, account["org"]), "metadata": {"thumbnailOffset": int(cover_ms)}}}],
                             "metadata": {name: {**about, "isAiGenerated": ai}}}})["createPost"]
        if not got.get("post"):
            raise RuntimeError(f"Buffer said no: {got.get('message') or got.get('__typename')}")
        post = got["post"]
    return {"id": post["id"], "url": _link(post), "via": "buffer"}


def _link(post: dict) -> str | None:
    """Waits until it's really out. None if that takes longer than a few minutes (it's on its way: don't post again)."""
    for wait in (*WAITS, None):
        if post["status"] == "sent" and post.get("externalLink"):
            return post["externalLink"]
        if post["status"] == "error":
            raise RuntimeError((post.get("error") or {}).get("message") or "the platform refused the video")
        if wait is not None:
            time.sleep(wait)
            post = look(post["id"])
    return None


def look(post_id: str) -> dict:
    return _ask("query($id: PostId!) { post(input: {id: $id}) { id status externalLink error { message } } }", id=post_id)["post"]


def stats(post_id: str) -> dict:
    """Views and so on, as far as Buffer knows them."""
    got = _ask("query($id: PostId!) { post(input: {id: $id}) { metrics { name type value } } }", id=post_id)["post"].get("metrics") or []
    out: dict[str, int] = {}
    for key, words in {"views": ("view", "play"), "likes": ("like", "reaction"), "comments": ("comment",), "shares": ("share",), "saves": ("save",), "reach": ("reach",)}.items():
        for m in got:
            if any(w in f"{m.get('type')} {m.get('name')}".lower() for w in words) and "rate" not in str(m.get("name")).lower():
                out.setdefault(key, int(float(m.get("value") or 0)))
    return out
