"""Where videos get posted: YouTube directly, TikTok and Instagram through Buffer (or directly with your own developer app)."""
from __future__ import annotations

from ..config import feature_ready

ORDER = ("youtube", "tiktok", "instagram")


def way(name: str) -> str:
    """How we post there: "direct", "buffer", or "" when it isn't connected. Asks Buffer, so it can raise."""
    from . import buffer

    direct = "direct" if feature_ready(name) else ""
    if name == "youtube" or (name == "instagram" and direct):  # Instagram's own way can also answer comments
        return direct
    return "buffer" if buffer.connected(name) else direct


def publish(name: str, how: str, video, about: dict, cfg) -> dict:
    """about: the post's "video" entry (caption, youtube_title, cover_ms). Returns {id, url}."""
    from . import buffer, instagram, tiktok, youtube

    if how == "buffer":
        return buffer.publish(name, video, about["caption"], about["cover_ms"])
    if name == "youtube":
        return youtube.publish(video, about["youtube_title"], about["caption"], category=youtube.COMEDY if about.get("comedy", True) else youtube.TECH)
    if name == "instagram":
        return instagram.publish(video, about["caption"], about["cover_ms"])
    return tiktok.publish(video, about["caption"], about["cover_ms"], cfg.get("tiktok_privacy", "SELF_ONLY"))
