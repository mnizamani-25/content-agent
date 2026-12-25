"""Setup check: tests each service whose secrets are present with one small, read-only call.

Never prints secret values.
"""
from __future__ import annotations

import requests

from .config import REQUIRED, Config, feature_ready, missing, secret


def _claude(cfg: Config) -> str:
    import anthropic

    resp = anthropic.Anthropic().messages.create(
        model=cfg.model, max_tokens=2000, output_config={"effort": "low"},
        messages=[{"role": "user", "content": "Reply with just the word: ready"}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return f"model {resp.model} answered '{text[:20]}'"


def _video(cfg: Config) -> str:
    import tempfile
    from pathlib import Path

    from . import render, scenes, tts
    from .scenes import SceneVisual

    v = tts.preset(cfg, None)
    samples = tts.speak("Ready to make videos.", v.get("voice", tts.FALLBACK_VOICE), v.get("speed", 1.1))
    with tempfile.TemporaryDirectory() as d:
        page = scenes.scene_html(SceneVisual(layout="title", headline="Setup *works*", icon="✅"), cfg["themes"][0], [], 1.0, 0, 1)
        render.render([(page, 0.5)], Path(d) / "t.mp4")
    return f"free voice + animation renderer working ({len(samples) / tts.SAMPLE_RATE:.1f}s test line), no credits needed"


def _research(cfg: Config) -> str:
    r = requests.get("https://api.apify.com/v2/users/me", headers={"Authorization": f"Bearer {secret('APIFY_TOKEN')}"}, timeout=30)
    r.raise_for_status()
    return f"signed in as {r.json()['data'].get('username')}"


def _telegram(cfg: Config) -> str:
    from . import approval

    approval.notify("✅ content-agent is connected. Your daily reels will arrive here for approval.")
    return "test message sent to your Telegram"


def _instagram(cfg: Config) -> str:
    from .publishers import instagram

    me = instagram._get(secret("IG_USER_ID"), fields="username,media_count")
    return f"@{me.get('username')} ({me.get('media_count')} posts)"


def _youtube(cfg: Config) -> str:
    from .publishers import youtube

    ch = youtube._service().channels().list(part="snippet", mine=True).execute()
    items = ch.get("items", [])
    if not items:
        return "signed in, but no channel on this Google account"
    ups = youtube.recent_uploads(days=14)
    twice = [u for u in ups if [x["title"] for x in ups].count(u["title"]) > 1]
    note = "; ".join(f"{u['title']} {u['url']} ({youtube.stats(u['id']).get('views', '?')} views)" for u in twice)
    return f"channel: {items[0]['snippet']['title']}, {len(ups)} uploads in 14 days" + (f". TWICE ON THE CHANNEL: {note}" if twice else "")


def _tiktok(cfg: Config) -> str:
    from .publishers import tiktok

    info = tiktok._post("post/publish/creator_info/query/", {})
    return f"@{info.get('creator_username')} (allowed privacy: {', '.join(info.get('privacy_level_options', []))})"


def _subscription(cfg: Config) -> str:
    return "token saved; the daily video run uses your Claude plan (no API credits)"


def _gemini(cfg: Config) -> str:
    import requests

    r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                     headers={"x-goog-api-key": secret("GEMINI_API_KEY")}, timeout=30)
    r.raise_for_status()
    return f"free key works ({len(r.json().get('models', []))} models); research will watch the top Shorts"


CHECKS = {"subscription": _subscription, "gemini": _gemini, "claude": _claude, "video": _video, "research": _research, "telegram": _telegram,
          "instagram": _instagram, "youtube": _youtube, "tiktok": _tiktok}


def run(cfg: Config, only: str = "") -> int:
    failures = 0
    for feature in [only] if only else REQUIRED:
        if not feature_ready(feature):
            note = {"research": "  (optional, paid; YouTube research is free)",
                    "claude": "  (only for comment replies and analytics)",
                    "gemini": "  (optional, free at aistudio.google.com)"}.get(feature, "")
            print(f"⬜ {feature:12s} not set up yet (needs {', '.join(missing(feature))}){note}")
            continue
        try:
            print(f"✅ {feature:12s} {CHECKS[feature](cfg)}")
        except Exception as e:
            failures += 1
            msg = str(e).replace("\n", " ")[:300]
            print(f"❌ {feature:12s} secret is set but the check failed: {type(e).__name__}: {msg}")
    accounts = [a for a in cfg["research_accounts"] if not a.startswith("replace_me")]
    print(f"\nYouTube research queries: {len(cfg.get('research_queries', []))}, Instagram research accounts: {len(accounts)}")
    print(f"Time zone: {cfg['timezone']}, posting at {cfg['post_hour']}:00")
    return 1 if failures else 0
