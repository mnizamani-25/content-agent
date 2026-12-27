"""Setup check: tests each service whose secrets are present with one small, read-only call.

Never prints secret values.
"""
from __future__ import annotations

import requests
from pydantic import BaseModel

from . import llm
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
    """Every channel we're signed in to. Two logins for one channel is a mistake: the videos would land in the wrong place."""
    from .publishers import youtube

    others = cfg.get("channels") or {}
    out, ids = [], {}
    for key in ["", *others]:
        if key and not youtube.signed_in(key):
            out.append(f"{others[key]['name']}: login not saved yet ({youtube.token_name(key)})")
            continue
        youtube.use(key)
        try:
            text, channel = _one_channel(youtube)
        finally:
            youtube.use("")
        if channel and channel in ids:
            raise RuntimeError(f"{youtube.token_name(key)} is a login for the same channel as {youtube.token_name(ids[channel])}: sign in again and pick {others[key]['name']}")
        ids[channel] = key
        out.append(text)
    return "; ".join(out)


def _one_channel(youtube) -> tuple[str, str]:
    ch = youtube._service().channels().list(part="snippet", mine=True).execute()
    items = ch.get("items", [])
    if not items:
        return "signed in, but no channel on this Google account", ""
    ups = youtube.recent_uploads(days=14)
    twice = [u for u in ups if [x["title"] for x in ups].count(u["title"]) > 1]
    note = "; ".join(f"{u['title']} {u['url']} ({youtube.stats(u['id']).get('views', '?')} views)" for u in twice)
    return f"channel: {items[0]['snippet']['title']}, {len(ups)} uploads in 14 days" + (f". TWICE ON THE CHANNEL: {note}" if twice else ""), items[0]["id"]


def _tiktok(cfg: Config) -> str:
    from .publishers import tiktok

    info = tiktok._post("post/publish/creator_info/query/", {})
    return f"@{info.get('creator_username')} (allowed privacy: {', '.join(info.get('privacy_level_options', []))})"


def _subscription(cfg: Config) -> str:
    class Hello(BaseModel):
        ok: bool

    llm._ask_on_plan(Hello, "You're a doorbell. Whatever anyone says, answer ok: true.", "Ding dong!", "haiku", "low")  # the smallest question there is
    return "answers: videos, learning, replies and analytics all use your Claude plan, never API credits"


def _gemini(cfg: Config) -> str:
    import requests

    r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                     headers={"x-goog-api-key": secret("GEMINI_API_KEY")}, timeout=30)
    r.raise_for_status()
    return "free key works: voices that act, and watching the top Shorts. It stays free as long as no billing is set up for it in Google AI Studio"


def _buffer(cfg: Config) -> str:
    from .publishers import buffer

    got = buffer.accounts()
    out = [f"{name}: @{a['name']}" + (f" can't post yet, {a['problem']}" if a["problem"] else " ready") for name, a in got.items()]
    out += [f"{name}: not connected in Buffer yet (Channels -> Connect)" for name in buffer.SERVICES if name not in got]
    if any(a["problem"] for a in got.values()) or not got:
        raise RuntimeError("the key works, but " + "; ".join(out))
    return "; ".join(out)


CHECKS = {"subscription": _subscription, "gemini": _gemini, "claude": _claude, "video": _video, "research": _research, "telegram": _telegram,
          "youtube": _youtube, "buffer": _buffer, "instagram": _instagram, "tiktok": _tiktok}


def run(cfg: Config, only: str = "") -> int:
    failures = 0
    for feature in [only] if only else REQUIRED:
        if not feature_ready(feature):
            if feature in ("claude", "research") and not only:
                continue  # paid extras that nothing here needs
            note = {"gemini": "  (free at aistudio.google.com)", "buffer": "  (free, posts to Instagram and TikTok)",
                    "instagram": "  (only without Buffer)", "tiktok": "  (only without Buffer)"}.get(feature, "")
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
