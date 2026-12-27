"""Phone approval through a Telegram bot.

The morning run sends the finished reel to your Telegram with Approve / Skip buttons.
Later runs read your tap. Nothing is posted without an Approve while approval is on.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import requests

from . import state
from .config import DATA_DIR, Config, secret

log = logging.getLogger(__name__)


def _api(method: str, **kwargs):
    url = f"https://api.telegram.org/bot{secret('TELEGRAM_BOT_TOKEN')}/{method}"
    r = requests.post(url, timeout=120, **kwargs)
    r.raise_for_status()
    body = r.json()
    if not body.get("ok"):
        raise RuntimeError(f"Telegram {method} failed: {body}")
    return body["result"]


def notify(text: str) -> None:
    if not (secret("TELEGRAM_BOT_TOKEN") and secret("TELEGRAM_CHAT_ID")):
        log.info("Telegram not set up; message not sent: %s", text)
        return
    _api("sendMessage", data={"chat_id": secret("TELEGRAM_CHAT_ID"), "text": text})


def send_for_approval(post: dict, video: Path, all_posts: list[dict] = ()) -> None:
    """The video with its two buttons. A tap on ✅ posts it right away (see `listen`)."""
    older = [p for p in all_posts if p["status"] == "awaiting_approval" and p["id"] != post["id"]]
    also = "".join(f"\n• {p['video'].get('youtube_title') or p['plan']['topic']} ({p['id']})" for p in older[-3:])
    caption = (
        f"New video ({post['id']}): tap ✅ and it's posted right away.\n\n"
        f"{post['plan']['topic']} · {post['plan']['style']} · {post['video']['seconds']}s\n\n"
        + (f"Also still waiting for your ✅ or ⏭:{also}\n\n" if also else "")
        + f"Caption:\n{post['video']['caption']}"
    )[:1024]
    markup = {"inline_keyboard": [[
        {"text": "✅ Approve", "callback_data": f"approve:{post['id']}"},
        {"text": "⏭ Skip", "callback_data": f"skip:{post['id']}"},
    ]]}
    with open(video, "rb") as f:
        _api("sendVideo", data={
            "chat_id": secret("TELEGRAM_CHAT_ID"), "caption": caption,
            "reply_markup": json.dumps(markup), "supports_streaming": "true",
        }, files={"video": f})


def send_video(video: Path, caption: str) -> None:
    """Send a video with no buttons (used for test runs)."""
    with open(video, "rb") as f:
        _api("sendVideo", data={"chat_id": secret("TELEGRAM_CHAT_ID"), "caption": caption[:1024],
                                "supports_streaming": "true"}, files={"video": f})


def parse_updates(updates: list[dict], chat_id: str, latest_pending: str | None) -> dict[str, str]:
    """Map post_id -> "approve" | "skip" from button taps or typed replies in your chat."""
    decisions: dict[str, str] = {}
    for u in updates:
        cq = u.get("callback_query")
        if cq and str(cq.get("message", {}).get("chat", {}).get("id")) == str(chat_id):
            action, _, post_id = (cq.get("data") or "").partition(":")
            if action in ("approve", "skip") and post_id:
                decisions[post_id] = action
            continue
        msg = u.get("message")
        if msg and str(msg.get("chat", {}).get("id")) == str(chat_id) and latest_pending:
            text = (msg.get("text") or "").strip().lower()
            if text in ("approve", "approved", "yes", "y", "post", "post it", "👍", "✅"):
                decisions[latest_pending] = "approve"
            elif text in ("skip", "no", "n", "don't post", "dont post"):
                decisions[latest_pending] = "skip"
    return decisions


DECISIONS = DATA_DIR / "decisions"


def get_updates(offset: int | None, timeout: int) -> list[dict]:
    data = {"timeout": timeout, "allowed_updates": json.dumps(["message", "callback_query"])}
    if offset is not None:
        data["offset"] = offset
    return _api("getUpdates", data=data)


def save_decision(post_id: str, decision: str) -> None:
    """The listener writes each tap to its own file, so it never edits posts.json while another run does."""
    import datetime as dt
    DECISIONS.mkdir(parents=True, exist_ok=True)
    (DECISIONS / f"{post_id}.json").write_text(json.dumps(
        {"id": post_id, "decision": decision, "at": dt.datetime.now(dt.timezone.utc).isoformat()}) + "\n")


def apply_decision_files(all_posts: list[dict]) -> dict[str, str]:
    """Apply taps the listener saved, then remove the files. Returns what changed."""
    changed = {}
    for f in sorted(DECISIONS.glob("*.json")) if DECISIONS.exists() else []:
        try:
            d = json.loads(f.read_text())
        except ValueError:
            d = {}
        post = state.find_post(all_posts, d.get("id", ""))
        if post and post["status"] == "awaiting_approval" and d.get("decision") in ("approve", "skip"):
            post["status"] = "approved" if d["decision"] == "approve" else "skipped"
            post["approval"] = d["decision"]
            changed[post["id"]] = d["decision"]
        f.unlink()
    return changed


def mark_tapped(update: dict, label: str) -> None:
    """Answer a button tap at once and swap the buttons for a label, so the tap visibly landed."""
    cq = update.get("callback_query") or {}
    if not cq:
        return
    try:
        _api("answerCallbackQuery", data={"callback_query_id": cq["id"], "text": label})
    except Exception:
        pass
    msg = cq.get("message") or {}
    if msg.get("message_id"):
        try:
            _api("editMessageReplyMarkup", data={
                "chat_id": msg["chat"]["id"], "message_id": msg["message_id"],
                "reply_markup": json.dumps({"inline_keyboard": [[{"text": label, "callback_data": "done"}]]})})
        except Exception:
            pass


def read_decisions(all_posts: list[dict]) -> dict[str, str]:
    """Apply taps saved by the listener, plus any Telegram updates it hasn't read. Returns what changed.
    Taps the listener saved are already confirmed in Telegram; only the ones read here need a reply."""
    apply_decision_files(all_posts)
    if not (secret("TELEGRAM_BOT_TOKEN") and secret("TELEGRAM_CHAT_ID")):
        return {}
    tg = state.load_json("telegram.json", {"offset": 0})
    try:
        updates = get_updates(tg["offset"] or None, 0)
    except Exception as e:  # e.g. 409 while the listener is long-polling: it has the taps
        log.info("Telegram updates not read here (%s); the listener handles them.", e)
        return {}
    pending = [p for p in all_posts if p["status"] == "awaiting_approval"]
    latest = pending[-1]["id"] if pending else None
    decisions = parse_updates(updates, secret("TELEGRAM_CHAT_ID"), latest)

    for u in updates:
        if "callback_query" in u:
            action = (u["callback_query"].get("data") or "").partition(":")[0]
            mark_tapped(u, "✅ Approved, posting now" if action == "approve" else "⏭ Skipped" if action == "skip" else "Got it")
    if updates:
        tg["offset"] = updates[-1]["update_id"] + 1
        state.save_json("telegram.json", tg)

    changed = {}
    for post_id, decision in decisions.items():
        post = state.find_post(all_posts, post_id)
        if post and post["status"] == "awaiting_approval":
            post["status"] = "approved" if decision == "approve" else "skipped"
            post["approval"] = decision
            changed[post_id] = decision
    return changed


def goes_out_by_itself(post: dict, cfg: Config) -> str:
    about = (cfg.get("channels") or {}).get(post.get("channel")) or {}
    hours = ", ".join(f"{(h - 1) % 12 + 1}{'am' if h < 12 else 'pm'}" for h in sorted(about.get("post_hours") or cfg.get("post_hours") or [cfg["post_hour"]]))
    return f"New video made{' for ' + about['name'] if about else ''}: {post['video'].get('youtube_title') or post['plan']['topic']}\nIt posts by itself at the next free time ({hours}). You'll get the link."


def approval_required(all_posts: list[dict], cfg: Config) -> bool:
    """While True, every post waits for your Approve.

    mode auto_after: ask until the last N decided posts were all approved (no skips),
    where N = auto_after_approvals. One skip resets the count.
    """
    a = cfg.get("approval", {})
    mode = a.get("mode", "auto_after")
    if mode == "always":
        return True
    if mode == "never":
        return False
    needed = int(a.get("auto_after_approvals", 12))
    decided = [p for p in all_posts if p.get("approval") in ("approve", "skip")]
    streak = 0
    for p in reversed(decided):
        if p["approval"] != "approve":
            break
        streak += 1
    return streak < needed
