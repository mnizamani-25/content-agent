"""Reply agent, analytics agent, and lesson agent."""
from __future__ import annotations

import logging
import re
import statistics
from datetime import datetime, timedelta

from pydantic import BaseModel

from . import growth, llm, skills, state
from .config import Config, feature_ready
from .publishers import buffer, instagram, tiktok, youtube

log = logging.getLogger(__name__)


# ---------- replies ----------

class ReplyDecision(BaseModel):
    comment_id: str
    action: str  # "reply" or "ignore"
    reply: str  # the reply text, or "" when ignoring


class ReplyBatch(BaseModel):
    decisions: list[ReplyDecision]


REPLY_SYSTEM = """You reply to comments on a faceless educational/funny short-video channel, as the channel.
- Reply to genuine questions, thoughtful comments and positive comments. Short (under 25 words), warm, specific.
- If someone asks "is this real?" or doubts a fact, answer honestly using only the video's script and sources.
- Ignore spam, bots, hate, harassment, links, and anything that would need a long or risky answer
  (medical, legal, financial advice). Never argue. Never promise things. Never claim to be a human.
"""


def has_keyword(text: str, keyword: str) -> bool:
    return re.search(rf"\b{re.escape(keyword)}\b", text, re.IGNORECASE) is not None


def _platform_api(name: str):
    return {"instagram": instagram, "youtube": youtube}[name]


def run_replies(cfg: Config) -> int:
    rc = cfg["replies"]
    if not rc.get("enabled"):
        return 0
    all_posts = state.posts()
    cutoff = cfg.now() - timedelta(days=14)
    budget = int(rc.get("max_per_run", 20))
    sent = 0
    for post in all_posts:
        youtube.use(post.get("channel"))
        if post["status"] != "posted" or datetime.fromisoformat(post["posted_at"]) < cutoff:
            continue
        handled = set(post.setdefault("handled_comment_ids", []))
        for platform in ("instagram", "youtube"):
            pinfo = post.get("platforms", {}).get(platform)
            if not pinfo or not pinfo.get("id") or pinfo.get("via") or not feature_ready(platform) or budget <= 0:
                continue  # (Buffer posts for us but can't read comments)
            api = _platform_api(platform)
            try:
                new = [c for c in api.comments(pinfo["id"]) if c["id"] not in handled]
            except Exception as e:
                log.warning("Couldn't read %s comments: %s", platform, e)
                continue
            new = new[:budget]
            if not new:
                continue

            # Keyword comments on Instagram get the guide by DM, plus a short public reply.
            rest = []
            for c in new:
                if platform == "instagram" and rc.get("guide_url") and has_keyword(c["text"], rc["keyword"]):
                    try:
                        instagram.dm_commenter(c["id"], f"{rc['guide_message']}\n{rc['guide_url']}")
                        instagram.reply(c["id"], "Sent! Check your DMs 📩")
                        sent += 1
                    except Exception as e:
                        log.warning("Guide DM failed: %s", e)
                    handled.add(c["id"])
                else:
                    rest.append(c)

            if rest:
                script = "\n".join(s["narration"] for s in post.get("script", {}).get("scenes", []))
                prompt = f"Video script:\n{script}\n\nSources:\n{post.get('sources', [])}\n\nComments:\n" + "\n".join(
                    f"[{c['id']}] @{c['author']}: {c['text']}" for c in rest)
                batch = llm.ask(ReplyBatch, REPLY_SYSTEM + skills.section("replies"), prompt, model=cfg.model, effort="low", max_tokens=6000)
                for d in batch.decisions:
                    if d.action == "reply" and d.reply.strip():
                        try:
                            api.reply(d.comment_id, d.reply.strip())
                            sent += 1
                        except Exception as e:
                            log.warning("Reply failed: %s", e)
                for c in rest:
                    handled.add(c["id"])
            budget = int(rc.get("max_per_run", 20)) - sent
        post["handled_comment_ids"] = sorted(handled)
    state.save_posts(all_posts)
    log.info("Reply agent sent %d replies/DMs", sent)
    return sent


# ---------- analytics + hooks + lessons ----------

class NewHooks(BaseModel):
    hooks: list[str]  # 3 new hook lines to test, same pattern, different topics


class Lesson(BaseModel):
    lesson: str  # one sentence, a rule the strategy agent can follow, e.g. "Question hooks beat list hooks for you."
    evidence: str


def classify(views: int, normal: float | None, cfg: Config) -> str:
    if not normal:
        return "baseline"
    ratio = views / normal
    if ratio >= cfg["hit_multiplier"]:
        return "hit"
    if ratio <= cfg["flop_multiplier"]:
        return "flop"
    return "normal"


def collect_stats(post: dict) -> dict:
    out = {}
    for platform, pinfo in (post.get("platforms") or {}).items():
        api = buffer if pinfo.get("via") == "buffer" else {"instagram": instagram, "youtube": youtube, "tiktok": tiktok}[platform]
        if not pinfo.get("id") or not feature_ready("buffer" if api is buffer else platform):
            continue
        try:
            out[platform] = api.stats(pinfo["id"])
        except Exception as e:
            log.warning("%s stats failed: %s", platform, e)
    return out


def total_views(stats: dict) -> int:
    return sum(int(s.get("views") or 0) for s in stats.values())


def run_analytics(cfg: Config) -> list[dict]:
    all_posts = state.posts()
    now = cfg.now()
    done = []
    for post in all_posts:
        youtube.use(post.get("channel"))
        if post["status"] != "posted" or post.get("result"):
            continue
        if now - datetime.fromisoformat(post["posted_at"]) < timedelta(days=cfg["analytics_after_days"]):
            continue
        stats = collect_stats(post)
        if not stats:
            continue
        views = total_views(stats)
        earlier = [p["stats_total_views"] for p in all_posts if p.get("result") and p["id"] != post["id"] and p.get("channel") == post.get("channel")][-10:]
        normal = statistics.median(earlier) if len(earlier) >= 3 else None
        post["stats"] = stats
        post["stats_total_views"] = views
        yt = post.get("platforms", {}).get("youtube")
        if yt and yt.get("id") and feature_ready("youtube"):
            ret = youtube.retention(yt["id"], post["posted_at"][:10], now.date().isoformat())
            if ret:
                post["retention"] = ret
                stats["youtube_retention"] = ret
        post["normal_views"] = normal
        post["result"] = classify(views, normal, cfg)
        done.append(post)
        log.info("Analytics: %s -> %s (%d views, normal %s)", post["id"], post["result"], views, normal)

        plan = post["plan"]
        hooks = state.hook_bank()
        if post["result"] == "hit":
            hooks.append({"hook_text": plan["hook_line"], "pattern": plan["hook_pattern"], "topic": plan["topic"],
                          "niche": plan["niche"], "why_it_works": f"Our hit: {views:,} views vs normal {normal:,.0f}",
                          "source": "own_hit", "source_url": post["platforms"].get("instagram", {}).get("url"),
                          "status": "proven"})
            new = llm.ask(NewHooks, "You write short-video hooks." + skills.section("script"),
                          f"This hook pattern won for us: {plan['hook_pattern']}\nExample: {plan['hook_line']}\n"
                          f"Write 3 new hook lines with the same pattern for different topics in: "
                          f"{', '.join(n['name'] for n in cfg['niches'])}.", model=cfg.model, effort="low", max_tokens=3000)
            for h in new.hooks:
                hooks.append({"hook_text": h, "pattern": plan["hook_pattern"], "topic": "", "niche": "",
                              "why_it_works": "variant of an own hit", "source": "variant", "status": "testing"})
            state.save_hook_bank(hooks)
        elif post["result"] == "flop":
            ratio = views / normal if normal else 0
            lesson = llm.ask(Lesson, "You find the single most likely reason a short video underperformed. "
                                     "Compare it with the channel's hits. If youtube_retention is in the stats, find the point "
                                     "where most viewers left and say which scene was on screen then. "
                                     "Write one rule to follow next time." + skills.section("analytics"),
                             f"Flop ({ratio:.1f}x normal): {plan}\nScript: {post.get('script')}\nStats: {stats}\n\n"
                             f"Recent hits: {[p['plan'] for p in all_posts if p.get('result') == 'hit'][-5:]}",
                             model=cfg.model, effort="medium", max_tokens=3000)
            state.add_lesson(f"- **{post['date']}** ({ratio:.1f}x normal) {lesson.lesson} _Evidence: {lesson.evidence}_")

        cm = state.content_map()
        cm["topics"].append({"topic": plan["topic"], "niche": plan["niche"], "made_by_us": True,
                             "date": post["date"], "result": post["result"], "views": views})
        state.save_content_map(cm)
    state.save_posts(all_posts)
    return done


def left_during(script: dict, curve: dict) -> dict | None:
    """The tenth of the video where we lost the most viewers, and roughly what was being said (by counting words)."""
    points = sorted((int(k.rstrip("%")), v) for k, v in curve.items())
    drops = [(a[1] - b[1], a[0], b[0]) for a, b in zip(points, points[1:])]
    lines = [w for s in (script or {}).get("scenes") or [] for w in [s.get("narration") or ""] if w.strip()]
    if not drops or not lines or max(drops)[0] <= 0:
        return None
    lost, start, end = max(drops)
    total, at, said = sum(len(w.split()) for w in lines), 0, []
    for w in lines:
        n = len(w.split())
        if at / total * 100 < end and (at + n) / total * 100 > start:
            said.append(w)
        at += n
    return {"from": f"{start}%", "to": f"{end}%", "lost": round(lost, 2), "line": " / ".join(said)}


def refresh_numbers(cfg: Config) -> int:
    """Every run: views, likes and comments of our newest 50 videos, so the next script knows which one is taking off."""
    all_posts = state.posts()
    ours = {p["platforms"]["youtube"]["id"]: p for p in all_posts if p["status"] == "posted" and ((p.get("platforms") or {}).get("youtube") or {}).get("id")}
    if not ours or not feature_ready("youtube"):
        return 0
    youtube.use("")  # these numbers are public: any login can read them
    try:
        got = youtube.stats_many(list(ours)[-50:])
    except Exception as e:
        log.warning("No numbers this time: %s", str(e)[:200])
        return 0
    for i, numbers in got.items():
        if i in ours:
            ours[i]["numbers"] = numbers
    state.save_posts(all_posts)
    return len(got)


def refresh_retention(cfg: Config) -> int:
    """Once a day: how long people watch our videos of the last two weeks and where they leave, for the daily writer."""
    if not feature_ready("youtube"):
        return 0
    all_posts, today, n = state.posts(), cfg.now().date(), 0
    for post in all_posts:
        youtube.use(post.get("channel"))
        yt = (post.get("platforms") or {}).get("youtube") or {}
        if post["status"] != "posted" or not yt.get("id"):
            continue
        age = (cfg.now() - datetime.fromisoformat(post["posted_at"])).days
        if not 1 <= age <= 14 or post.get("retention_day") == today.isoformat():
            continue
        if ret := youtube.retention(yt["id"], post["posted_at"][:10], today.isoformat()):
            post["retention_day"] = today.isoformat()
            try:
                ret["views"] = youtube.stats(yt["id"])["views"]
            except Exception as e:
                log.warning("No view count for %s: %s", yt["id"], str(e)[:120])
            if left := left_during(post.get("script"), ret["curve"]):
                ret["most_left_during"] = left
            post["retention"] = ret
            n += 1
    state.save_posts(all_posts)
    log.info("Watch time: %d videos updated", n)
    return n


def weekly_report(cfg: Config) -> str:
    """Sunday evening: how the week went, on Telegram. Returns what it sent ("" when it isn't time, or nobody could be asked)."""
    from . import approval

    now, sent = cfg.now(), state.load_json("weekly.json", {})
    if now.weekday() != 6 or now.hour < 17 or sent.get("day") == now.date().isoformat() or not feature_ready("telegram"):
        return ""
    week = [p for p in state.posts() if p["status"] == "posted" and now - datetime.fromisoformat(p["posted_at"]) < timedelta(days=7)]
    seen = []
    for post in week:
        stats = collect_stats(post)
        if stats:
            seen.append((total_views(stats), sum(int(s.get("likes") or 0) for s in stats.values()), post))
    if week and not seen:
        log.warning("No numbers for the weekly report yet: the next run tries again")
        return ""
    seen.sort(key=lambda x: -x[0])
    views, likes = sum(x[0] for x in seen), sum(x[1] for x in seen)
    name = lambda p: (p.get("video") or {}).get("youtube_title") or p["plan"]["topic"]  # noqa: E731
    lines = [f"📊 Your week: {len(week)} videos, {views:,} views, {likes:,} likes"]
    for key, about in (cfg.get("channels") or {}).items():
        there = [x for x in seen if x[2].get("channel") == key]
        if there:
            lines.append(f"Of those, {about['name']}: {len(there)} videos, {sum(x[0] for x in there):,} views.")
    if sent.get("views"):
        lines.append(f"The week before had {sent['views']:,} views.")
    lines += ["", "Most watched:", *(f"{i}. {name(p)}: {v:,}" for i, (v, _, p) in enumerate(seen[:3], 1))] if seen else []
    if len(seen) > 3:
        lines += ["", f"Least watched: {name(seen[-1][2])}: {seen[-1][0]:,}"]
    if tactics := growth.by_tactic([p for p in state.posts() if not p.get("channel")]):
        lines += ["", "What gets likes and comments so far:", *tactics]
    learned = [v for v in skills.videos().values() if v.get("status") == "learned"]
    lines += ["", f"The agents have learned from {len(learned)} YouTube videos so far."]
    text = "\n".join(lines)
    approval.notify(text)
    state.save_json("weekly.json", {"day": now.date().isoformat(), "views": views, "videos": len(week)})
    return text


def campaign_milestones(cfg: Config) -> None:
    """Campaign videos: tell the owner when one passes 1,000 views (campaigns want a screen recording of that
    video's analytics then) and whether it meets the campaign's 1% like rate."""
    from . import approval

    if not feature_ready("youtube"):
        return
    all_posts = state.posts()
    changed = False
    for post in all_posts:
        yt = post.get("platforms", {}).get("youtube") or {}
        if post["status"] != "posted" or not post.get("campaign") or not yt.get("id") or post.get("campaign_proof_sent"):
            continue
        try:
            s = youtube.stats(yt["id"])
        except Exception as e:  # quota or a deleted video: try again next run
            log.warning("Stats for %s failed: %s", post["id"], e)
            continue
        if s["views"] < 1000:
            continue
        rate = s["likes"] / max(s["views"], 1)
        ok = rate >= 0.01
        approval.notify(
            f"📈 {post['video'].get('youtube_title') or post['id']} passed {s['views']:,} views ({post['campaign']}).\n"
            f"Likes: {s['likes']} = {rate:.1%} {'✅ meets the 1% rule' if ok else '❌ under 1%: the campaign would reject it, so wait'}.\n"
            + ("Now: open YouTube Studio on your phone → this video → Analytics, screen-record watch time, the views "
               "graph and viewer locations (video analytics, not the channel), submit the link on Content Rewards and "
               "send the recording to the campaign on Whop." if ok else ""))
        post["campaign_proof_sent"] = ok
        post["campaign_stats"] = s
        changed = True
    if changed:
        state.save_posts(all_posts)
