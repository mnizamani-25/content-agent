"""What works on our own channel: which videos won (make more of those at once), and which tactic gets people to watch, like and
comment. Every video tries exactly one tactic, so after a few weeks the numbers can tell them apart."""
from __future__ import annotations

import statistics
from datetime import datetime

SHOWN = 50  # with fewer views YouTube never really showed it: that says nothing about the video
WINNER = 1.5  # times our usual number of views
FOLLOW_UPS = 2  # new episodes per winner

TACTICS = {
    "guess": "Make them guess. In the first two seconds, words on screen give the viewer a choice with two or three clear answers (\"WHO PAYS? "
             "1 mom  2 kid\", \"HOW MANY FORMS? 3, 30 or 300\"). The story makes the wrong answer look right, and the answer only comes in the last scene. "
             "first_comment: ask who guessed right.",
    "duck": "The hidden duck. One small `duck` stands at the edge of ONE scene, in plain sight but never in the way of the joke, a face or the words. "
            "Nobody in the video mentions it or looks at it. Check on the storyboard that a sharp eye can find it. "
            "first_comment: there's a duck in this video, at which second?",
    "sides": "Pick a side. Both characters are a little bit right, and the ending doesn't say who won. first_comment: \"Team mom or team kid?\" "
             "(with the two people of this story).",
    "battery": "The robot asks. In the last silent look the robot (or a tablet or board, when it isn't in the story) has a sign LIKE = 1% BATTERY. Not a word about it. "
               "first_comment: a line in the robot's own voice about how tired it is.",
    "none": "No tactic: just the story, so we know what the others add. first_comment: an easy question about the story.",
}


def _views(post: dict) -> int:
    return int((post.get("numbers") or {}).get("views") or 0)


def _title(post: dict) -> str:
    return (post.get("video") or {}).get("youtube_title") or (post.get("plan") or {}).get("topic") or post["id"]


def next_tactic(posts: list[dict]) -> str:
    """The one we've used least so far; of those, the one we haven't seen for the longest time."""
    used = [p.get("tactic") for p in posts if p.get("status") != "dry_run" and p.get("tactic") in TACTICS]
    last = {t: max((i for i, u in enumerate(used) if u == t), default=-1) for t in TACTICS}
    return min(TACTICS, key=lambda t: (used.count(t), last[t]))


def usual(posts: list[dict]) -> float | None:
    """The views a video of ours normally gets (the middle one), once there are five that were really shown."""
    seen = [_views(p) for p in posts if p.get("status") == "posted" and _views(p) >= SHOWN][-20:]
    return statistics.median(seen) if len(seen) >= 5 else None


def winners(posts: list[dict], now: datetime, days: int = 7) -> list[dict]:
    """Videos of the last week that did much better than usual and don't have their two follow-ups yet, the best one first."""
    normal, out = usual(posts), []
    for p in posts:
        if not normal or p.get("status") != "posted" or _views(p) < WINNER * normal or (now - datetime.fromisoformat(p["posted_at"])).days >= days:
            continue
        made = sum(q.get("follow_up_of") == p["id"] and q.get("status") not in ("dry_run", "failed") for q in posts)
        if made < FOLLOW_UPS:
            out.append(p | {"times": round(_views(p) / normal, 1), "follow_ups_made": made})
    return sorted(out, key=lambda p: -_views(p))


def by_tactic(posts: list[dict]) -> list[str]:
    """How the tactics compare: likes and comments for every 1,000 views, and how much people watch."""
    lines = []
    for t in TACTICS:
        group = [p for p in posts if p.get("tactic") == t and p.get("status") == "posted" and _views(p) >= SHOWN]
        if not group:
            continue
        views, watched = sum(map(_views, group)), [p["retention"]["average_percent_viewed"] for p in group if (p.get("retention") or {}).get("average_percent_viewed")]
        rate = lambda k: 1000 * sum(int(p["numbers"].get(k) or 0) for p in group) / views  # noqa: B023,E731
        lines.append(f"{t}: {len(group)} videos, {rate('likes'):.1f} likes and {rate('comments'):.1f} comments per 1,000 views"
                     + (f", {statistics.mean(watched):.0f}% watched" if watched else ""))
    return lines


def openings(posts: list[dict]) -> list[str]:
    """Our first scenes, from the one most people stayed for to the one most people swiped away."""
    seen = []
    for p in posts:
        stayed, scenes = (p.get("retention") or {}).get("stayed_past_the_start"), (p.get("script") or {}).get("scenes") or []
        if stayed and scenes:
            head = (scenes[0].get("visual") or {}).get("headline", "")
            seen.append((int(stayed.rstrip("%")), f'{stayed} stayed, {_views(p):,} views: on screen "{head}", said "{scenes[0].get("narration", "")}"'))
    return [line for _, line in sorted(seen, reverse=True)]


def section(posts: list[dict], now: datetime) -> str:
    """The part of the daily brief about our own winners and today's tactic."""
    out, normal = [], usual(posts)
    if won := winners(posts, now):
        w = won[0]
        out.append(f"**Make a follow-up today** (unless the owner picked a topic): \"{_title(w)}\" got {_views(w):,} views, {w['times']} times our usual. Same show, same "
                   f"characters and the same kind of joke, in a NEW situation with a new ending: never the same story again. Put \"{w['id']}\" in `follow_up_of`. What was said in it: "
                   + " / ".join(s.get("narration", "") for s in (w.get("script") or {}).get("scenes") or []))
    else:
        best = sorted((p for p in posts if p.get("status") == "posted" and _views(p) >= SHOWN), key=lambda p: -_views(p))[:3]
        if best:
            out.append("No runaway winner to follow up right now. Our best so far, for their kind of joke: "
                       + "; ".join(f"\"{_title(p)}\" ({_views(p):,} views, {(p.get('video') or {}).get('seconds')} s)" for p in best))
    if normal:
        out.append(f"Our usual video gets {normal:,.0f} views.")
    if len(lines := openings(posts)) >= 3:
        lines = lines if len(lines) <= 8 else [*lines[:5], *lines[-3:]]
        out.append("**The first two seconds decide how many people YouTube shows it to.** How many stayed instead of swiping away, best first. Write yours like the ones at the top:\n"
                   + "\n".join("- " + x for x in lines))
    tactic = next_tactic(posts)
    out.append(f"**Today's tactic is `{tactic}`** (put that word in `tactic`, and use only this one, so we can compare them): {TACTICS[tactic]}\n"
               "It serves the joke. If it would spoil this story, use `none` and say so in `why`. `first_comment` is what the channel writes under the video: "
               "one short, friendly line with a question that takes two seconds to answer. Every video gets one (the owner likes them). Never beg, never promise anything, never pretend to be a viewer.")
    if lines := by_tactic(posts):
        out.append("The tactics so far (small numbers: a trend, no proof):\n" + "\n".join("- " + x for x in lines))
    return "\n\n".join(out)
