"""The daily run on your Claude subscription (Claude Code in GitHub Actions).

    python -m content_agent brief  [--dry-run] [--topic "..."]
        Writes media/brief.md: everything Claude Code needs to plan and write today's video.
    (Claude Code then writes media/<id>.json and media/<id>.post.json, and looks at a storyboard of it.)
    python -m content_agent hand-over
        Checks Claude's files. The studio (.github/workflows/film.yml) then turns the script into the video.
    python -m content_agent finish
        Saves today's post and sends the video to Telegram for approval.

None of these call the Claude API, so the daily video uses no API credits.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
from datetime import timedelta
from pathlib import Path

from pydantic import BaseModel, ValidationError

from . import approval, growth, research, skills, state, video
from .config import MEDIA_DIR, Config, feature_ready
from .script import Script, instructions
from .strategy import SYSTEM as STRATEGY_RULES
from .strategy import Plan
from .publishers import youtube
from .studio import director

log = logging.getLogger(__name__)

INSPIRATION_CHARS = 44000
BRIEF = MEDIA_DIR / "brief.md"
TODAY = MEDIA_DIR / "today.json"  # {"post_id", "dry_run", "topic"}, shared by brief and finish


class PostDetails(Plan):
    """What Claude Code writes to media/<id>.post.json: the plan, the packaging and the sources."""

    caption: str  # 1-3 short lines, ends with the call to action
    hashtags: list[str]  # 3-6, without '#'
    youtube_title: str  # under 90 characters
    sources: list[str]  # a URL for every factual claim
    tactic: str = ""  # the one from the brief this video tries (growth.py)
    first_comment: str = ""  # what the channel writes under the video
    follow_up_of: str = ""  # the id of our own video this is a new episode of
    campaign: str = ""  # the campaign's name if this video is for one (from the brief's campaigns list)


def _env(name: str, value: str) -> None:
    for var in ("GITHUB_ENV", "GITHUB_OUTPUT"):
        if os.environ.get(var):
            with open(os.environ[var], "a") as f:
                f.write(f"{name}={value}\n" if var == "GITHUB_ENV" else f"{name.lower()}={value}\n")


def spares(posts: list[dict], now) -> list[dict]:
    """The spare videos we can still use, oldest first. GitHub keeps the files for 30 days."""
    return [p for p in posts if p["status"] == "spare" and p["date"] >= (now - timedelta(days=27)).date().isoformat()]


def post_id_for(cfg: Config, dry_run: bool, extra: bool = False, channel: str = "") -> str | None:
    """Today's post id, or None if today's real reel already exists (unless extra: then today-2, today-3...)."""
    day = cfg.now().date().isoformat()
    today = day + (f"-{channel}" if channel else "")
    if dry_run:
        return f"{today}-test-{cfg.now():%H%M}"
    taken = {p["id"] for p in state.posts() if p["date"] == day and (p.get("channel") or "") == channel and p["status"] not in ("failed", "dry_run", "spare") and not p.get("was_spare")}
    if not taken:
        return today
    if not extra:
        return None
    n = 2
    while f"{today}-{n}" in taken:
        n += 1
    return f"{today}-{n}"


def _research(cfg: Config) -> list[dict]:
    if not feature_ready("youtube"):
        return []
    try:
        return [{k: r[k] for k in ("account", "url", "views", "account_median", "ratio", "caption")}
                for r in research.youtube_outliers(cfg)]
    except Exception as e:  # research failing shouldn't stop today's video
        log.warning("YouTube research failed: %s", e)
        return []


def _inspiration() -> str:
    """What our studies of popular Shorts found. The summaries always fit; lessons from single Shorts fill what's left."""
    def read(name: str) -> str:
        path = state.DATA_DIR / name
        return "\n".join(x for x in path.read_text().splitlines() if not x.startswith("|")).strip() if path.exists() else ""

    summaries, lessons, critique = [read("playbook.md")], "", ""
    for name in ("reels.md", "trending.md"):  # the newest study first: only its critique still fits how our videos look now
        popular, _, rest = read(name).partition("\n## Lessons from each\n")
        rest, ours, said = rest.partition("\n## Our video vs the top Shorts")
        summaries.append(popular if critique else popular + ours + said)
        critique, lessons = critique or said, lessons + rest + "\n"
    out = "\n\n".join(x for x in (*summaries, read("inspiration.md")) if x)
    for line in lessons.splitlines():
        if line and len(out) + len(line) < INSPIRATION_CHARS:
            out += "\n" + line
    return out or "(not made yet: run the 'Study popular Shorts' workflow)"


def _own_rules(channel: str, about: dict) -> str:
    """What's different when the video isn't for the main channel."""
    if not channel:
        return ""
    return f"""
## 0. This video is for our channel {about["name"]}, not for the main one
These rules beat everything below that says something else: our usual shows, niches, funny days and the mix of formats don't count here.
{(state.DATA_DIR / "channels" / f"{channel}.md").read_text()}
"""


def brief(cfg: Config, dry_run: bool, topic: str | None, extra: bool = False, ready: str | None = None, spare: bool = False, channel: str = "") -> int:
    """Writes today's brief for Claude. With `ready` (a finished script, its .post.json beside it) there's nothing left to write."""
    other = (cfg.get("channels") or {}).get(channel) or {}
    if channel and not other:
        raise SystemExit(f"config.yaml has no channel called {channel}")
    if other and not dry_run and not (other.get("active") and youtube.signed_in(channel)):
        log.info("%s isn't switched on yet: nothing to make.", other["name"])
        _env("SKIP", "true")
        return 0
    if spare and len(spares(state.posts(), cfg.now())) >= cfg.get("spare_videos", 0):
        log.info("There are enough spare videos.")
        _env("SKIP", "true")
        return 0
    post_id = f"{cfg.now():%Y-%m-%d}-spare-{cfg.now():%H%M}" if spare else post_id_for(cfg, dry_run, extra or bool(ready), channel)
    if not post_id:
        log.info("Today's reel already exists; nothing to do.")
        _env("SKIP", "true")
        return 0
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    TODAY.write_text(json.dumps({"post_id": post_id, "dry_run": dry_run, "topic": topic or "", "spare": spare, "channel": channel}))
    _env("POST_ID", post_id)
    if ready:
        for ending in (".json", ".post.json"):
            src = Path(ready).with_suffix(ending)
            if not src.is_file():
                raise SystemExit(f"{src} isn't in the repo. A finished script needs both files: x.json and x.post.json.")
            shutil.copy(src, MEDIA_DIR / f"{post_id}{ending}")
        log.info("%s is filmed as post %s", ready, post_id)
        return 0

    now = cfg.now()
    funny = now.strftime("%a").lower() in [d.lower()[:3] for d in cfg.get("funny_days", [])]
    keyword, guide = cfg["replies"]["keyword"], bool(cfg["replies"].get("guide_url"))
    ours = [p for p in state.posts() if (p.get("channel") or "") == channel]
    recent = [
        {"date": p.get("date"), "topic": p.get("plan", {}).get("topic"), "niche": p.get("plan", {}).get("niche"),
         "style": p.get("plan", {}).get("style"), "hook": p.get("plan", {}).get("hook_pattern"), "result": p.get("result")}
        | ({"test_video": True} if p.get("status") == "dry_run" else {})
        | ({"retention": p["retention"]} if p.get("retention") else {})
        | ({"numbers": p["numbers"]} if p.get("numbers") else {})
        for p in ours[-14:]
    ]
    outliers = _research(cfg)
    watched = research.watch_outliers(cfg, outliers)
    cta = (f'End the caption with: Comment "{keyword}" and I\'ll DM you the guide.' if guide
           else "End the caption with a short call to follow.")
    j = lambda x: json.dumps(x, indent=1, ensure_ascii=False)  # noqa: E731

    BRIEF.write_text(f"""# Today's video brief

Post id: **{post_id}**{"  (test run)" if dry_run else ""}
Today: {now:%A %B %d, %Y}. Funny day: {"YES: make it a comedic skit" if funny else "no"}.
{f"The owner picked today's topic: **{topic}**. Plan the video around it." if topic else "Pick today's topic yourself."}
{"**This is a SPARE video**: it goes out some day in the next weeks, when a daily one fails. Nothing in it may get old: no season, holiday, date, news or episode number, and it isn't a follow-up. This beats what other parts of the brief say about this week." if spare else ""}

Channel: **{(other or cfg.get("channel", {})).get("name", "")}**. Personality: {(other or cfg.get("channel", {})).get("personality", "")}
{_own_rules(channel, other)}
## 1. Plan (strategy)
{STRATEGY_RULES}{skills.section("strategy", "research", "business", "trading")}
Niches (name, weight, description):
{j(cfg["niches"])}

Themes to choose from (the `style` field): {", ".join(t["name"] for t in cfg["themes"])}

Our own winners, and today's tactic for likes, comments and watch time:
{growth.section(ours, now)}

Our last 14 videos (don't repeat a topic; balance niches; rotate themes):
{j(recent) if recent else "(none yet)"}

Content map (topics that won elsewhere, and ours):
{j(state.content_map()["topics"][-60:])}

Hook bank (prefer "proven"; sometimes try a "testing" one):
{j(state.hook_bank()[-60:])}

Lessons from our flops (follow all of them):
{state.lessons() or "(none yet)"}

Today's research, YouTube Shorts beating their channel's average (ratio = views / channel average):
{j(outliers) if outliers else "(YouTube isn't connected yet: search the web for what's trending in these niches this week)"}

What the top Shorts actually do (an AI watched them; copy the FORMAT, never their content or characters):
{j(watched) if watched else "(not available today)"}

Playbook from studying the most popular Shorts in our styles (data/inspiration.md; ideas there are ours to use):
{_inspiration()}

## 1b. Paid campaigns we've joined
When today's topic is for a campaign (the owner's topic says so, or you pick one: at most every other day),
follow its format and rules exactly, put its caption_must_include text in the caption, set the script's
`soundtrack` to its sound_url, and set `campaign` in the .post.json to the campaign's name.
{j(cfg.get("campaigns") or []) if cfg.get("campaigns") else "(none)"}

## 2. Script
{instructions(cfg)}
## 2b. Voice
Set the script's `voice` field to one of these names, matching the video's mood (vary it between days):
{chr(10).join(f"- `{v['name']}`: {v.get('use_for', '')}" for v in cfg.get("voices", []))}

## 3. Packaging
Caption: 1-3 short lines, at most 2 emojis, no hashtag spam. {cta}
Hashtags: 3-6, without '#'. YouTube title: under 90 characters.
{skills.section("packaging")}""")
    log.info("Brief written to %s for post %s", BRIEF, post_id)
    return 0


def _read(path: Path, model: type[BaseModel]):
    if not path.exists():
        raise SystemExit(f"Claude didn't write {path}")
    try:
        return model.model_validate_json(path.read_text())
    except ValidationError as e:
        raise SystemExit(f"{path} isn't valid: {e}")


def weak_start(script: Script) -> str:
    """What's missing for a stranger to stay past the first two seconds, in words for the writer; "" when nothing is."""
    first = script.scenes[0]
    if script.soundtrack or first.visual.layout not in ("skit3d", "cutaway"):
        return ""
    title, line = first.visual.headline.replace("*", "").split(), re.sub(r"\[[^\]]*\]", "", first.narration).replace("*", "").split()
    if not 2 <= len(title) <= 8:
        return f"The hook: the first scene needs a `headline` of 3 to 6 words that makes a stranger ask \"what happens now?\" (it has {len(title)} words)."
    if re.search(r"#\s*\d", first.visual.headline):
        return "The hook: a show's number says nothing to a stranger. Put it in `series`, and in the `headline` what's going wrong."
    if not line or len(line) > 8:
        return f"The hook: somebody has to say something in the first scene, and it has to be out within two seconds: at most 8 words (it has {len(line)})."
    if not 2 <= len(script.ask.split()) <= 6:
        return "Fill in the script's `ask`: a question of 2 to 5 words about this story that people can answer in one word."
    return ""


def hand_over(cfg: Config, final: bool = False) -> int:
    """Checks what Claude wrote, and tells the studio's computers which video to film.

    A fix nobody looked at may have broken something else, so Claude has to see the script as it is now on a storyboard.
    final: the workflow's own check afterwards, when it's too late to ask for that."""
    today = json.loads(TODAY.read_text())
    post_id = today["post_id"]
    script: Script = _read(MEDIA_DIR / f"{post_id}.json", Script)
    details: PostDetails = _read(MEDIA_DIR / f"{post_id}.post.json", PostDetails)
    if not final and (weak := weak_start(script)):
        raise SystemExit(weak)
    if not final and not details.first_comment.strip():
        raise SystemExit("Fill in `first_comment` in the .post.json: the friendly question our channel writes under the video. Every video gets one.")
    board = MEDIA_DIR / f"{post_id}-board-1.jpg"
    if not board.exists() or board.stat().st_mtime < (MEDIA_DIR / f"{post_id}.json").stat().st_mtime:
        unseen = "The script changed after its last storyboard. Make a new storyboard, look at every picture, and then hand over."
        if not final:
            raise SystemExit(unseen)
        log.warning(unseen)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"id={post_id}\ntheme={video.theme_for(cfg, details.style)['name']}\n")
    log.info("Both files are fine: %s is ready for the studio.", post_id)
    return 0


def _renumber(old: str, day: str, taken: set[str]) -> str:
    n = 2
    while f"{day}-{n}" in taken:
        n += 1
    new = f"{day}-{n}"
    for name in ("{}.mp4", "{}.json", "{}.post.json", "work-{}"):
        if (MEDIA_DIR / name.format(old)).exists():
            (MEDIA_DIR / name.format(old)).rename(MEDIA_DIR / name.format(new))
    _env("POST_ID", new)  # the steps after this one keep the video under its new number
    log.info("%s is taken by another video, so this one is %s", old, new)
    return new


def finish(cfg: Config) -> int:
    if not TODAY.exists():
        log.info("No brief for today; nothing to finish.")
        return 0
    today = json.loads(TODAY.read_text())
    post_id, dry_run = today["post_id"], today["dry_run"]
    script: Script = _read(MEDIA_DIR / f"{post_id}.json", Script)
    details: PostDetails = _read(MEDIA_DIR / f"{post_id}.post.json", PostDetails)

    all_posts = state.posts()
    same = next((p for p in all_posts if p["id"] == post_id), None)
    if same and same["artifact"]["run_id"] == os.environ.get("GITHUB_RUN_ID", "-"):
        log.info("%s was saved the first time this ran; not saving it twice.", post_id)
        return 0
    if same:  # this video was held up, and a later one took its number
        post_id = _renumber(post_id, cfg.now().date().isoformat() + (f"-{today['channel']}" if today.get("channel") else ""), {p["id"] for p in all_posts})

    out = MEDIA_DIR / f"{post_id}.mp4"
    work = MEDIA_DIR / f"work-{post_id}"
    timeline_file = work / "timeline.json"
    script_file = MEDIA_DIR / f"{post_id}.json"
    made_from = work / "made_from.txt"
    fresh = out.exists() and timeline_file.exists() and made_from.exists() and made_from.read_text() == director.fingerprint(script_file)
    if fresh:
        timeline = json.loads(timeline_file.read_text())
    else:  # the studio didn't film this exact script, so make it here
        log.info("Rendering %s", out)
        timeline = video.build(script, video.theme_for(cfg, details.style), cfg, work, out)

    needs_ok = approval.approval_required(all_posts, cfg)
    tags = " ".join("#" + h.lstrip("#") for h in details.hashtags)
    plan = Plan(**{k: getattr(details, k) for k in Plan.model_fields})
    post = {
        "id": post_id,
        "date": cfg.now().date().isoformat(),
        "status": "dry_run" if dry_run else "spare" if today.get("spare") else ("awaiting_approval" if needs_ok else "approved"),
        "approval": None if needs_ok else "auto",
        "made_with": "claude-subscription",
        "plan": plan.model_dump(),
        "script": script.model_dump(),
        "sources": details.sources,
        "campaign": details.campaign,
        "tactic": details.tactic,
        "first_comment": details.first_comment,
        "follow_up_of": details.follow_up_of,
        "video": {
            "seconds": round(video.duration_of(out), 1),
            "theme": video.theme_for(cfg, details.style)["name"],
            "cover_ms": video.cover_ms(timeline),
            "caption": f"{details.caption}\n\n{tags}",
            "youtube_title": details.youtube_title[:100],
        },
        "artifact": {"run_id": os.environ.get("GITHUB_RUN_ID"), "name": f"reel-{post_id}"},
        "platforms": {},
    }
    if today.get("channel"):
        post["channel"] = today["channel"]
    all_posts.append(post)
    state.save_posts(all_posts)

    if dry_run:
        log.info("Test run: video at %s", out)
        if feature_ready("telegram"):
            approval.send_video(out, f"🧪 Test video (made on your Claude subscription, won't be posted)\n\n"
                                     f"{plan.topic} · {details.style} · {post['video']['seconds']}s\n\n"
                                     f"Caption:\n{post['video']['caption']}")
    elif post["status"] == "spare":
        log.info("Kept as a spare video: %s", plan.topic)
    elif needs_ok:
        if feature_ready("telegram"):
            approval.send_for_approval(post, out, all_posts)
        else:
            log.warning("Approval is required but Telegram isn't set up; the reel won't post until you approve it.")
    else:
        approval.notify(approval.goes_out_by_itself(post, cfg))
    return 0
