"""Command line entry point.

    python -m content_agent brief     # daily run on your Claude subscription: write today's brief
    python -m content_agent hand-over #   ...then, after Claude Code wrote the script: check it for the studio
    python -m content_agent finish    #   ...and when it's filmed: save it, send it for approval
    python -m content_agent create    # same daily run on a paid API key instead: research -> strategy -> script -> fact check -> video -> approval
    python -m content_agent post      # at post time: publish today's approved reel
    python -m content_agent engage    # read approvals, reply to comments, run analytics
    python -m content_agent status    # show which features are set up
    python -m content_agent check     # test each connected service with a small call
    python -m content_agent render --script reel.json --out reel.mp4 [--theme Paper]
                                      # build a video from a script file, no AI calls (free)
    python -m content_agent storyboard --script reel.json [--theme Paper]
                                      # a picture of every shot with its captions, in about a minute: check these before filming
    python -m content_agent film-plan --script reel.json --job DIR   # voices, timing, sound, captions and the shot list
    python -m content_agent film-part --job DIR [--part 2/5]         # film (part of) the 3D shots
    python -m content_agent film-join --job DIR --out reel.mp4       # put it all together
    python -m content_agent clip-prep --url URL [--count 3] [--rules "..."] [--start 1:00:00 --end 1:30:00]
    python -m content_agent clip-auto     # nightly: clip the newest video from data/clip_sources.yaml
    python -m content_agent clip-render   # after Claude wrote media/clips/plan.json: cut, reframe, caption, send
    python -m content_agent learn-add --urls "LINK LINK" [--again]   # queue YouTube videos for the agents to learn from
    python -m content_agent learn-find --count 4   # find and queue the top videos on each of learn_topics (config.yaml)
    python -m content_agent learn-watch | learn-check | learn-save | learn-report   # the steps after that: see learn.py
    python -m content_agent rules script visuals   # print what we learned from YouTube for these jobs

Add --dry-run to create or brief for a test video that is never posted.
Add --topic "..." to create or brief to pick the topic yourself.
Add --now to post to skip the post-time check.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import approval, daily, engage, llm, publishers, research, script as script_agent, state, strategy, video
from .config import MEDIA_DIR, REQUIRED, feature_ready, load_config, missing, secret

log = logging.getLogger("content_agent")


def cmd_status(cfg) -> None:
    for feature in REQUIRED:
        ok = feature_ready(feature)
        print(f"{'✅' if ok else '❌'} {feature:12s}" + ("" if ok else f"  missing: {', '.join(missing(feature))}"))
    print(f"\nApproval required for next post: {approval.approval_required(state.posts(), cfg)}")


def cmd_create(cfg, dry_run: bool, topic: str | None = None) -> int:
    for f in ("claude",):
        if not feature_ready(f):
            # Not an error: the daily schedule stays quiet until setup is done.
            log.warning("Can't make a video yet: missing %s. Add it under Settings -> Secrets.", ", ".join(missing(f)))
            return 0
    today = cfg.now().date().isoformat()
    all_posts = state.posts()
    if not dry_run and any(p["date"] == today and p["status"] not in ("failed", "dry_run") for p in all_posts):
        log.info("Today's reel already exists; nothing to do.")
        return 0

    try:
        research.run(cfg)
    except Exception as e:  # research failing shouldn't stop today's video
        log.warning("Research failed: %s", e)

    plan = strategy.plan_today(cfg, topic)
    log.info("Plan: %s (%s, %s)", plan.topic, plan.niche, plan.style)
    script, check = script_agent.write_checked(plan, cfg)

    post_id = today if not dry_run else f"{today}-test-{cfg.now():%H%M}"
    out = MEDIA_DIR / f"{post_id}.mp4"
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    work = MEDIA_DIR / f"work-{post_id}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "script.json").write_text(script.model_dump_json(indent=2))
    vid = video.make_video(plan, script, cfg, work, out)

    needs_ok = approval.approval_required(all_posts, cfg)
    post = {
        "id": post_id,
        "date": today,
        "status": "dry_run" if dry_run else ("awaiting_approval" if needs_ok else "approved"),
        "approval": None if needs_ok else "auto",
        "plan": plan.model_dump(),
        "script": script.model_dump(),
        "sources": [c.source for c in check.claims if c.source],
        "video": vid,
        "artifact": {"run_id": os.environ.get("GITHUB_RUN_ID"), "name": f"reel-{post_id}"},
        "platforms": {},
    }
    all_posts.append(post)
    state.save_posts(all_posts)
    if os.environ.get("GITHUB_ENV"):  # tells the workflow which video file to keep
        with open(os.environ["GITHUB_ENV"], "a") as f:
            f.write(f"POST_ID={post_id}\n")

    if dry_run:
        log.info("Dry run: video at %s", out)
    elif needs_ok:
        if feature_ready("telegram"):
            approval.send_for_approval(post, out, all_posts)
        else:
            log.warning("Approval is required but Telegram isn't set up; the reel won't post until you approve it.")
    else:
        approval.notify(approval.goes_out_by_itself(post, cfg))
    return 0


def _ensure_video(post: dict) -> Path:
    path = MEDIA_DIR / f"{post['id']}.mp4"
    if path.exists():
        return path
    art = post.get("artifact") or {}
    if not art.get("run_id"):
        raise FileNotFoundError(f"No video file for {post['id']} and no artifact to download")
    subprocess.run(["gh", "run", "download", str(art["run_id"]), "-n", art["name"], "-D", str(MEDIA_DIR)], check=True)
    return path


def _slots(cfg) -> list[int]:
    return sorted(cfg.get("post_hours") or [cfg["post_hour"]])


def _due(cfg, all_posts: list[dict]) -> list[dict]:
    """What may go out now. A reel you tapped on goes right away (post_on_approval); the ones nobody has to approve
    go one at a time, at each hour in post_hours, so they never land all at once or in the middle of the night.
    Every channel has its own hours."""
    at_once = cfg.get("post_on_approval", True)
    tapped = [p for p in _approved(cfg, all_posts) if at_once and p.get("approval") != "auto"]
    out = tapped + _next(cfg, [p for p in all_posts if not p.get("channel")], _slots(cfg), spares=True)
    for key, about in (cfg.get("channels") or {}).items():
        if publishers.youtube.signed_in(key):
            out += _next(cfg, [p for p in all_posts if p.get("channel") == key], sorted(about["post_hours"]), spares=False)
    return out


def _next(cfg, posts: list[dict], hours: list[int], spares: bool) -> list[dict]:
    """The one video of this channel whose turn it is, if any."""
    import datetime as dt

    local, at_once = cfg.now(), cfg.get("post_on_approval", True)
    waiting = [p for p in _approved(cfg, posts) if not (at_once and p.get("approval") != "auto")]
    slot = max((h for h in hours if h <= local.hour), default=None)
    if slot is None or not waiting and (not spares or local.hour < slot + 2):
        return []
    since = local.replace(hour=slot, minute=0, second=0, microsecond=0)
    if any(p.get("posted_at") and dt.datetime.fromisoformat(p["posted_at"]) >= since and (p.get("approval") == "auto" or not at_once) for p in posts):
        log.info("Already posted in the %s:00 slot.", slot)
        return []
    if not waiting and (kept := daily.spares(posts, local)):
        log.info("No new video for the %s:00 slot after two hours: a spare one goes out", slot)
        kept[0].update(status="approved", approval="auto", was_spare=True, date=local.date().isoformat())
        waiting = kept[:1]
    return waiting[:1]


def cmd_post(cfg, now: bool) -> int:
    """Post the approved reels that are due (see _due), or every one of them with --now."""
    import datetime as dt

    all_posts = state.posts()
    _confirm(approval.read_decisions(all_posts))
    today = cfg.now().date()
    # Waiting for approval for more than 2 days: give up on it.
    for p in all_posts:
        if p["status"] == "awaiting_approval" and dt.date.fromisoformat(p["date"]) < today - dt.timedelta(days=2):
            p["status"] = "expired"
    code = _post_approved(cfg, all_posts, every=now)
    _post_again(cfg, all_posts)
    return code


def _post_again(cfg, all_posts: list[dict]) -> None:
    """One older video a day for the platforms that haven't seen it yet. Trouble here never stops the new videos."""
    now, start = cfg.now(), cfg.get("again_from")
    today = now.date().isoformat()
    if not start or today < str(start) or now.hour < cfg.get("again_hour", 14) or not feature_ready("buffer"):
        return
    if any((p.get("again") or {}).get("day") == today for p in all_posts):
        return
    ours = {p["id"]: p for p in all_posts if p["status"] == "posted"}
    for post in (ours[str(i)] for i in cfg.get("again") or [] if str(i) in ours):
        tried = (post.get("again") or {}).get("tries", 0)
        try:
            missing = [n for n in ("tiktok", "instagram") if cfg["platforms"].get(n) and n not in post["platforms"] and publishers.way(n) == "buffer"]
        except Exception as e:
            log.warning("Buffer didn't answer, no older video this time: %s", str(e)[:200])
            return
        if not missing or tried >= 3 or post.get("campaign"):
            continue
        said, title = [], post["video"].get("youtube_title") or post["id"]
        for name in missing:
            try:
                post["platforms"][name] = publishers.publish(name, "buffer", _ensure_video(post), post["video"], cfg)
                said.append(f"{name}: {post['platforms'][name].get('url') or 'on its way'}")
            except Exception as e:
                log.error("Posting the older video to %s failed: %s", name, e)
                said.append(f"{name} said no: {str(e)[:200]}")
        post["again"] = {"day": today, "tries": tried + 1}
        _save_now(all_posts, f"Older video {post['id']}")
        approval.notify(f"An older one, new for these: {title}\n" + "\n".join(said))
        return


def _approved(cfg, all_posts: list[dict]) -> list[dict]:
    import datetime as dt
    today = cfg.now().date()
    return [p for p in sorted(all_posts, key=lambda p: p["id"]) if p["status"] == "approved"
            and dt.date.fromisoformat(p["date"]) >= today - dt.timedelta(days=7)]


def _unfinished(cfg, all_posts: list[dict]) -> list[dict]:
    """Out on one platform while another one said no: worth a few more tries on the same day."""
    import datetime as dt
    since = cfg.now() - dt.timedelta(days=1)
    return [p for p in all_posts if p["status"] == "posted" and p.get("post_errors") and p.get("tries", 1) < 4
            and dt.datetime.fromisoformat(p["posted_at"]) > since]


def _post_approved(cfg, all_posts: list[dict], every: bool) -> int:
    """Post the approved reels (all of them, or just what's due), saving posts.json after each."""
    todo = (_approved(cfg, all_posts) if every else _due(cfg, all_posts)) + _unfinished(cfg, all_posts)
    if not todo:
        waiting = [p["id"] for p in all_posts if p["status"] == "awaiting_approval"]
        log.info("Nothing to post right now%s.", f" ({len(waiting)} waiting for approval)" if waiting else "")
        state.save_posts(all_posts)
        return 0
    if not any(cfg["platforms"].get(n) and (feature_ready(n) or feature_ready("buffer")) for n in publishers.ORDER):
        log.info("No platforms connected yet; nothing to post.")
        state.save_posts(all_posts)
        approval.notify("A reel is approved, but no platform is connected yet, so nothing was posted.")
        return 0
    failed = False
    for post in todo:
        failed |= not _publish(cfg, post)
        _save_now(all_posts, f"Posted {post['id']}")
    return 1 if failed else 0


def _save_now(all_posts: list[dict], message: str) -> None:
    """Save posts.json and, on GitHub, push it straight away: the next run must know this one is posted."""
    state.save_posts(all_posts)
    if os.environ.get("GITHUB_ACTIONS"):
        r = subprocess.run(["scripts/commit_state.sh", message], capture_output=True, text=True)
        if r.returncode:
            log.warning("Not saved to GitHub yet, trying again at the end of the run: %s", r.stderr[-300:])


def _first_comment(post: dict) -> None:
    """The question under a new video. The video counts as posted, whether this works or not."""
    text, there = (post.get("first_comment") or "").strip(), post["platforms"]["youtube"]
    if not text or not there.get("id") or there.get("commented"):
        return
    try:
        there["commented"] = publishers.youtube.comment(there["id"], text[:300])
        post.setdefault("handled_comment_ids", []).append(there["commented"])  # we don't answer ourselves
    except Exception as e:
        log.warning("The first comment didn't work: %s", str(e)[:200])


def _publish(cfg, post: dict) -> bool:
    """Post to every connected platform it isn't on yet. One that says no never holds up the others. False: it's nowhere."""
    v, results = post["video"], post.setdefault("platforms", {})
    before, new, errors, path = bool(results), {}, {}, None
    looks = {(s.get("visual") or {}).get("layout") for s in (post.get("script") or {}).get("scenes") or []}
    publishers.youtube.use(post.get("channel"))
    comedy = not post.get("channel") and (not looks or "skit3d" in looks or bool((post.get("plan") or {}).get("funny")))  # a machine cut open goes under Science & Technology
    for name in publishers.ORDER:
        if not cfg["platforms"].get(name) or name in results:
            continue
        if (post.get("campaign") or post.get("channel")) and name != "youtube":  # campaigns don't allow the same clip on two accounts; our other channels are on YouTube only
            continue
        try:
            how = publishers.way(name)
            if not how:
                log.info("%s skipped: not connected", name)
                continue
            path = path or _ensure_video(post)
            results[name] = new[name] = publishers.publish(name, how, path, {**v, "comedy": comedy}, cfg)
            log.info("Posted to %s: %s", name, results[name].get("url"))
            if name == "youtube":
                _first_comment(post)
        except Exception as e:
            errors[name] = str(e)[:500]
            log.error("Posting to %s failed: %s", name, e)

    post["tries"] = post.get("tries", 0) + 1
    if results and not before:
        post["status"] = "posted"
        post["posted_at"] = cfg.now().isoformat()
    post["post_errors"] = errors
    again = "I'll try again within the hour." if post["tries"] < 4 or not results else "I've stopped trying."
    lines = [f"{k}: {r.get('url') or 'on its way, the link comes later'}" for k, r in new.items()] + [f"{k} said no: {e[:200]} {again}" for k, e in errors.items()]
    title = v.get("youtube_title") or post["id"]
    if new:
        approval.notify(f"{'Also out now' if before else 'Posted'}: {title}\n" + "\n".join(lines))
    elif errors and (not before or post["tries"] == 4):
        approval.notify(f"Posting {title} failed.\n" + "\n".join(lines))
    if not results and os.environ.get("GITHUB_ENV"):  # so the workflow doesn't send a second alert about it
        with open(os.environ["GITHUB_ENV"], "a") as f:
            f.write("TOLD=1\n")
    return bool(results) or not errors


def _git(*args: str) -> bool:
    import subprocess
    return subprocess.run(["git", *args], capture_output=True, text=True).returncode == 0


def _start_post_run() -> bool:
    """It waits its turn if something else is running; starting one too many does no harm (there's nothing left to post)."""
    import subprocess
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    r = subprocess.run(["gh", "workflow", "run", "post.yml", "-R", repo], capture_output=True, text=True)
    if r.returncode:
        log.warning("Couldn't start a post run: %s", r.stderr.strip()[:300])
    return r.returncode == 0


def cmd_listen(cfg, minutes: float) -> int:
    """Wait on Telegram for taps and act on them within seconds: confirm the tap, save it, start the upload."""
    import subprocess
    import time

    if not (secret("TELEGRAM_BOT_TOKEN") and secret("TELEGRAM_CHAT_ID")):
        log.info("Telegram not set up.")
        return 0
    chat = secret("TELEGRAM_CHAT_ID")
    deadline = time.time() + minutes * 60
    offset, need_post = None, False
    while time.time() < deadline:
        if need_post:
            need_post = not _start_post_run()
        left = int(deadline - time.time())
        try:
            updates = approval.get_updates(offset, max(1, min(50 if not need_post else 20, left)))
        except Exception as e:  # another run read updates at the same moment (409), or a network blip
            log.info("getUpdates: %s", str(e)[:200])
            time.sleep(10)
            continue
        if not updates:
            continue
        offset = updates[-1]["update_id"] + 1
        _git("pull", "--rebase", "--quiet")
        all_posts = state.posts()
        pending = [p for p in all_posts if p["status"] == "awaiting_approval"]
        decisions = approval.parse_updates(updates, chat, pending[-1]["id"] if pending else None)
        saved = {}
        for pid, d in decisions.items():
            post = state.find_post(all_posts, pid)
            if post and post["status"] == "awaiting_approval":
                approval.save_decision(pid, d)
                saved[pid] = d
        for u in updates:
            cq = u.get("callback_query")
            if not cq or str(cq.get("message", {}).get("chat", {}).get("id")) != str(chat):
                continue
            action, _, pid = (cq.get("data") or "").partition(":")
            post = state.find_post(all_posts, pid) if pid else None
            if pid in saved:
                label = "✅ Approved, posting now" if action == "approve" else "⏭ Skipped"
            elif post:
                label = f"Already {post['status'].replace('_', ' ')}"
            else:
                label = "Got it"
            approval.mark_tapped(u, label)
        if not saved:
            continue
        r = subprocess.run(["scripts/commit_state.sh", "Approval from Telegram"], capture_output=True, text=True)
        if r.returncode:
            log.error("Couldn't save the taps: %s", r.stderr[-300:])
            approval.notify("I got your tap but couldn't save it. The next hourly run will pick it up.")
        for pid, d in saved.items():
            approval.notify(f"✅ Approved {pid}. Uploading it now; you'll get the link in a few minutes." if d == "approve"
                            else f"⏭ Skipped {pid}. It won't be posted.")
        if any(d == "approve" for d in saved.values()):
            need_post = True
    if need_post:
        _start_post_run()
    return 0


def cmd_render(cfg, script_path: str, out: str, theme: str | None) -> int:
    from .script import Script
    from .studio import director

    script = Script.model_validate_json(Path(script_path).read_text())
    out_path = Path(out or Path(script_path).with_suffix(".mp4"))
    work = out_path.parent / f"work-{out_path.stem}"
    timeline = video.build(script, video.theme_for(cfg, theme or ""), cfg, work, out_path)
    (work / "timeline.json").write_text(json.dumps(timeline))
    (work / "made_from.txt").write_text(director.fingerprint(Path(script_path)))
    log.info("Video written to %s (%.1fs)", out_path, video.duration_of(out_path))
    log.info("A still of every scene is in: %s. Look at all of them.", ", ".join(map(str, video.stills(out_path, timeline))))
    return 0


def cmd_film(cfg, step: str, script_path: str, job: str, part: str, out: str, theme: str | None) -> int:
    """The steps of making a video, one at a time, so GitHub can film the parts on several computers at once."""
    from .script import Script
    from .studio import director

    if step == "film-join":
        whole = Path(job) / "whole.mp4"
        shutil.copy(whole, out) if whole.exists() else director.join(Path(job), Path(out))
        log.info("Video written to %s (%.1fs)", out, video.duration_of(Path(out)))
        return 0
    if step == "film-part":
        director.film(Path(job), part)
        return 0
    script = Script.model_validate_json(Path(script_path).read_text())
    look = video.theme_for(cfg, theme or "")
    if step == "storyboard":
        if script.soundtrack:
            log.error("A video cut to a song has no storyboard: use `render` and look at the stills it saves.")
            return 1
        os.environ.pop("CHATTERBOX_PYTHON", None)  # the quick voices are fine for checking pictures
        path = Path(script_path)
        sheets = director.storyboard(script, look, cfg, Path(job) if job else path.parent / f"board-{path.stem}", path)
        log.info("A picture of every shot is in: %s. Look at all of them.", ", ".join(map(str, sheets)))
        return 0
    if script.soundtrack:  # a music edit: cut to its song in one go
        timeline, seconds = video.build(script, look, cfg, Path(job), Path(job) / "whole.mp4"), 0
    else:
        data = director.plan(script, look, cfg, Path(job), in_3d=True)
        timeline, seconds = data["timeline"], sum(s["end"] - s["start"] for s in data["scenes"])
    (Path(job) / "timeline.json").write_text(json.dumps(timeline))
    (Path(job) / "made_from.txt").write_text(director.fingerprint(Path(script_path)))
    if os.environ.get("GITHUB_OUTPUT"):  # how many computers should film: about 6 seconds of 3D each, 5 at most
        n = min(5, max(1, round(seconds / 6))) if seconds else 0
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"parts={json.dumps([f'{k + 1}/{n}' for k in range(n)])}\n")
    return 0


def _confirm(changed: dict[str, str]) -> None:
    for post_id, decision in changed.items():
        approval.notify(f"✅ Approved {post_id}. Uploading it now." if decision == "approve"
                        else f"⏭ Skipped {post_id}. It won't be posted.")


def cmd_engage(cfg) -> int:
    all_posts = state.posts()
    changed = approval.read_decisions(all_posts)
    state.save_posts(all_posts)
    _confirm(changed)
    if _due(cfg, all_posts) or _unfinished(cfg, all_posts):
        _post_approved(cfg, all_posts, every=False)
    engage.refresh_numbers(cfg)
    engage.refresh_retention(cfg)
    if llm.ready():
        engage.run_replies(cfg)
        engage.run_analytics(cfg)
    engage.campaign_milestones(cfg)
    engage.weekly_report(cfg)
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="content_agent")
    p.add_argument("command", choices=["brief", "hand-over", "finish", "create", "post", "engage", "status", "check", "render", "storyboard", "film-plan", "film-part", "film-join", "clip-prep", "clip-render", "clip-auto", "clip-done", "listen",
                                       "learn-add", "learn-find", "learn-watch", "learn-check", "learn-save", "learn-report", "rules"])
    p.add_argument("jobs", nargs="*", help="rules: which rulebooks to print (all of them if you name none)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--final", action="store_true", help="hand-over: the workflow's own check, after Claude is done")
    p.add_argument("--minutes", type=float, default=200, help="listen: how long to wait on Telegram")
    p.add_argument("--now", action="store_true")
    p.add_argument("--only", default="", help="check: test just this one service (youtube, instagram, tiktok, telegram...)")
    p.add_argument("--channel", default="", help="brief: for which of our other channels (config.yaml: channels)")
    p.add_argument("--spare", action="store_true", help="brief: a spare video for a day when something fails")
    p.add_argument("--extra", action="store_true", help="brief: make another real video even if today's exists")
    p.add_argument("--topic", help="make a video about this instead of letting the strategy agent pick")
    p.add_argument("--script", help="render, storyboard, film-plan: path to a script JSON file. brief: a finished script to film instead of writing one")
    p.add_argument("--out", help="render: output .mp4 path")
    p.add_argument("--theme", help="render: theme name from config.yaml")
    p.add_argument("--job", default="", help="film-*: the folder all the pieces of this video are in")
    p.add_argument("--part", default="1/1", help="film-part: which part to film, e.g. 2/5")
    p.add_argument("--url", help="clip-prep: video link (Twitch/Kick VOD or clip, Drive/Dropbox link, file path)")
    p.add_argument("--count", type=int, default=3, help="clip-prep: how many clips. learn-find: how many videos per topic (0 only lists them)")
    p.add_argument("--rules", default="", help="clip-prep: the campaign's rules / credit line")
    p.add_argument("--start", default="", help="clip-prep: only download from here (e.g. 1:02:00)")
    p.add_argument("--end", default="", help="clip-prep: only download up to here")
    p.add_argument("--urls", default="", help="learn-add: YouTube links, separated by spaces")
    p.add_argument("--again", action="store_true", help="learn-add: learn a video again even if it's already learned")
    args = p.parse_args(argv)
    cfg = load_config()
    if args.command == "status":
        cmd_status(cfg)
        return 0
    if args.command == "render":
        return cmd_render(cfg, args.script, args.out, args.theme)
    if args.command == "storyboard" or args.command.startswith("film-"):
        return cmd_film(cfg, args.command, args.script, args.job, args.part, args.out, args.theme)
    if args.command.startswith("clip-"):
        from . import clipper
        if args.command == "clip-auto":
            found = clipper.auto_prep(cfg)
            if os.environ.get("GITHUB_OUTPUT"):
                with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                    f.write(f"found={'true' if found else 'false'}\n")
            return 0
        if args.command == "clip-done":
            clipper.finish_auto()
        elif args.command == "clip-prep":
            clipper.prep(cfg, args.url, args.count, args.rules, args.start, args.end)
        else:
            clipper.send(clipper.render(cfg))
        return 0
    if args.command == "rules":
        from . import skills
        print(skills.section(*(args.jobs or skills.JOBS)).strip() or "Nothing learned yet.")
        return 0
    if args.command.startswith("learn-"):
        from . import learn
        if args.command == "learn-add":
            return learn.add(cfg, args.urls, args.again)
        if args.command == "learn-find":
            return learn.find(cfg, args.count)
        if args.command == "learn-check":
            return learn.check()
        return {"learn-watch": learn.watch_next, "learn-save": learn.save, "learn-report": learn.report}[args.command](cfg)
    if args.command == "check":
        from . import check
        return check.run(cfg, args.only)
    if args.command in ("brief", "hand-over", "finish"):
        if args.command == "brief":
            return daily.brief(cfg, args.dry_run, args.topic, args.extra, args.script, args.spare, args.channel)
        return daily.hand_over(cfg, args.final) if args.command == "hand-over" else daily.finish(cfg)
    if args.command == "create":
        return cmd_create(cfg, args.dry_run, args.topic)
    if args.command == "post":
        return cmd_post(cfg, args.now)
    if args.command == "listen":
        return cmd_listen(cfg, args.minutes)
    return cmd_engage(cfg)


if __name__ == "__main__":
    sys.exit(main())
