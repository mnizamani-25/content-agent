"""Command line entry point.

    python -m content_agent brief     # daily run on your Claude subscription: write today's brief
    python -m content_agent finish    #   ...then, after Claude Code made the video: save it, send for approval
    python -m content_agent create    # same daily run on the API key instead: research -> strategy -> script -> fact check -> video -> approval
    python -m content_agent post      # at post time: publish today's approved reel
    python -m content_agent engage    # read approvals, reply to comments, run analytics
    python -m content_agent status    # show which features are set up
    python -m content_agent check     # test each connected service with a small call
    python -m content_agent render --script reel.json --out reel.mp4 [--theme Paper]
                                      # build a video from a script file, no AI calls (free)
    python -m content_agent clip-prep --url URL [--count 3] [--rules "..."] [--start 1:00:00 --end 1:30:00]
    python -m content_agent clip-auto     # nightly: clip the newest video from data/clip_sources.yaml
    python -m content_agent clip-render   # after Claude wrote media/clips/plan.json: cut, reframe, caption, send

Add --dry-run to create or brief for a test video that is never posted.
Add --topic "..." to create or brief to pick the topic yourself.
Add --now to post to skip the post-time check.
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

from . import approval, engage, research, script as script_agent, state, strategy, video
from .config import MEDIA_DIR, REQUIRED, feature_ready, load_config, missing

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
            approval.send_for_approval(post, out, min(cfg.get("post_hours") or [cfg["post_hour"]]))
        else:
            log.warning("Approval is required but Telegram isn't set up; the reel won't post until you approve it.")
    else:
        approval.notify(f"Today's reel is ready and will post automatically at {cfg['post_hour']}:00: {plan.topic}")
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


def cmd_post(cfg, now: bool) -> int:
    """Post the oldest approved, not-yet-posted reel. One per run, so several reels a day go out spaced apart:
    at each hour in post_hours (or right away with --now)."""
    import datetime as dt

    local = cfg.now()
    all_posts = state.posts()
    _confirm(approval.read_decisions(all_posts))
    today = local.date()
    recent = [p for p in all_posts if p["status"] not in ("dry_run",)
              and dt.date.fromisoformat(p["date"]) >= today - dt.timedelta(days=3)]
    # Waiting for approval for more than 2 days: give up on it.
    for p in all_posts:
        if p["status"] == "awaiting_approval" and dt.date.fromisoformat(p["date"]) < today - dt.timedelta(days=2):
            p["status"] = "expired"
    if not now:
        slot = max((h for h in _slots(cfg) if h <= local.hour), default=None)
        if slot is None:
            log.info("Not post time yet (%s local); skipping.", local.strftime("%H:%M"))
            state.save_posts(all_posts)
            return 0
        slot_start = local.replace(hour=slot, minute=0, second=0, microsecond=0)
        if any(p.get("posted_at") and dt.datetime.fromisoformat(p["posted_at"]) >= slot_start for p in all_posts):
            log.info("Already posted in the %s:00 slot.", slot)
            state.save_posts(all_posts)
            return 0
    post = next((p for p in sorted(recent, key=lambda p: p["id"]) if p["status"] == "approved"), None)
    if not post:
        waiting = [p["id"] for p in recent if p["status"] == "awaiting_approval"]
        log.info("Nothing approved to post%s.", f" ({len(waiting)} waiting for approval)" if waiting else "")
        state.save_posts(all_posts)
        return 0

    from .publishers import instagram, tiktok, youtube

    ready = [n for n in ("instagram", "tiktok", "youtube") if cfg["platforms"].get(n) and feature_ready(n)]
    if not ready:
        log.info("No platforms connected yet; nothing to post.")
        state.save_posts(all_posts)
        approval.notify("Today's reel is approved, but no platform is connected yet, so nothing was posted.")
        return 0

    path = _ensure_video(post)
    v = post["video"]
    enabled = cfg["platforms"]
    results, errors = post.setdefault("platforms", {}), {}
    jobs = {
        "instagram": lambda: instagram.publish(path, v["caption"], v["cover_ms"]),
        "tiktok": lambda: tiktok.publish(path, v["caption"], v["cover_ms"], cfg.get("tiktok_privacy", "SELF_ONLY")),
        "youtube": lambda: youtube.publish(path, v["youtube_title"], v["caption"]),
    }
    for name, job in jobs.items():
        if not enabled.get(name) or name in results:
            continue
        if not feature_ready(name):
            log.info("%s skipped: missing %s", name, ", ".join(missing(name)))
            continue
        try:
            results[name] = job()
            log.info("Posted to %s: %s", name, results[name].get("url"))
        except Exception as e:
            errors[name] = str(e)[:500]
            log.error("Posting to %s failed: %s", name, e)

    if results:
        post["status"] = "posted"
        post["posted_at"] = cfg.now().isoformat()
    post["post_errors"] = errors
    state.save_posts(all_posts)
    lines = [f"{k}: {r.get('url') or 'posted'}" for k, r in results.items()] + [f"{k} FAILED: {e[:150]}" for k, e in errors.items()]
    approval.notify(f"Posted: {v.get('youtube_title') or post['id']}\n" + "\n".join(lines) if results else "Posting failed.\n" + "\n".join(lines))
    return 0 if results or not errors else 1


def cmd_render(cfg, script_path: str, out: str, theme: str | None) -> int:
    from .script import Script

    script = Script.model_validate_json(Path(script_path).read_text())
    out_path = Path(out or Path(script_path).with_suffix(".mp4"))
    video.build(script, video.theme_for(cfg, theme or ""), cfg, out_path.parent / f"work-{out_path.stem}", out_path)
    log.info("Video written to %s (%.1fs)", out_path, video.duration_of(out_path))
    return 0


def _confirm(changed: dict[str, str]) -> None:
    for post_id, decision in changed.items():
        approval.notify(f"✅ Approved {post_id}. It goes out in the next post slot (12, 4 or 7pm)." if decision == "approve"
                        else f"⏭ Skipped {post_id}. It won't be posted.")


def cmd_engage(cfg) -> int:
    all_posts = state.posts()
    changed = approval.read_decisions(all_posts)
    state.save_posts(all_posts)
    _confirm(changed)
    if feature_ready("claude"):
        engage.run_replies(cfg)
        engage.run_analytics(cfg)
    engage.campaign_milestones(cfg)
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="content_agent")
    p.add_argument("command", choices=["brief", "finish", "create", "post", "engage", "status", "check", "render", "clip-prep", "clip-render", "clip-auto", "clip-done"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--now", action="store_true")
    p.add_argument("--extra", action="store_true", help="brief: make another real video even if today's exists")
    p.add_argument("--topic", help="make a video about this instead of letting the strategy agent pick")
    p.add_argument("--script", help="render: path to a script JSON file")
    p.add_argument("--out", help="render: output .mp4 path")
    p.add_argument("--theme", help="render: theme name from config.yaml")
    p.add_argument("--url", help="clip-prep: video link (Twitch/Kick VOD or clip, Drive/Dropbox link, file path)")
    p.add_argument("--count", type=int, default=3, help="clip-prep: how many clips")
    p.add_argument("--rules", default="", help="clip-prep: the campaign's rules / credit line")
    p.add_argument("--start", default="", help="clip-prep: only download from here (e.g. 1:02:00)")
    p.add_argument("--end", default="", help="clip-prep: only download up to here")
    args = p.parse_args(argv)
    cfg = load_config()
    if args.command == "status":
        cmd_status(cfg)
        return 0
    if args.command == "render":
        return cmd_render(cfg, args.script, args.out, args.theme)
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
    if args.command == "check":
        from . import check
        return check.run(cfg)
    if args.command in ("brief", "finish"):
        from . import daily
        return daily.brief(cfg, args.dry_run, args.topic, args.extra) if args.command == "brief" else daily.finish(cfg)
    if args.command == "create":
        return cmd_create(cfg, args.dry_run, args.topic)
    if args.command == "post":
        return cmd_post(cfg, args.now)
    return cmd_engage(cfg)


if __name__ == "__main__":
    sys.exit(main())
