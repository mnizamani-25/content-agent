"""Command line entry point.

    python -m content_agent create    # research -> strategy -> script -> fact check -> video -> approval
    python -m content_agent post      # at post time: publish today's approved reel
    python -m content_agent engage    # read approvals, reply to comments, run analytics
    python -m content_agent status    # show which features are set up
    python -m content_agent check     # test each connected service with a small call

Add --dry-run to create to skip Telegram and keep the video local.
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
        print(f"{'✅' if ok else '❌'} {feature:10s}" + ("" if ok else f"  missing: {', '.join(missing(feature))}"))
    print(f"\nApproval required for next post: {approval.approval_required(state.posts(), cfg)}")


def cmd_create(cfg, dry_run: bool) -> int:
    for f in ("claude", "video"):
        if not feature_ready(f):
            # Not an error: the daily schedule stays quiet until setup is done.
            log.warning("Can't make a video yet: missing %s. Add it under Settings -> Secrets.", ", ".join(missing(f)))
            return 0
    today = cfg.now().date().isoformat()
    all_posts = state.posts()
    if any(p["date"] == today and p["status"] != "failed" for p in all_posts):
        log.info("Today's reel already exists; nothing to do.")
        return 0

    if feature_ready("research"):
        research.run(cfg)
    else:
        log.info("Research skipped (no APIFY_TOKEN); planning from the existing hook bank and content map.")

    plan = strategy.plan_today(cfg)
    log.info("Plan: %s (%s, %s)", plan.topic, plan.niche, plan.style)
    script, check = script_agent.write_checked(plan, cfg)

    post_id = today
    out = MEDIA_DIR / f"{post_id}.mp4"
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    vid = video.make_video(plan, script, cfg, MEDIA_DIR / f"work-{post_id}", out)

    needs_ok = approval.approval_required(all_posts, cfg)
    post = {
        "id": post_id,
        "date": today,
        "status": "awaiting_approval" if needs_ok else "approved",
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
            approval.send_for_approval(post, out, cfg["post_hour"])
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


def cmd_post(cfg, now: bool) -> int:
    local = cfg.now()
    # Post at post_hour, or later the same evening if GitHub ran the timer late.
    if not now and local.hour < cfg["post_hour"]:
        log.info("Not post time yet (%s local); skipping.", local.strftime("%H:%M"))
        return 0
    all_posts = state.posts()
    approval.read_decisions(all_posts)
    today = local.date().isoformat()
    post = next((p for p in all_posts if p["date"] == today), None)
    if not post:
        log.info("No reel for today.")
        state.save_posts(all_posts)
        return 0
    if post["status"] == "awaiting_approval":
        post["status"] = "expired"
        state.save_posts(all_posts)
        approval.notify("Today's reel wasn't approved in time, so it wasn't posted.")
        return 0
    if post["status"] != "approved":
        log.info("Today's reel is %s; nothing to post.", post["status"])
        state.save_posts(all_posts)
        return 0

    from .publishers import instagram, tiktok, youtube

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
    approval.notify("Posted today's reel.\n" + "\n".join(lines) if results else "Posting failed.\n" + "\n".join(lines))
    return 0 if results or not errors else 1


def cmd_engage(cfg) -> int:
    all_posts = state.posts()
    changed = approval.read_decisions(all_posts)
    state.save_posts(all_posts)
    for post_id, decision in changed.items():
        approval.notify(f"✅ Approved. It'll post at {cfg['post_hour']}:00." if decision == "approve" else "⏭ Skipped. Nothing will post today.")
    if feature_ready("claude"):
        engage.run_replies(cfg)
        engage.run_analytics(cfg)
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="content_agent")
    p.add_argument("command", choices=["create", "post", "engage", "status", "check"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--now", action="store_true")
    args = p.parse_args(argv)
    cfg = load_config()
    if args.command == "status":
        cmd_status(cfg)
        return 0
    if args.command == "check":
        from . import check
        return check.run(cfg)
    if args.command == "create":
        return cmd_create(cfg, args.dry_run)
    if args.command == "post":
        return cmd_post(cfg, args.now)
    return cmd_engage(cfg)


if __name__ == "__main__":
    sys.exit(main())
