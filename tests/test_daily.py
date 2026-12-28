"""The subscription daily run: brief -> (Claude Code writes files) -> finish, with no API calls."""
import json
import os
import shutil
import subprocess

import pytest

from content_agent.studio import director
from content_agent import daily, llm, state
from content_agent.config import load_config


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    media, data = tmp_path / "media", tmp_path / "data"
    data.mkdir()
    for name, value in {"posts.json": [], "hook_bank.json": [], "content_map.json": {"topics": []}}.items():
        (data / name).write_text(json.dumps(value))
    (data / "lessons.md").write_text("")
    monkeypatch.setattr(daily, "MEDIA_DIR", media)
    monkeypatch.setattr(daily, "BRIEF", media / "brief.md")
    monkeypatch.setattr(daily, "TODAY", media / "today.json")
    monkeypatch.setattr(state, "DATA_DIR", data)
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "YT_CLIENT_ID", "GITHUB_ENV", "GITHUB_OUTPUT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm, "ask", lambda *a, **k: pytest.fail("the subscription run must not call the API"))
    return media


def test_brief_skips_when_todays_reel_exists(sandbox, tmp_path, monkeypatch):
    cfg = load_config()
    out = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    state.save_posts([{"id": "x", "date": cfg.now().date().isoformat(), "status": "approved"}])
    assert daily.brief(cfg, False, None) == 0
    assert "skip=true" in out.read_text() and not (sandbox / "brief.md").exists()
    assert daily.post_id_for(cfg, True).startswith(cfg.now().date().isoformat() + "-test-")  # test runs still go


def test_a_finished_script_goes_straight_to_the_studio(sandbox, tmp_path, monkeypatch):
    cfg, mine, out = load_config(), tmp_path / "ready" / "tree.json", tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(daily, "_research", lambda cfg: pytest.fail("there's nothing left to research"))
    state.save_posts([{"id": cfg.now().date().isoformat(), "date": cfg.now().date().isoformat(), "status": "posted"}])
    mine.parent.mkdir()
    shutil.copy("examples/helpdesk_christmas.json", mine)
    with pytest.raises(SystemExit, match="tree.post.json isn't in the repo"):
        daily.brief(cfg, False, None, ready=str(mine))
    mine.with_suffix(".post.json").write_text(json.dumps({
        "topic": "tablet", "niche": "Help Desk", "angle": "a", "funny": True, "hook_pattern": "h", "hook_line": "l", "style": "Paper",
        "why": "w", "caption": "c", "hashtags": ["funny"], "youtube_title": "t", "sources": []}))
    assert daily.brief(cfg, False, None, ready=str(mine)) == 0
    assert daily.hand_over(cfg, final=True) == 0
    post_id = cfg.now().date().isoformat() + "-2"  # today's first video is already up
    assert f"id={post_id}" in out.read_text() and "skip" not in out.read_text() and not (sandbox / "brief.md").exists()
    assert (sandbox / f"{post_id}.json").read_text() == mine.read_text()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_brief_then_finish(sandbox):
    cfg = load_config()
    daily.brief(cfg, True, "AI tools that save an hour a day")
    text = (sandbox / "brief.md").read_text()
    assert "AI tools that save an hour a day" in text and "layout" in text
    post_id = json.loads((sandbox / "today.json").read_text())["post_id"]

    # What Claude Code leaves behind: script, post details, a rendered video and its timeline.
    (sandbox / f"{post_id}.json").write_text(open("examples/script.json").read())
    (sandbox / f"{post_id}.post.json").write_text(json.dumps({
        "topic": "AI tools", "niche": "AI & tech", "angle": "a", "funny": False, "hook_pattern": "h",
        "hook_line": "l", "style": "Paper", "why": "w", "caption": "Try these.", "hashtags": ["#ai", "tools"],
        "youtube_title": "3 AI tools", "sources": ["https://example.com"],
    }))
    work = sandbox / f"work-{post_id}"
    work.mkdir()
    (work / "timeline.json").write_text(json.dumps([{"index": 0, "start": 0, "end": 3.0, "words": []}]))
    (work / "made_from.txt").write_text(director.fingerprint(sandbox / f"{post_id}.json"))  # this video is from this script
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=108x192:d=2", str(sandbox / f"{post_id}.mp4")], check=True)

    assert daily.finish(cfg) == 0
    post = state.posts()[-1]
    assert post["id"] == post_id and post["status"] == "dry_run" and post["made_with"] == "claude-subscription"
    assert post["video"]["caption"].endswith("#ai #tools") and post["video"]["cover_ms"] == 1400
    assert post["plan"]["style"] == "Paper" and post["sources"] == ["https://example.com"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_video_that_was_held_up_takes_the_next_number(sandbox, tmp_path, monkeypatch):
    test_brief_then_finish(sandbox)
    first = state.posts()[-1]
    out = tmp_path / "env.txt"
    monkeypatch.setenv("GITHUB_ENV", str(out))
    monkeypatch.setenv("GITHUB_RUN_ID", "2")
    assert daily.finish(load_config()) == 0
    one, two = state.posts()[-2:]
    assert one == first and two["id"] == f"{first['date']}-2" and two["artifact"]["name"] == f"reel-{two['id']}"
    assert out.read_text() == f"POST_ID={two['id']}\n"
    assert all((sandbox / f"{two['id']}{end}").exists() for end in (".mp4", ".json", ".post.json"))

    today = json.loads((sandbox / "today.json").read_text())
    (sandbox / "today.json").write_text(json.dumps({**today, "post_id": two["id"]}))
    assert daily.finish(load_config()) == 0 and len(state.posts()) == 2  # the same run again: never twice


def test_hand_over_tells_the_studio_what_to_film(sandbox, tmp_path, monkeypatch):
    cfg = load_config()
    daily.brief(cfg, True, None)
    post_id = json.loads((sandbox / "today.json").read_text())["post_id"]
    (sandbox / f"{post_id}.json").write_text(json.dumps({**json.loads(open("examples/helpdesk_christmas.json").read()), "ask": "Ever done this?"}))
    details = {"topic": "t", "niche": "AI & tech", "angle": "a", "funny": True, "hook_pattern": "h", "hook_line": "l", "style": "Neon", "why": "w",
               "caption": "c", "hashtags": [], "youtube_title": "t", "sources": []}
    comment = {"first_comment": "Ever done this?"}
    out = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    (sandbox / f"{post_id}.post.json").write_text(json.dumps({**details, "hashtags": "not a list"}))
    with pytest.raises(SystemExit, match="isn't valid"):  # Claude sees this and can still fix it
        daily.hand_over(cfg)
    (sandbox / f"{post_id}.post.json").write_text(json.dumps(details))
    with pytest.raises(SystemExit, match="first_comment"):
        daily.hand_over(cfg)
    (sandbox / f"{post_id}.post.json").write_text(json.dumps({**details, **comment}))
    board, script = sandbox / f"{post_id}-board-1.jpg", sandbox / f"{post_id}.json"
    with pytest.raises(SystemExit, match="new storyboard"):  # nobody has seen it yet
        daily.hand_over(cfg)
    board.write_bytes(b"x")
    os.utime(board, (1000, 1000))
    with pytest.raises(SystemExit, match="new storyboard"):  # seen, but changed since
        daily.hand_over(cfg)
    assert not out.exists()
    os.utime(script, (999, 999))
    assert daily.hand_over(cfg) == 0 and out.read_text() == f"id={post_id}\ntheme=Neon\n"


def test_finish_explains_missing_files(sandbox):
    cfg = load_config()
    daily.brief(cfg, True, None)
    with pytest.raises(SystemExit, match="didn't write"):
        daily.finish(cfg)


def test_the_weekly_report_goes_out_once_on_sunday_evening(sandbox, monkeypatch):
    from datetime import datetime, timedelta

    from content_agent import approval, engage

    cfg, sent = load_config(), []
    now = datetime(2026, 12, 27, 18, tzinfo=cfg.now().tzinfo)  # a Sunday
    monkeypatch.setattr(type(cfg), "now", lambda self: now)
    monkeypatch.setattr(engage, "feature_ready", lambda f: True)
    monkeypatch.setattr(approval, "notify", sent.append)
    stats = {"a": {"views": 1500, "likes": 30}, "b": {"views": 90}}
    monkeypatch.setattr(engage.youtube, "stats", lambda i: stats[i])
    state.save_posts([{"id": i, "status": "posted", "posted_at": (now - timedelta(days=d)).isoformat(), "plan": {"topic": f"video {i}"},
                       "platforms": {"youtube": {"id": i}}} for i, d in (("a", 1), ("b", 2), ("old", 9))])
    engage.weekly_report(cfg)
    assert "2 videos, 1,590 views, 30 likes" in sent[0] and "1. video a: 1,500" in sent[0] and "old" not in sent[0]
    assert engage.weekly_report(cfg) == "" and len(sent) == 1
    now += timedelta(days=1)  # not on a Monday
    assert engage.weekly_report(cfg) == ""
    now, stats = now + timedelta(days=6), {}  # YouTube doesn't answer: no made-up zeros
    state.save_posts([{**p, "posted_at": now.isoformat()} for p in state.posts()])
    assert engage.weekly_report(cfg) == "" and len(sent) == 1


def test_spare_videos_are_made_until_there_are_enough(sandbox, tmp_path, monkeypatch):
    cfg, out = load_config(), tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(daily, "_research", lambda cfg: [])
    day = cfg.now().date().isoformat()
    kept = [{"id": f"s{i}", "date": day, "status": "spare"} for i in range(cfg["spare_videos"])]
    state.save_posts(kept[1:])
    assert daily.brief(cfg, False, None, spare=True) == 0
    assert "This is a SPARE video" in (sandbox / "brief.md").read_text() and "-spare-" in json.loads((sandbox / "today.json").read_text())["post_id"]
    assert daily.post_id_for(cfg, False) == day  # a spare never takes a real video's number
    state.save_posts(kept)
    assert daily.brief(cfg, False, None, spare=True) == 0 and "skip=true" in out.read_text()


def test_a_brief_for_our_second_channel(sandbox, tmp_path, monkeypatch):
    cfg, out = load_config(), tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(daily, "_research", lambda cfg: [])
    day = cfg.now().date().isoformat()
    shutil.copytree("data/channels", state.DATA_DIR / "channels")
    state.save_posts([{"id": day, "date": day, "status": "posted", "posted_at": cfg.now().isoformat(), "plan": {"topic": "mom and the wifi"}}])
    assert daily.brief(cfg, False, None, channel="how") == 0 and "skip=true" in out.read_text()  # not switched on, or nobody signed in
    assert daily.brief(cfg, True, None, channel="how") == 0  # a test video is always fine
    text = (sandbox / "brief.md").read_text()
    assert "## 0. This video is for our channel Wait, That's How?" in text and "mom and the wifi" not in text and "Curious, quick" in text
    assert daily.post_id_for(cfg, False, channel="how") == f"{day}-how" and daily.post_id_for(cfg, False) is None
    daily.brief(cfg, True, None)
    assert "## 0." not in (sandbox / "brief.md").read_text()


def test_a_weak_start_goes_back_to_the_writer():
    from content_agent.script import Script
    good = Script.model_validate_json(open("examples/helpdesk_christmas.json").read())
    good.ask = "Ever done this?"
    good.scenes[0].visual.headline, good.scenes[0].narration = "Tablet is *DEAD*", "Hello? My new tablet is *dead!*"
    assert daily.weak_start(good) == ""
    for what, change in (("headline", {"headline": ""}), ("series", {"headline": "Help Desk *#2*"}), ("headline", {"headline": "He called tech support on Christmas because his tablet died"})):
        bad = good.model_copy(deep=True)
        bad.scenes[0].visual = bad.scenes[0].visual.model_copy(update=change)
        assert what in daily.weak_start(bad)
    bad = good.model_copy(deep=True)
    bad.scenes[0].narration = ""
    assert "say something" in daily.weak_start(bad)
    bad.scenes[0].narration = "It's Christmas and my brand new tablet is dead."  # 9 words: over two seconds
    assert "at most 8 words" in daily.weak_start(bad)
    bad.scenes[0].narration = "[crickets] It's Christmas and my new tablet is dead."  # a sound isn't a word
    assert daily.weak_start(bad) == ""
    assert "`ask`" in daily.weak_start(good.model_copy(update={"ask": ""}))
