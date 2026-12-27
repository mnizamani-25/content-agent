"""Learning from YouTube: every agent gets the rules for its job, and a link stays queued until it's learned."""
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from content_agent import approval, clipper, daily, engage, gemini, learn, llm, research, script, skills, state, strategy, video
from content_agent.config import load_config

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import inspire  # noqa: E402
import trending  # noqa: E402

VID = "abcdefghij1"
PLAN = strategy.Plan(topic="t", niche="n", angle="a", funny=False, hook_pattern="h", hook_line="l", style="Paper", why="w")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Empty data/ and media/ folders and no secrets."""
    monkeypatch.setattr(skills, "FOLDER", tmp_path / "skills")
    monkeypatch.setattr(learn, "WORK", tmp_path / "learn")
    monkeypatch.setattr(state, "DATA_DIR", tmp_path)
    monkeypatch.setattr(gemini, "_out", set())
    for k in ("GITHUB_ENV", "GITHUB_OUTPUT", "CLAUDE_LOG", "YT_CLIENT_ID", "TELEGRAM_BOT_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "skills").mkdir()
    (tmp_path / "content_map.json").write_text('{"topics": []}')
    return tmp_path


@pytest.fixture
def sent(monkeypatch):
    """Telegram messages, collected instead of sent."""
    messages = []
    monkeypatch.setattr(approval, "notify", messages.append)
    return messages


# ---------- every agent gets its rules ----------

def a_rule(job: str, n: int) -> str:
    return f"{job.upper()}-{n} " + "always do this " * 15


@pytest.fixture
def taught(home):
    """Rulebooks as full as they're allowed to get."""
    skills.save_video(VID, {"status": "learned", "title": "How to", "seconds": 600})
    for job in skills.JOBS:
        lines = [f"- {a_rule(job, n).strip()} [{VID} 1:{n:02d}]" for n in range(skills.MAX_RULES)]
        (home / "skills" / f"{job}.md").write_text(f"# {job}\n\n" + "\n".join(lines) + "\n")
    assert skills.check(home / "skills", skills.videos()) == []
    return home


def jobs_in(prompt: str) -> set[str]:
    """The jobs whose rules are all in this prompt. Fails if a rulebook is only partly there."""
    found = set()
    for job in skills.JOBS:
        there = [a_rule(job, n).strip() in prompt for n in range(skills.MAX_RULES)]
        assert all(there) or not any(there), f"{job} rules were cut off"
        if all(there):
            found.add(job)
    return found


@pytest.fixture
def asked(monkeypatch):
    """What each Claude agent was asked: (system prompt, answer type)."""
    calls = []

    def ask(schema, system, content, **kw):
        calls.append(system)
        return {
            "Plan": lambda: PLAN.model_copy(),
            "Script": lambda: script.Script(title="t", scenes=[], sources_needed=[], music_mood="funny"),
            "Packaging": lambda: video.Packaging(caption="c", hashtags=["x"], youtube_title="y"),
            "ReplyBatch": lambda: engage.ReplyBatch(decisions=[]),
            "NewHooks": lambda: engage.NewHooks(hooks=["a"]),
            "Lesson": lambda: engage.Lesson(lesson="l", evidence="e"),
            "Hook": lambda: None,
        }[schema.__name__]()

    monkeypatch.setattr(llm, "ask", ask)
    return calls


def test_strategy_script_and_packaging_agents(taught, asked):
    cfg = load_config()
    strategy.plan_today(cfg)
    script.write(PLAN, cfg)
    video.package(script.Script(title="t", scenes=[], sources_needed=[], music_mood="funny"), cfg)
    assert [jobs_in(p) for p in asked] == [{"strategy", "research", "business", "trading"}, {"script", "visuals", "sound"}, {"packaging"}]


def test_reply_and_analytics_agents(taught, asked, monkeypatch):
    cfg = load_config()
    now = cfg.now()
    post = lambda n, days, **kw: {"id": f"p{n}", "date": "2026-01-01", "status": "posted", "plan": PLAN.model_dump(),  # noqa: E731
                                  "posted_at": (now - timedelta(days=days)).isoformat(),
                                  "platforms": {"youtube": {"id": str(n)}}, **kw}
    old = [post(n, 9, result="normal", stats_total_views=100) for n in range(3)]
    state.save_posts([*old, post(3, 4), post(4, 4)])
    monkeypatch.setattr(engage, "feature_ready", lambda f: f == "youtube")
    monkeypatch.setattr(engage.youtube, "comments", lambda i: [{"id": "c" + i, "author": "a", "text": "nice"}] if i == "3" else [])
    monkeypatch.setattr(engage.youtube, "stats", lambda i: {"views": 1000 if i == "3" else 10})
    monkeypatch.setattr(engage.youtube, "retention", lambda *a: None)
    engage.run_replies(cfg)
    engage.run_analytics(cfg)  # p3 is a hit (new hooks), p4 a flop (a lesson)
    assert [jobs_in(p) for p in asked] == [{"replies"}, {"script"}, {"analytics"}]


def test_the_writer_sees_what_was_said_when_viewers_left(home, monkeypatch):
    cfg = load_config()
    now, asked_for = cfg.now(), []
    script = {"scenes": [{"narration": "I want a refund on my free app now please"}, {"narration": "Tip: check which permissions your free apps really have today"}]}
    post = lambda n, days: {"id": f"p{n}", "status": "posted", "posted_at": (now - timedelta(days=days)).isoformat(), "script": script,  # noqa: E731
                            "platforms": {"youtube": {"id": str(n)}}}
    state.save_posts([post(1, 0), post(2, 3), post(3, 30)])
    monkeypatch.setattr(engage, "feature_ready", lambda f: f == "youtube")
    monkeypatch.setattr(engage.youtube, "stats", lambda i: {"views": 90})
    monkeypatch.setattr(engage.youtube, "retention", lambda i, *a: (asked_for.append(i), {"curve": {"100%": .1, "50%": .9, "60%": .3, "0%": 1.0}})[1])
    assert engage.refresh_retention(cfg) == 1 and engage.refresh_retention(cfg) == 0  # once a day, and only videos of the last two weeks
    assert asked_for == ["2"]
    got = next(p for p in state.posts() if p["id"] == "p2")["retention"]
    assert got["views"] == 90 and got["most_left_during"] == {"from": "50%", "to": "60%", "lost": .6, "line": script["scenes"][1]["narration"]}
    assert engage.left_during({}, got["curve"]) is None and engage.left_during(script, {}) is None


def test_research_agents(taught, asked, monkeypatch):
    cfg = load_config()
    research.extract_hook({"account": "a", "views": 1, "ratio": 1, "caption": "", "url": "u"}, cfg)
    prompts = []
    monkeypatch.setattr(gemini, "ask", lambda url, prompt, *a, **k: (prompts.append(prompt), ('{"hook": "x"}', "m"))[1])
    assert research.watch("https://youtube.com/shorts/x", cfg) == {"hook": "x"}
    assert [jobs_in(p) for p in asked + prompts] == [{"research"}, {"research"}]


@pytest.fixture
def studies(home, monkeypatch):
    """The two scripts that study popular Shorts, with 20 made-up Shorts to find."""
    def shorts(*a, **k):
        return [{"id": f"s{n}", "url": f"https://youtube.com/shorts/s{n}", "title": f"Short {n}", "channel": "c", "views": 100 - n,
                 "likes": 1, "seconds": 30} for n in range(20)]

    monkeypatch.setattr(inspire, "search", shorts)
    monkeypatch.setattr(trending, "find", shorts)
    monkeypatch.setattr(inspire.youtube, "_service", lambda: None)
    (home / "data").mkdir()
    (home / "ours.mp4").write_bytes(b"video")

    def run(study, *args):
        monkeypatch.setattr(study, "ROOT", home)
        monkeypatch.setattr(study, "feature_ready", lambda f: True)
        monkeypatch.setattr(sys, "argv", ["x", *args])
        return study.main()

    return run


def test_the_agents_that_study_popular_shorts(taught, studies, monkeypatch):
    prompts = []

    def ask(video, prompt, names, deadline, as_json=False):
        prompts.append((video, prompt))
        return ('{"hook": "x"}' if as_json else "a summary"), "m"

    monkeypatch.setattr(gemini, "ask", ask)
    studies(inspire, "--watch", "1")
    assert [jobs_in(p) for _, p in prompts] == [{"research"}] + [{"strategy", "script"}] * 3  # watch one Short, write three playbooks
    prompts.clear()
    studies(trending, "--top", "20", "--ours", "ours.mp4")
    assert [jobs_in(p) for _, p in prompts] == [{"research"}] * 20 + [{"strategy", "research"}, {"script", "visuals", "sound"}]
    assert prompts[-1][0] == taught / "ours.mp4"  # the critique watches our own video


def test_a_study_that_breaks_keeps_what_it_has(studies, home, monkeypatch):
    watched, cut_off = [], True

    def ask(video, prompt, names, deadline, as_json=False):
        if not video:
            return "a playbook", "m"
        if cut_off and len(watched) == 2:
            raise KeyboardInterrupt
        watched.append(video)
        return '{"why_it_went_viral": "surprise"}', "m"

    monkeypatch.setattr(gemini, "ask", ask)
    with pytest.raises(KeyboardInterrupt):
        studies(inspire, "--watch", "5")
    assert (home / "data" / "inspiration.md").read_text().count("surprise") == 2
    cut_off = False
    studies(inspire, "--watch", "5")
    assert len(watched) == 5 and (home / "data" / "inspiration.md").read_text().count("a playbook") == 3  # none watched twice


def test_the_planner_sees_every_summary(home):
    (home / "playbook.md").write_text("PLAYBOOK")
    (home / "trending.md").write_text("# Popular\n\n| # | Views |\n|---|---|\n\n## Patterns across the top 100\n\nPATTERNS\n\n## Lessons from each\n\n"
                                      + "\n\n".join(f"**{n}. lesson {'x' * 500}**" for n in range(100))
                                      + "\n\n## Our video vs the top Shorts: a.mp4\n\nCRITIQUE\n")
    (home / "inspiration.md").write_text("# Call Center\n\nCALLS\n\n| Views | Title |\n| 5 | x |\n")
    text = daily._inspiration()
    assert all(x in text for x in ("PLAYBOOK", "PATTERNS", "CRITIQUE", "CALLS", "**0. lesson")) and "| 5 |" not in text
    assert daily.INSPIRATION_CHARS - 600 < len(text) < daily.INSPIRATION_CHARS and text.endswith("x**")  # full, and no half lines


def test_the_planner_only_gets_the_newest_critique(home):
    for name in ("trending", "reels"):
        (home / f"{name}.md").write_text(f"# x\n\nFOUND-{name}\n\n## Lessons from each\n\n**1. L-{name}**\n\n## Our video vs the top Shorts: a.mp4\n\nCRITIQUE-{name}\n")
    text = daily._inspiration()
    assert all(x in text for x in ("FOUND-reels", "FOUND-trending", "CRITIQUE-reels", "L-reels", "L-trending")) and "CRITIQUE-trending" not in text


def test_clip_agent(taught, monkeypatch, tmp_path):
    monkeypatch.setattr(clipper, "WORK", tmp_path / "clips")
    monkeypatch.setattr(clipper, "fetch", lambda *a: (tmp_path / "v.mp4", {"title": "Stream"}))
    monkeypatch.setattr(clipper, "_probe", lambda p: {"w": 1920, "h": 1080, "duration": 60.0})
    monkeypatch.setattr(clipper, "transcribe", lambda *a: [])
    monkeypatch.setattr(clipper, "loud_moments", lambda *a: [])
    monkeypatch.setattr(clipper, "_run", lambda *a, **k: None)
    assert jobs_in(clipper.prep(load_config(), "u", 3, "").read_text()) == {"clips", "packaging"}


def test_the_daily_run_gets_every_rule_in_the_right_part(taught, monkeypatch, tmp_path):
    monkeypatch.setattr(daily, "MEDIA_DIR", tmp_path / "media")
    monkeypatch.setattr(daily, "BRIEF", tmp_path / "media" / "brief.md")
    monkeypatch.setattr(daily, "TODAY", tmp_path / "media" / "today.json")
    daily.brief(load_config(), True, None)
    plan, rest = (tmp_path / "media" / "brief.md").read_text().split("\n## 2. Script\n")
    write, package = rest.split("\n## 3. Packaging\n")
    assert [jobs_in(part) for part in (plan, write, package)] == [{"strategy", "research", "business", "trading"}, {"script", "visuals", "sound"}, {"packaging"}]


def test_chat_sessions_and_sub_agents_are_told_to_read_them():
    text = (ROOT / "CLAUDE.md").read_text()  # Claude Code gives this to every session and sub-agent in the repo
    line = text[text.index("read its rulebook"):text.index("- To make")]
    assert "data/skills/<job>.md" in line and "sub-agent" in line
    assert all(job in line for job in skills.JOBS) and "never reuse them" in line


def test_agents_know_which_rules_win_and_that_examples_are_not_ideas_to_reuse(taught):
    text = skills.section("strategy")
    assert "never reuse them" in text
    assert re.search(r"On style and pacing they win over the instructions above; on everything else \(what we never do, .*"
                     r"campaign rules.*\) the instructions above win", text)


def test_skits_get_short_shots_everywhere(home, monkeypatch, tmp_path):
    """One scene is one short line: seven 20-word lines (what we asked for once) can't be a fast skit."""
    shots = "one line of about 8 words"
    monkeypatch.setattr(daily, "MEDIA_DIR", tmp_path / "media")
    monkeypatch.setattr(daily, "BRIEF", tmp_path / "media" / "brief.md")
    monkeypatch.setattr(daily, "TODAY", tmp_path / "media" / "today.json")
    daily.brief(load_config(), True, None)
    for text in ((tmp_path / "media" / "brief.md").read_text(), script.instructions(load_config()),
                 (ROOT / ".claude" / "skills" / "make-reel" / "SKILL.md").read_text()):
        assert shots in " ".join(text.split())


def test_nothing_is_added_before_anything_is_learned(home):
    assert skills.section(*skills.JOBS) == ""
    with pytest.raises(KeyError):
        skills.section("cooking")


# ---------- checking rulebooks ----------

@pytest.mark.parametrize("name, line, problem", [
    ("script", "- Open on the problem.", "ends with its source"),
    ("script", f"- Open on the problem. [{VID} 11:00]", "ends before"),
    ("script", "- Open on the problem. [zzzzzzzzzzz 1:00]", "never sent"),
    ("script", f"- Get the prompts at coolsite.io today. [{VID} 1:00]", "website"),
    ("script", f"- {'very ' * 100}long. [{VID} 1:00]", "too long"),
    ("script", "\n".join([f"- Same rule. [{VID} 1:00]"] * 2), "twice"),
    ("script", "\n".join(f"- Rule {n}. [{VID} 1:00]" for n in range(skills.MAX_RULES + 1)), "too long"),
    ("cooking", f"- Use salt. [{VID} 1:00]", "no agent has this job"),
])
def test_bad_rulebooks_are_refused(home, name, line, problem):
    known = {VID: {"status": "learned", "seconds": 600}}
    (home / "skills" / f"{name}.md").write_text(f"# Rules\n{line}\n")
    assert any(problem in p for p in skills.check(home / "skills", known))


def test_earlier_lessons_cant_be_thrown_away(home):
    known, new = {VID: {"status": "learned", "seconds": 600}}, home / "new"
    new.mkdir()
    old = [f"- Rule {n}. [{VID} 1:{n:02d}]" for n in range(10)]
    (home / "skills" / "script.md").write_text("\n".join(old))
    (new / "script.md").write_text("\n".join(old[:3]))
    assert "earlier lessons are gone" in skills.check(new, known, before=home / "skills")[0]
    merged = f"- Rules 0 to 9 in one. [{'; '.join(f'{VID} 1:{n:02d}' for n in range(10))}]"
    (new / "script.md").write_text(merged)
    assert skills.check(new, known, before=home / "skills") == []


def test_the_rulebooks_in_use_are_good():
    known = skills.videos()
    assert skills.check(skills.FOLDER, known) == []
    for vid, info in known.items():
        assert info["status"] != "learned" or (skills.FOLDER / "videos" / f"{vid}.md").exists()


# ---------- the queue ----------

@pytest.mark.parametrize("url", [
    f"https://youtu.be/{VID}?is=abc", f"https://www.youtube.com/watch?v={VID}&t=3s", f"youtube.com/shorts/{VID}",
    f"https://m.youtube.com/watch?app=desktop&v={VID}", f"https://www.youtube.com/live/{VID}?feature=share",
])
def test_every_kind_of_link(url):
    assert learn.video_id(url) == VID


class YouTube:
    """Search finds everything; a video's number of views is in its id."""
    def __init__(self, **snippets):
        self.known, self.asked = snippets, []

    def search(self):
        return SimpleNamespace(list=lambda **k: (self.asked.append(k), self.answer([{"id": {"videoId": v}} for v in self.known]))[1])

    def videos(self):
        return SimpleNamespace(list=lambda **k: self.answer([
            {"id": v, "snippet": {"title": v, "publishedAt": "2026-12-01T00:00:00Z", "channelTitle": v, **self.known[v]},
             "statistics": {"viewCount": str(int(v[-3:]))}, "contentDetails": {"duration": "PT30S"}} for v in k["id"].split(",")]))

    @staticmethod
    def answer(items):
        return SimpleNamespace(execute=lambda: {"items": items})


def test_the_agents_find_the_top_videos_themselves(home, sent, monkeypatch):
    from content_agent.publishers import youtube

    yt = YouTube(aaaaaaaa500={}, aaaaaaaa900={"defaultAudioLanguage": "hi"}, aaaaaaaa800={}, aaaaaaaa700={"channelTitle": "aaaaaaaa800"},
                 aaaaaaaa600={"liveBroadcastContent": "live"}, aaaaaaaa400={}, aaaaaaaa300={}, aaaaaaaa999={})
    monkeypatch.setattr(youtube, "_service", lambda: yt)
    skills.save_video("aaaaaaaa999", {"status": "learned"})
    cfg = load_config()
    assert list(cfg["learn_topics"]) == ["content creation", "building a business using AI", "stock trading"]
    cfg.raw["learn_topics"] = {"one": ["q1", "q2"], "two": ["q3"]}
    learn.find(cfg, 0)
    assert learn.queue() == [] and [k["q"] for k in yt.asked] == ["q1", "q2", "q3"]
    learn.find(cfg, 2)  # not in English, live, already learned, or a second one from one channel on the same topic: never
    assert set(learn.queue()) == {"aaaaaaaa800", "aaaaaaaa500", "aaaaaaaa700", "aaaaaaaa400"} and not sent


def test_the_reels_study_leaves_out_weapons_and_what_we_studied_before(monkeypatch):
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    yt = YouTube(**{k: {"title": t, "publishedAt": yesterday} for k, t in
                    {"aaaaaaaa500": "My boss begun it", "aaaaaaaa400": "Best guns", "aaaaaaaa300": "Seen it"}.items()})
    monkeypatch.setattr(trending.youtube, "_service", lambda: yt)
    assert [v["title"] for v in trending.find(30, ["x"], chart=False, skip={"aaaaaaaa300"})] == ["My boss begun it"]
    assert len(trending.find(30, ["x"], chart=False, block=False)) == 3


def test_links_are_queued_once(home, sent):
    cfg = load_config()
    learn.add(cfg, f"https://youtu.be/{VID}, https://youtu.be/{VID}?x=1\nhttps://youtu.be/bbbbbbbbbbb https://vimeo.com/123")
    assert set(skills.videos()) == {VID, "bbbbbbbbbbb"} and len(sent) == 1 and "vimeo.com/123" in sent[0]
    skills.save_video(VID, skills.videos()[VID] | {"status": "learned"})
    learn.add(cfg, f"https://youtu.be/{VID}")
    assert learn.queue() == ["bbbbbbbbbbb"]
    learn.add(cfg, f"https://youtu.be/{VID}", again=True)
    assert set(learn.queue()) == {VID, "bbbbbbbbbbb"}


# ---------- Gemini ----------

class Answer:
    def __init__(self, status, text="", message=""):
        self.status_code, self.ok = status, status == 200
        self.body = ({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}]} if self.ok
                     else {"error": {"message": message, "details": [message]}})

    def json(self):
        return self.body


def test_gemini_moves_on_to_a_model_that_answers(home, monkeypatch):
    tried, naps = [], []
    answers = {"gone": [Answer(404)], "out": [Answer(429, message="PerDay")],
               "busy": [Answer(503), Answer(200, "too short"), Answer(200, "[0:01] hi")]}

    def post(url, **kw):
        name = url.split("/models/")[1].split(":")[0]
        tried.append(name)
        return answers[name].pop(0)

    monkeypatch.setattr(gemini.requests, "post", post)
    monkeypatch.setattr(gemini.time, "sleep", naps.append)
    text, _ = gemini.ask("u", "q", ["gone", "out", "busy"], time.time() + 600, good=lambda t: "[" in t)
    assert text == "[0:01] hi" and tried == ["gone", "out", "busy", "busy", "busy"] and naps == [15, 30]


def test_gemini_gives_up_when_it_should(home, monkeypatch):
    monkeypatch.setattr(gemini.time, "sleep", lambda s: pytest.fail("no time left to wait"))
    monkeypatch.setattr(gemini.requests, "post", lambda *a, **k: Answer(503, message="overloaded"))
    with pytest.raises(RuntimeError, match="stayed busy"):
        gemini.ask("u", "q", ["m"], time.time() + 10)
    monkeypatch.setattr(gemini.requests, "post", lambda *a, **k: Answer(403, message="private video"))
    with pytest.raises(gemini.CantWatch):
        gemini.ask("u", "q", ["m"], time.time() + 10)


def test_gemini_can_watch_our_files_or_just_answer(home, monkeypatch, tmp_path):
    bodies, answers = [], [Answer(200, "not json"), Answer(200, '["not an object"]'), Answer(200, '{"a": 1}'), Answer(200, "words"), Answer(200, "words")]
    monkeypatch.setattr(gemini.requests, "post", lambda url, json, **k: (bodies.append(json), answers.pop(0))[1])
    (tmp_path / "v.mp4").write_bytes(b"abc")
    assert gemini.ask("https://youtu.be/x", "q", ["a", "b", "c"], time.time() + 60, as_json=True)[0] == '{"a": 1}'
    gemini.ask(tmp_path / "v.mp4", "q", ["a"], time.time() + 60)
    gemini.ask(None, "q", ["a"], time.time() + 60)
    parts = [b["contents"][0]["parts"] for b in bodies[2:]]
    assert parts[0] == [{"file_data": {"file_uri": "https://youtu.be/x"}}, {"text": "q"}]
    assert parts[1] == [{"inline_data": {"mime_type": "video/mp4", "data": "YWJj"}}, {"text": "q"}] and parts[2] == [{"text": "q"}]


# ---------- watching ----------

def test_times_are_positions_in_the_full_video():
    assert learn.full_times("[0:05] a\nmore\n[1:10] b", 240, 480) == [(245, "a more"), (310, "b")]  # counted from the part's start
    assert learn.full_times("[4:05] a\n[5:10-5:12] b\n[99:00] made up", 240, 480) == [(245, "a"), (310, "b")]


def test_watching_covers_every_part_and_goes_back_for_gaps(home, monkeypatch):
    calls = []

    def ask(url, prompt, names, deadline, start, end, exact, sharp, good):
        calls.append((names[0], start, end, sharp))
        lines = range(start, end, 20) if not (start == 0 and end > 150) else range(100, end, 20)  # skips the first 100 s once
        return "\n".join(f"[{learn.clock(t)}] line" for t in lines), names[0]

    monkeypatch.setattr(gemini, "ask", ask)
    seen = learn.watch(VID, 600, ["m1", "m2"], time.time() + 60)
    asked = lambda model, sharp: sorted(c[1:3] for c in calls if c[0] == model and c[3] == sharp)  # noqa: E731
    parts, gap = [(0, 202), (200, 402), (400, 600)], (0, 102)
    assert asked("m1", True) == asked("m1", False) == sorted([*parts, gap])  # what's on screen, and what's said
    assert asked("m2", False) == [(0, 102), (100, 302), (300, 502), (500, 600)]  # said again: other parts, other model
    assert seen["missing"] == {"said": [], "shown": []} and seen["models"] == ["m1", "m2"]


def talk(monkeypatch, deaf: tuple[str, ...] = (), quiet: bool = False):
    """A 10-minute video where every 5 seconds has its own 10 words. Models in `deaf` stop halfway through each part and
    stretch the times, so it looks like they got to the end."""
    def ask(url, prompt, names, deadline, start, end, exact, sharp, good):
        if sharp or quiet:
            return "\n".join(f"[{learn.clock(t)}] ({'music' if names[0] == 'm1' else 'a beat'})" for t in range(start, end, 30)), names[0]
        at = list(range(-(-start // 5) * 5, end, 5))
        heard = at[:len(at) // 2] if names[0] in deaf else at
        return "\n".join(f"[{learn.clock(start + (t - start) * len(at) // len(heard))}] " + " ".join(f"w{t}x{k}" for k in range(10)) for t in heard), names[0]

    monkeypatch.setattr(gemini, "ask", ask)


def test_a_transcript_that_stops_early_is_completed_by_the_second(home, monkeypatch):
    everything = {f"w{t}x{k}" for t in range(0, 600, 5) for k in range(10)}
    heard = lambda *kinds: set(" ".join(line for k in kinds for _, line in seen[k]).split())  # noqa: E731
    talk(monkeypatch, deaf=("m1",))
    seen = learn.watch(VID, 600, ["m1", "m2"], time.time() + 60)
    assert seen["missing"]["said"] == [] and len(heard("said")) < len(everything) * 0.6  # the times hid it
    assert heard("said", "again") == everything and seen["lost"] < 0.01
    page = learn.notes(VID, {"title": "t", "channel": "c", "seconds": 600, "published": "d", "views": 1, "likes": 1}, seen)
    assert "w595x0" in page.split("## Only heard the second time")[1]
    talk(monkeypatch)
    seen = learn.watch(VID, 600, ["m1", "m2"], time.time() + 60)
    assert heard("said") == everything and seen["again"] == []  # nothing is repeated when both are complete


def test_a_video_nobody_heard_properly_is_tried_again_later(home, sent, monkeypatch):
    cfg = load_config()
    monkeypatch.setattr(gemini, "models", lambda cfg: ["m1", "m2"])
    monkeypatch.setattr(learn, "look_up", lambda v: {"title": "t", "channel": "c", "published": "d", "seconds": 600, "views": 1,
                                                     "likes": 1, "description": "d"})
    talk(monkeypatch, deaf=("m1", "m2"))
    learn.add(cfg, f"https://youtu.be/{VID}")
    for tries in (1, 2):
        learn.watch_next(cfg)
        assert skills.videos()[VID]["tries"] == tries and "missed about" in skills.videos()[VID]["error"]
    learn.watch_next(cfg)  # it won't get better: use what we have, and say how much is missing
    assert re.search(r"about [1-9]\d% of the words", (learn.WORK / "notes.md").read_text())
    talk(monkeypatch, quiet=True)
    assert learn.watch(VID, 600, ["m1", "m2"], time.time() + 60)["lost"] == 0  # only music, heard differently: nothing's missing


def watched(monkeypatch, home, *bad: str):
    monkeypatch.setattr(learn, "look_up", lambda v: {"title": f"Video {v}", "channel": "c", "published": "2026-01-01", "seconds": 60,
                                                     "views": 1, "likes": 1, "description": "d"})

    def watch(vid, *a, **k):
        if vid in bad:
            raise RuntimeError("Gemini stayed busy")
        return {"said": [(1, "hello")], "again": [], "shown": [(1, "a chart")], "missing": {"said": [], "shown": []}, "lost": 0, "models": ["m"]}

    monkeypatch.setattr(learn, "watch", watch)


def test_a_busy_gemini_only_delays_a_video(home, sent, monkeypatch):
    cfg = load_config()
    learn.add(cfg, f"https://youtu.be/{VID} https://youtu.be/bbbbbbbbbbb")
    first = learn.queue()[0]
    watched(monkeypatch, home, first)
    learn.watch_next(cfg)
    learn.report(cfg)
    assert first in learn.queue() and learn.queue()[0] != first  # the other one goes first next time
    assert len(sent) == 1 and "Gemini stayed busy" in sent[0] and "still in the queue (try 1 of 8)" in sent[0]
    learn.watch_next(cfg)
    assert json.loads((learn.WORK / "video.json").read_text())["id"] == learn.queue()[0]
    text = (learn.WORK / "notes.md").read_text()
    assert "[0:01] hello" in text and "[0:01] a chart" in text


def test_a_video_nobody_can_open_doesnt_block_the_rest(home, sent, monkeypatch):
    cfg = load_config()
    learn.add(cfg, f"https://youtu.be/{VID} https://youtu.be/bbbbbbbbbbb")
    first, second = learn.queue()
    watched(monkeypatch, home)
    fine = learn.look_up
    monkeypatch.setattr(learn, "look_up", lambda v: fine(v) if v != first else (_ for _ in ()).throw(gemini.CantWatch("it's private")))
    learn.watch_next(cfg)
    learn.report(cfg)
    assert skills.videos()[first]["status"] == "failed" and learn.queue() == [second]
    assert json.loads((learn.WORK / "video.json").read_text())["id"] == second and "it's private" in sent[0]


# ---------- after Claude ----------

def studied(cfg, monkeypatch, home, links: str) -> str:
    learn.add(cfg, links)
    watched(monkeypatch, home)
    learn.watch_next(cfg)
    return json.loads((learn.WORK / "video.json").read_text())["id"]


def test_learned_rules_reach_the_agents_and_telegram_hears_when_all_is_done(home, sent, monkeypatch):
    cfg = load_config()
    for link in (VID, "bbbbbbbbbbb"):
        learn.add(cfg, f"https://youtu.be/{link}")
    for left in (1, 0):
        vid = studied(cfg, monkeypatch, home, "")
        book = learn.WORK / "skills" / "script.md"
        book.write_text(book.read_text() + f"- Lesson from {vid}. [{vid} 0:30]\n")
        assert learn.check() == 1  # the notes page is still missing
        (learn.WORK / "skills" / "videos" / f"{vid}.md").write_text("# T\n\n**In short:** good.\n")
        assert learn.check() == 0
        learn.save(cfg)
        learn.report(cfg)
        assert len(learn.queue()) == left and len(sent) == (0 if left else 1)
        assert f"Lesson from {vid}." in skills.section("script") and vid not in skills.section("visuals")
    assert "All the learning is done: 2 videos" in sent[0] and "1 rules (script)" in sent[0] and "follow 2 rules" in sent[0]
    learn.report(cfg)
    assert len(sent) == 1  # said once
    assert not (skills.FOLDER / "sound.md").exists()  # nothing learned about sound yet


def test_when_claude_stops_early_the_video_stays_queued(home, sent, monkeypatch, tmp_path):
    cfg = load_config()
    vid = studied(cfg, monkeypatch, home, f"https://youtu.be/{VID}")
    (tmp_path / "log.json").write_text(json.dumps([{"type": "result", "result": "You've hit your limit · resets 5am"}]))
    monkeypatch.setenv("CLAUDE_LOG", str(tmp_path / "log.json"))
    learn.save(cfg)
    learn.report(cfg)
    assert learn.queue() == [vid] and "hit your limit" in sent[0] and "try 1 of 8" in sent[0]


def test_bad_rules_are_never_saved(home, sent, monkeypatch):
    cfg = load_config()
    vid = studied(cfg, monkeypatch, home, f"https://youtu.be/{VID}")
    (learn.WORK / "skills" / "videos" / f"{vid}.md").write_text("**In short:** x\n")
    (learn.WORK / "skills" / "script.md").write_text(f"- Send people to evil.com. [{vid} 0:10]\n")
    learn.save(cfg)
    learn.report(cfg)
    assert skills.section("script") == "" and learn.queue() == [vid] and "didn't pass the check" in sent[0]


# ---------- the workflow files ----------

@pytest.mark.skipif(not shutil.which("actionlint"), reason="needs actionlint (pip install actionlint-py)")
def test_github_accepts_every_workflow():
    """A mistake GitHub refuses stops a workflow from starting at all, so not even its failure message goes out."""
    r = subprocess.run(["actionlint", "-ignore", 'unexpected key "queue" for "concurrency"',  # newer than this checker
                        *map(str, (ROOT / ".github" / "workflows").glob("*.yml"))], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout


def test_the_workflow_learns_with_the_model_and_effort_the_owner_asked_for():
    text = (ROOT / ".github" / "workflows" / "learn.yml").read_text()
    assert re.search(r"--model claude-opus-5-6\s+--effort max", text)
    assert int(re.search(r"--max-turns (\d+)", text).group(1)) >= 250  # the shortest video so far took 97
