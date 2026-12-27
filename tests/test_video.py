"""Builds a real video from a script with the real renderer (stand-in voice, so no model download)."""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from content_agent import scenes, tts, video
from content_agent.config import load_config
from content_agent.scenes import ChatMessage, SceneVisual
from content_agent.script import Scene, Script


def _browser_ok() -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None).close()
        return True
    except Exception:
        return False


needs_tools = pytest.mark.skipif(not (shutil.which("ffmpeg") and _browser_ok()), reason="needs ffmpeg + Chromium")


def test_scene_html_escapes_text_and_highlights():
    v = SceneVisual(layout="title", headline="Use <b>this</b> *trick*", icon="🔥")
    page = scenes.scene_html(v, load_config()["themes"][0], [{"w": "<x>", "s": 0, "e": 1}], 2.0, 0, 1)
    assert "<b>this</b>" not in page and "&lt;b&gt;this&lt;/b&gt;" in page
    assert 'class="w hl"' in page and ">trick<" in page


def test_number_parts():
    assert scenes._number_parts("$10,000/mo") == ("$", 10000.0, "/mo", 0)
    assert scenes._number_parts("4.2x") == ("", 4.2, "x", 1)


def test_word_times_cover_the_line():
    w = tts.word_times("Hello there, world.", 2.0)
    assert [x["w"] for x in w] == ["Hello", "there,", "world."]
    assert w[0]["s"] >= 0 and abs(w[-1]["e"] - 2.0) < 1e-6


@needs_tools
def test_build_real_video(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "speak", lambda text, voice="", speed=1.0: (0.1 * np.sin(np.linspace(0, 900, int(1.2 * tts.SAMPLE_RATE)))).astype(np.float32))
    script = Script(title="t", sources_needed=[], music_mood="funny", scenes=[
        Scene(narration="Nobody texts their own girlfriend anymore.",
              visual=SceneVisual(layout="title", headline="Nobody *texts*", icon="📱", mascot="shocked")),
        Scene(narration="He lets AI do it.", visual=SceneVisual(layout="chat", headline="AI *replies*",
              messages=[ChatMessage(from_me=False, text="hi"), ChatMessage(from_me=True, text="hello!")])),
    ])
    cfg = load_config()
    out = tmp_path / "v.mp4"
    timeline = video.build(script, cfg["themes"][1], cfg, tmp_path / "work", out)
    assert len(timeline) == 2
    sheets = video.stills(out, timeline * 5)  # every scene is on one, 8 to a picture
    assert [s.name for s in sheets] == ["v-scenes-1.jpg", "v-scenes-2.jpg"] and all(s.stat().st_size > 10_000 for s in sheets)
    dur = video.duration_of(out)
    assert abs(dur - timeline[-1]["end"]) < 0.1 and 2.9 < dur < 3.6, dur  # two 1.2 s lines, short pauses, a held ending
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                           "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.strip()
    assert size == "1080,1920"


def test_voice_presets_and_fallback(tmp_path, monkeypatch):
    cfg = load_config()
    assert tts.preset(cfg, "calm")["voice"] == "am_michael"
    assert tts.preset(cfg, "nope")["name"] == cfg["default_voice"]
    calls = []
    monkeypatch.delenv("CHATTERBOX_PYTHON", raising=False)
    monkeypatch.setattr(tts, "speak", lambda text, voice="", speed=1.0: calls.append(voice) or np.zeros(2400, np.float32))
    tts.say("Hello there", tts.preset(cfg, "upbeat_hype"), tmp_path)  # Chatterbox missing: uses its Kokoro look-alike
    tts.say("Hello there", tts.preset(cfg, "upbeat_hype"), tmp_path)  # second time comes from the cache
    assert calls == ["am_fenrir"]


def test_3d_scenes_build_pages():
    from content_agent.scenes import SceneVisual, scene_html
    from content_agent.script import Script

    script = Script.model_validate_json(Path("examples/skit3d.json").read_text())
    theme = {"bg1": "#000", "bg2": "#111", "text": "#fff", "accent": "#fc0", "accent2": "#0cf", "card": "#222"}
    words = [{"w": "Hi", "s": 0.1, "e": 0.3}]
    page = scene_html(script.scenes[1].visual, theme, words, 2.0, 1, 5, speaker="bot")
    assert "SPEC3D" in page and '"mode": "skit"' in page and '"speaker": 1' in page and 'class="bot' not in page
    cut = SceneVisual(layout="cutaway", headline="How it works",
                      parts=[{"shape": "box", "size": [1, 1, 1], "label": "Block"}],
                      flows=[{"points": [[0, 0, 0], [1, 1, 0], [2, 0, 0]], "label": "Heat"}])
    page = scene_html(cut, theme, words, 2.0, 0, 1)
    assert '"mode": "cutaway"' in page and "Block" in page


def test_sound_effects_and_music(tmp_path):
    import soundfile as sf
    from content_agent import sfx

    for name in sfx.NAMES:
        x = sfx.effect(name)
        assert len(x) > 10 and np.isfinite(x).all(), name
    out = sfx.track([(0.1, "whoosh"), (0.5, "cash"), (1.0, "fail")], 3.0, tmp_path / "s.wav")
    y, sr = sf.read(out)
    assert sr == sfx.SR and abs(len(y) / sr - 3.0) < 0.01 and np.max(np.abs(y)) <= 0.96
    for mood in sfx.STYLES:
        y, _ = sf.read(sfx.music(mood, 5.0, tmp_path / f"{mood}.wav"))
        assert 0.3 < np.max(np.abs(y)) <= 0.81


def test_sounds_mark_what_changes_not_every_cut():
    """A skit is about 12 quick shots now: a whoosh, a sting and a cash register on each of them is just noise."""
    from content_agent import sfx
    from content_agent.script import Scene

    def shot(room, moods, icon="", layout="skit3d"):
        return Scene(visual={"layout": layout, "headline": "h", "setting3d": room, "cast": ["guy", "boss"], "moods": moods, "icon": icon})

    shots = [shot("office", ["happy", "angry"], "💸"), shot("office", ["happy", "angry"], "💸"),  # only another camera
             shot("office", ["panicking", "angry"], "💸"),  # one mood changes
             shot("callcenter", ["panicking", "angry"], "💸"),  # somewhere else
             shot("office", [], layout="title")]
    heard = [[name for _, name in sfx.cues_for_scene(s, 0, 3, b)] for b, s in zip([None, *shots], shots)]
    assert heard == [["thud", "cash"], [], ["alarm"], ["whoosh", "alarm", "cash"], ["whoosh", "pop"]]


def test_clip_captions(tmp_path):
    from content_agent import clipper

    words = [{"w": w, "s": 10 + i * 0.4, "e": 10.3 + i * 0.4} for i, w in enumerate("chat is not ready for this".split())]
    clip = clipper.Clip(start=9.5, end=13, title="Chat broke him", caption="c", layout="stack", cam=[0.7, 0.0, 0.3, 0.3])
    ass = clipper.captions_ass(words, clip, tmp_path / "c.ass").read_text()
    assert "Dialogue: 0,0:00:00.50," in ass and "Chat broke him" in ass
    assert "vstack" in clipper._layout_filter(clip, 1920, 1080)
    assert clipper._ts(3725.5) == "1:02:05.50"


def test_several_reels_a_day(monkeypatch):
    import datetime as dt
    from content_agent import __main__ as cli, daily, state
    from content_agent.config import load_config

    cfg = load_config()
    day = cfg.now().date().isoformat()
    posts = [{"id": day, "date": day, "status": "posted", "posted_at": cfg.now().replace(hour=12).isoformat()},
             {"id": f"{day}-2", "date": day, "status": "approved", "video": {}, "platforms": {}}]
    monkeypatch.setattr(state, "posts", lambda: posts)
    assert daily.post_id_for(cfg, False) is None
    assert daily.post_id_for(cfg, False, extra=True) == f"{day}-3"

    saved = []
    monkeypatch.setattr(state, "save_posts", lambda p: saved.append(True))
    monkeypatch.setattr(cli.approval, "read_decisions", lambda p: {})
    picked = []
    monkeypatch.setattr(cli, "feature_ready", lambda f: (picked.append(f), False)[1])
    monkeypatch.setattr(cli.approval, "notify", lambda t: None)
    cfg.raw["post_on_approval"] = False
    for hour, expect_post in ((11, False), (13, False), (16, True)):
        picked.clear()
        monkeypatch.setattr(type(cfg), "now", lambda self, h=hour, base=cfg.now(): base.replace(hour=h, minute=30))
        cli.cmd_post(cfg, now=False)
        assert bool(picked) == expect_post, hour


def test_approve_tap_posts_right_away(monkeypatch, tmp_path):
    from content_agent import __main__ as cli, approval, state
    from content_agent.config import load_config

    cfg = load_config()
    day = cfg.now().date().isoformat()
    posts = [{"id": day, "date": day, "status": "awaiting_approval", "video": {"youtube_title": "t", "caption": "c", "cover_ms": 0}, "platforms": {}},
             {"id": f"{day}-2", "date": day, "status": "awaiting_approval", "video": {}, "platforms": {}}]
    monkeypatch.setattr(approval, "DECISIONS", tmp_path)
    approval.save_decision(day, "approve")
    approval.save_decision(f"{day}-2", "skip")
    monkeypatch.setattr(state, "posts", lambda: posts)
    monkeypatch.setattr(state, "save_posts", lambda p: None)
    monkeypatch.setattr(approval, "secret", lambda k: "")
    monkeypatch.setattr(cli, "feature_ready", lambda f: f == "youtube")
    monkeypatch.setattr(cli.publishers, "way", lambda name: "direct" if name == "youtube" else "")
    monkeypatch.setattr(cli, "_ensure_video", lambda p: tmp_path / "v.mp4")
    sent = []
    monkeypatch.setattr(cli.approval, "notify", sent.append)
    from content_agent.publishers import youtube
    monkeypatch.setattr(youtube, "publish", lambda *a, **k: {"url": "https://youtu.be/x"})
    monkeypatch.setattr(type(cfg), "now", lambda self, base=cfg.now(): base.replace(hour=7, minute=5))  # before any slot
    cli.cmd_post(cfg, now=False)
    assert posts[0]["status"] == "posted" and posts[1]["status"] == "skipped"
    assert not list(tmp_path.glob("*.json"))
    assert any("youtu.be/x" in m for m in sent)


class FakeYouTube:
    """Just enough of the YouTube API: what's on the channel, and a count of uploads."""
    def __init__(self, titles, published):
        self.items = [{"snippet": {"title": t, "publishedAt": published, "resourceId": {"videoId": f"id{i}"}}} for i, t in enumerate(titles)]
        self.inserted = []

    def channels(self): return self
    def playlistItems(self): return self
    def videos(self): return self

    def list(self, part, **kw):
        import types
        body = {"items": [{"contentDetails": {"relatedPlaylists": {"uploads": "UU1"}}}]} if part == "contentDetails" else {"items": self.items}
        return types.SimpleNamespace(execute=lambda: body)

    def insert(self, part, body, media_body):
        import types
        self.inserted.append(body["snippet"]["title"])
        return types.SimpleNamespace(next_chunk=lambda: (None, {"id": "new"}))


def test_same_video_never_goes_up_twice(monkeypatch, tmp_path):
    import datetime as dt
    from content_agent.publishers import youtube

    (tmp_path / "v.mp4").write_bytes(b"x")
    now = dt.datetime.now(dt.timezone.utc)
    yt = FakeYouTube(["Help Desk #4 #Shorts"], now.isoformat().replace("+00:00", "Z"))
    monkeypatch.setattr(youtube, "_service", lambda *a, **k: yt)
    assert youtube.publish(tmp_path / "v.mp4", "Help Desk #4", "d")["url"].endswith("/id0") and not yt.inserted
    assert youtube.publish(tmp_path / "v.mp4", "Help Desk #5", "d")["id"] == "new" and yt.inserted == ["Help Desk #5 #Shorts"]
    old = FakeYouTube(["Help Desk #4 #Shorts"], "2020-01-01T00:00:00Z")  # an old video with the same title doesn't count
    monkeypatch.setattr(youtube, "_service", lambda *a, **k: old)
    assert youtube.publish(tmp_path / "v.mp4", "Help Desk #4", "d")["id"] == "new"


def test_each_upload_is_saved_before_the_next(monkeypatch, tmp_path):
    from content_agent import __main__ as cli, state
    from content_agent.config import load_config

    cfg = load_config()
    day = cfg.now().date().isoformat()
    posts = [{"id": f"{day}-{n}", "date": day, "status": "approved", "video": {"youtube_title": f"t{n}", "caption": "c", "cover_ms": 0}, "platforms": {}}
             for n in (1, 2)]
    order = []
    monkeypatch.setattr(state, "save_posts", lambda p: None)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **k: (order.append(cmd[1]), type("R", (), {"returncode": 0, "stderr": ""}))[1])
    monkeypatch.setattr(cli, "feature_ready", lambda f: f == "youtube")
    monkeypatch.setattr(cli, "_publish", lambda cfg, p: (order.append(p["id"]), True)[1])
    assert cli._post_approved(cfg, posts, every=True) == 0
    assert order == [f"{day}-1", f"Posted {day}-1", f"{day}-2", f"Posted {day}-2"]


def test_every_run_that_keeps_memory_starts_from_the_newest_commit():
    from pathlib import Path

    for f in Path(".github/workflows").glob("*.yml"):
        text = f.read_text()
        if "commit_state.sh" in text or "content_agent listen" in text:
            assert text.count("actions/checkout@") == text.count("ref: ${{ github.ref_name }}"), f.name
