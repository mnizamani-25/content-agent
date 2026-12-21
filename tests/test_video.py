"""Builds a real video from a script with the real renderer (stand-in voice, so no model download)."""
import os
import shutil
import subprocess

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
    dur = video.duration_of(out)
    expected = 2 * (1.2 + video.SCENE_PAD) + video.END_PAD
    assert abs(dur - expected) < 0.2, dur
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
