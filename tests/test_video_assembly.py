"""Runs the real ffmpeg assembly with stand-in clips and voices (no Runway or Claude calls)."""
import shutil
import subprocess
from pathlib import Path

import pytest

from content_agent import video
from content_agent.config import Config
from content_agent.script import Scene, Script
from content_agent.strategy import Plan

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    counter = {"n": 0}

    def fake_voice(text):
        counter["n"] += 1
        p = src / f"v{counter['n']}.mp3"
        _ff("-f", "lavfi", "-i", "sine=frequency=440:duration=3.2", str(p))
        return str(p)

    def fake_image(prompt, ref, seed):
        return f"img-{seed}"

    def fake_clip(image_url, motion, seconds, seed):
        p = src / f"c{seed}.mp4"
        # 1280x720 so the crop-to-vertical path is exercised; shorter than the voice so freeze-frame is too
        _ff("-f", "lavfi", "-i", "testsrc=size=1280x720:rate=24:duration=2", "-pix_fmt", "yuv420p", str(p))
        return str(p)

    monkeypatch.setattr(video, "gen_voice", fake_voice)
    monkeypatch.setattr(video, "gen_image", fake_image)
    monkeypatch.setattr(video, "gen_clip", fake_clip)
    monkeypatch.setattr(video, "_download", lambda url, dest: Path(shutil.copy(url, dest)))
    calls = {"frame_checks": 0}

    def fake_check(out, timeline, work, cfg):
        calls["frame_checks"] += 1
        return [1] if calls["frame_checks"] == 1 else []  # first check flags scene 1 as broken

    monkeypatch.setattr(video, "frame_check", fake_check)
    monkeypatch.setattr(video, "package", lambda *a: {"caption": "c", "youtube_title": "t", "cover_ms": 1000})
    return calls


def test_make_video_end_to_end(tmp_path, fakes):
    cfg = Config({"video_styles": [{"name": "Linocut", "prompt": "linocut"}]})
    plan = Plan(topic="t", niche="AI & tech", angle="a", funny=False, hook_pattern="p",
                hook_line="h", style="Linocut", why="w")
    script = Script(title="T", sources_needed=[], scenes=[
        Scene(narration="Nobody in this town texts their own girlfriend", visual="v", on_screen_text="NOBODY TEXTS"),
        Scene(narration="He lets ChatGPT text her, {and} she lets ChatGPT reply", visual="v", on_screen_text=""),
        Scene(narration="Follow for more", visual="v", on_screen_text=""),
    ])
    out = tmp_path / "reel.mp4"
    result = video.make_video(plan, script, cfg, tmp_path / "work", out)

    assert out.exists()
    assert result["regenerated_scenes"] == [1] and result["frame_issues_remaining"] == []
    dur = video.duration_of(out)
    assert abs(dur - 3 * 3.45) < 0.5, dur  # each scene = voice length + 0.25s
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout
    assert probe.strip() == "720,1280"
    assert "(AND)" in (tmp_path / "work" / "captions.ass").read_text()  # braces escaped
