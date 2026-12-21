"""Records the animated scene pages into an MP4 with headless Chromium, frame by frame."""
from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

FPS = 60  # default; config.yaml `fps` overrides
# Software WebGL (SwiftShader) so 3D scenes render on machines without a GPU, like GitHub Actions.
GL_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
SEEK = """t => { document.getAnimations().forEach(a => { a.pause(); a.currentTime = t * 1000; }); window.tick(t); }"""


def render(pages: list[tuple[str, float]], out: Path, fps: int = FPS) -> None:
    """pages: [(html, seconds)]. Writes a silent 1080x1920 video at `fps` frames per second."""
    from playwright.sync_api import sync_playwright

    ff = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-profile:v", "high", "-level", "4.2", "-r", str(fps), "-g", str(fps * 2), str(out)],
        stdin=subprocess.PIPE,
    )
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None, args=GL_ARGS)
            for k, (html, seconds) in enumerate(pages):
                page = browser.new_page(viewport={"width": 1080, "height": 1920})  # fresh page: no state leaks between scenes
                page.set_content(html, wait_until="load")
                page.evaluate("() => document.fonts.ready.then(() => fitAll())")
                frames = max(1, round(seconds * fps))
                for i in range(frames):
                    page.evaluate(SEEK, i / fps)
                    ff.stdin.write(page.screenshot(type="jpeg", quality=90))
                page.close()
                log.info("Rendered scene %d/%d (%d frames)", k + 1, len(pages), frames)
            browser.close()
    finally:
        ff.stdin.close()
        if ff.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding frames")


def still(html: str, at: float, out: Path) -> None:
    """Save one frame of a scene as an image (for previews and tests)."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None, args=GL_ARGS)
        page = browser.new_page(viewport={"width": 1080, "height": 1920})
        page.set_content(html, wait_until="load")
        page.evaluate("() => document.fonts.ready.then(() => fitAll())")
        page.evaluate(SEEK, at)
        page.screenshot(path=str(out), type="jpeg", quality=90)
        browser.close()
