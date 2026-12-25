"""Let Gemini (free) watch and listen to one of our videos and say what's wrong with it, second by second.

    python scripts/watch_ours.py video.mp4 > review.md

We can check pictures here, but not how a voice sounds: this is the ear."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from content_agent import gemini, skills  # noqa: E402
from content_agent.config import load_config  # noqa: E402

ASK = """You're a picky editor of 3D comedy Shorts with millions of views. Watch and LISTEN to this video of ours twice. Be blunt and
concrete: no praise unless it's earned, no general advice. Only report what you really see or hear, with its time.

1. **What happens**, in two sentences, and what the joke is. If you didn't get it, say so.
2. **Voices**: for every line, in a table: time, who speaks, the exact words you hear, how it's said (tone, speed), and a score 1-10
   for how much it sounds like a real, funny actor. Point out robotic, garbled, cut-off or misread words, wrong emotions, voices that
   sound alike, and lines that drag.
3. **Lips and timing**: do the lips match the words? Any gap where nothing happens? Any line that comes too early or too late?
4. **Sound**: can you hear every word easily? Music too loud, too quiet, or wrong for the mood? Effects that help or annoy? Anything harsh?
5. **Pictures**: anything that looks broken, stiff, empty, too dark, cut off, or hidden behind text; shots that last too long.
6. **Scores 1-10** next to the best 3D comedy Shorts of today: look, voices, sound, pace, how funny.
7. **The 5 changes** that would help most, best first, each one line."""


def main() -> int:
    video = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as d:
        small = Path(d) / "small.mp4"  # it only takes 19 MB
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", "scale=540:-2,fps=30", "-c:v", "libx264", "-crf", "26", "-c:a", "aac", "-b:a", "192k", str(small)], check=True)
        text, model = gemini.ask(small, ASK + skills.section("script", "visuals", "sound"), gemini.models(load_config()), time.time() + 600)
    print(f"# {video.stem}\n\n_{model}_\n\n{text.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
