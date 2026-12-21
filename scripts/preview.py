"""Render one still of every layout in every theme, to check the look without making a video.

    python scripts/preview.py            # writes previews/<theme>_<layout>.jpg
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from content_agent import render, scenes  # noqa: E402
from content_agent.config import ROOT, load_config  # noqa: E402
from content_agent.scenes import ChatMessage, SceneVisual  # noqa: E402

SAMPLES = [
    SceneVisual(layout="title", headline="Nobody texts their own *girlfriend* anymore", icon="📱", mascot="shocked"),
    SceneVisual(layout="big_number", headline="AI saved me *this much*", number="$10,000", subtext="per year, on one subscription", mascot="happy"),
    SceneVisual(layout="chat", headline="He let AI *reply* for a week", mascot="smug", messages=[
        ChatMessage(from_me=False, text="Why do you text so perfectly now?"),
        ChatMessage(from_me=True, text="Just thoughtful I guess 😇"),
        ChatMessage(from_me=False, text="Babe. You said 'certainly!' twice."),
    ]),
    SceneVisual(layout="list", headline="3 AI tricks that feel *illegal*", mascot="thinking",
                items=["Summarize any PDF", "Rewrite emails in your voice", "Plan meals from your fridge"]),
    SceneVisual(layout="compare", headline="Most people vs *you*", left_label="Most people", right_label="You", mascot="smug",
                items=["Pay for 6 apps", "Do it by hand"], right_items=["One AI chat", "Done in 5 min"]),
    SceneVisual(layout="app", headline="Just *ask* it like this", mascot="happy",
                prompt="Turn my bank statement into a budget",
                items=["Rent: 38% of income", "Food delivery: $412/mo", "Cut 3 subscriptions → save $46"]),
    SceneVisual(layout="chart", headline="Where the money *really* goes", mascot="sad",
                items=["Rent", "Food", "Subs", "Fun"], values=[1400, 620, 180, 300]),
    SceneVisual(layout="quote", headline="Work smarter, not longer.", mascot="none"),
    SceneVisual(layout="story", headline="When the AI works the *night shift*", human="sleeping", icon="📱", mascot="happy"),
    SceneVisual(layout="story", headline="Wait, it posted *50 videos*?", human="shocked", mascot="smug"),
    SceneVisual(layout="step", headline="Open your *camera roll*", number="2", icon="📸", mascot="none"),
    SceneVisual(layout="comment", headline="Comment *BRUH*", prompt="BRUH", subtext="if this got you", mascot="happy"),
]

cfg = load_config()
out_dir = ROOT / "previews"
out_dir.mkdir(exist_ok=True)
themes = cfg["themes"] if "--all" in sys.argv else cfg["themes"][:2]
for theme in themes:
    for k, v in enumerate(SAMPLES):
        words = [{"w": w, "s": 0.1 + i * 0.3, "e": 0.4 + i * 0.3} for i, w in enumerate("this is what the captions look like".split())]
        page = scenes.scene_html(v, theme, words, 4.0, k, len(SAMPLES), offset=4.0, timer=v.layout == "step")
        dest = out_dir / f"{theme['name'].lower()}_{v.layout}_{k}.jpg"
        render.still(page, 3.0, dest)
        print(dest)
