"""Scene specs (what the script agent writes) and the HTML that animates them.

Every scene is a 1080x1920 web page built from one of a few layouts, animated with CSS.
render.py records it frame by frame, so videos cost nothing to make: no AI video credits.
"""
from __future__ import annotations

import html
import json
import re
from typing import Literal

from .scenes3d import CSS3D, GUIDE, Camera, Character, Flow, Part, Set3D, script_tag
from pydantic import BaseModel, Field, field_validator

Layout = Literal["title", "big_number", "chat", "list", "compare", "app", "chart", "quote", "story", "step", "comment",
                 "skit3d", "cutaway"]
Mood = Literal["happy", "shocked", "thinking", "smug", "sad", "none"]
HumanMood = Literal["sleeping", "happy", "shocked", "thinking", "smug", "panicking", "crying", "sweating", "angry", "laughing"]
SkitMood = Literal["neutral", "sleeping", "happy", "shocked", "thinking", "smug", "panicking", "crying", "sweating", "angry", "laughing",
                   "deadpan", "confused", "sad"]


class ChatMessage(BaseModel):
    from_me: bool
    text: str


class SceneVisual(BaseModel):
    layout: Layout
    headline: str  # big on-screen text, max ~8 words. Wrap 1-2 key words in *asterisks* to color them.
    subtext: str = ""
    icon: str = ""  # one emoji, for title layouts
    number: str = ""  # big_number, e.g. "$10,000", "73%", "4.2x"
    items: list[str] = Field(default_factory=list)  # list/compare(left)/chart labels/app response lines
    right_items: list[str] = Field(default_factory=list)  # compare (right side)
    left_label: str = ""
    right_label: str = ""
    values: list[float] = Field(default_factory=list)  # chart bar values, same order as items
    messages: list[ChatMessage] = Field(default_factory=list)  # chat
    prompt: str = ""  # app: what gets typed into the AI box
    mascot: Mood = "happy"
    human: HumanMood = "happy"  # story: the character's reaction
    who: Literal["guy", "boss"] = "guy"  # story: the young guy with round glasses, or the white-haired boss
    setting: Literal["night", "office"] = "night"  # story: his desk at night, or a bright office in the day
    # 3D layouts (see scenes3d.GUIDE)
    cast: list[Character] = Field(default_factory=list)
    moods: list[SkitMood] = Field(default_factory=list)
    setting3d: Set3D = "office"
    camera: Camera = "push_in"  # both 3D layouts
    # skit3d staging, one entry per cast member (see scenes3d.GUIDE)
    actions: list[str] = Field(default_factory=list)  # what they do with their hands: "point", or "phone+shrug" (one after the other)
    holds: list[str] = Field(default_factory=list)  # what's in their hands: "phone", "tablet:dead", "gift"...
    signs: list[str] = Field(default_factory=list)  # a floating sign above their head: "4%|red"
    state: list[str] = Field(default_factory=list)  # what's different about the place in this scene: "lights off"
    shots: list[str] = Field(default_factory=list)  # 1-3 camera shots, in order: "medium guy", "closeup boss", "two guy", "insert tablet"
    card: str = ""  # a few words over the start of the scene, for a jump in time: "5 minutes later"
    parts: list[Part] = Field(default_factory=list)
    flows: list[Flow] = Field(default_factory=list)
    # game-screen overlay (when the script's `hud` is on)
    wanted: int = 0  # 0-5 wanted stars lit in this scene
    objective: str = ""  # mission text at the bottom, e.g. "Get the *milk* before mom gets home"
    banner: Literal["", "passed", "failed", "wasted", "busted"] = ""  # big end banner in this scene (usually the last)

    @field_validator("actions", "holds", "state", "shots")
    @classmethod
    def _known(cls, got: list[str], info):
        """Say which words the 3D studio knows, instead of silently doing something else."""
        from .studio import act

        for x in got:
            if info.field_name == "actions":
                bad = [a for a in x.split("+") if a and a not in act.POSES and a not in ("nod", "shake")]
                known = sorted([*act.POSES, "nod", "shake"])
            elif info.field_name == "holds":
                bad, known = [x] if x and x.split(":")[0] not in act.THINGS else [], act.THINGS
            elif info.field_name == "state":
                bad, known = [x] if x.split("@")[0] not in act.STATES else [], act.STATES
            else:
                bad, known = [x] if x.split(" ")[0] not in act.SIZES else [], act.SIZES
            if bad:
                raise ValueError(f"{info.field_name}: {bad[0]!r} doesn't exist. Pick from: {', '.join(known)}")
        return got


LAYOUT_GUIDE = """Each scene's `visual` picks ONE layout:
- title: headline + one big emoji `icon`. Use for hooks, reveals and punchlines.
- big_number: a stat that counts up. `number` like "$10,000" or "73%", `subtext` says what it means.
- chat: 2-4 text-message bubbles (`messages`, from_me true/false, max 12 words each). Great for skits and "I let AI text..." stories.
- list: 2-4 short `items` (max 5 words each) that pop in with checkmarks.
- compare: `left_label` vs `right_label` (e.g. "Most people" vs "You"), 2-3 `items` (left) and `right_items` (right).
- app: a generic AI assistant window: `prompt` gets typed, then 1-3 response lines in `items`. Never name or imitate a real app's branding.
- chart: 3-5 bars, `items` = labels, `values` = numbers. Only real, sourced numbers.
- quote: one short line of text typed out in big letters (in `headline`).
- story: a cartoon scene for skits: a guy with big round glasses at his desk at night, laptop glowing.
  `who`: guy (young, big round glasses) or boss (white hair, tie). `setting`: night (desk at night) or office.
  `human` is the reaction: sleeping, happy, shocked, thinking, smug, panicking, crying, sweating. `icon` is an optional prop
  emoji on the desk that shakes (📱 for a buzzing phone, ☕, 💸). Headline is the line that sets the moment,
  e.g. "When the AI works the *night shift*". Use 1-3 story scenes in a row to tell a mini-story.
- step: one step of a how-to. `number` is the step number ("1"), headline is the action ("Open your camera
  roll"), `icon` one emoji. Pair with the script's `timer` for a "speedrun" tutorial.
- comment: the end card asking people to comment a word. headline like 'Comment *BRUH*', `prompt` is the
  word typed into the comment box, `subtext` says why ("if this got you", "for the guide").
Headline max ~8 words. Mark 1-2 key words with *asterisks* to highlight them.
`mascot` is the channel's little robot's reaction: happy, shocked, thinking, smug, sad, or none.
Use a different layout from the previous scene when you can; variety keeps people watching.
Game-screen videos (script `hud: true`): every scene gets a mini-map, health bar and wanted stars, like an
open-world game. Per scene set `wanted` (0-5 stars, raise it as things escalate), `objective` (the mission line,
one *highlighted* word) and on the last scene `banner`: passed (MISSION PASSED), failed (MISSION FAILED), wasted, or busted.

""" + GUIDE


def _e(s: str) -> str:
    return html.escape(s or "", quote=True)


def _rich(s: str) -> str:
    """Escape text and turn *word* into highlighted spans, split into animated words."""
    out, i = [], 0
    for part in re.split(r"(\*[^*]+\*)", s or ""):
        if not part:
            continue
        hl = part.startswith("*") and part.endswith("*")
        lead = re.match(r"^[.,!?;:'’)]+", part) if not hl else None
        if lead and out:  # punctuation right after a highlight sticks to it ("*50 videos*?")
            out[-1] = out[-1].replace("</span>", _e(lead.group(0)) + "</span>")
            part = part[lead.end():]
        for word in part.strip("*").split():
            cls = "w hl" if hl else "w"
            out.append(f'<span class="{cls}" style="animation-delay:{0.12 + i * 0.07:.2f}s">{_e(word)}</span>')
            i += 1
    return " ".join(out)


def _number_parts(s: str) -> tuple[str, float, str, int]:
    m = re.search(r"-?\d[\d,]*\.?\d*", s or "")
    if not m:
        return s, 0.0, "", 0
    num = m.group(0).replace(",", "")
    decimals = len(num.split(".")[1]) if "." in num else 0
    return s[: m.start()], float(num), s[m.end():], decimals


MASCOT = """
<div class="bot mood-{mood}">
  <div class="antenna"><i></i></div>
  <div class="head"><div class="face">
    <div class="eye l"></div><div class="eye r"></div><div class="mouth"></div>
  </div></div>
  <div class="body"><div class="arm l"></div><div class="arm r"></div><div class="chest"></div></div>
  {bubble}
</div>"""


def person(who: str, mood: str, talking: bool = False, extra: str = "") -> str:
    zz = '<div class="zz"><i>z</i><i>z</i><i>Z</i></div>' if mood == "sleeping" else ""
    tears = '<div class="tear l"></div><div class="tear r"></div>' if mood == "crying" else ""
    sweat = '<div class="sweat"></div>' if mood in ("sweating", "panicking") else ""
    tie = '<div class="tie"></div>' if who == "boss" else ""
    return (f'<div class="guy who-{who} h-{mood}{" talk" if talking else ""}{extra}"><div class="hair"></div><div class="hface">'
            f'<div class="glass l"><i></i></div><div class="glass r"><i></i></div><div class="bridge"></div>'
            f'<div class="hmouth"></div><div class="blush l"></div><div class="blush r"></div>{tears}{sweat}</div>{zz}'
            f'<div class="shirt">{tie}</div></div>')


def _mid(v: SceneVisual, dur: float, talking: bool = False) -> str:
    L = v.layout
    if L == "title":
        return f'<div class="icon pop" style="animation-delay:.35s">{_e(v.icon) or "✨"}</div>'
    if L == "big_number":
        pre, num, suf, dec = _number_parts(v.number)
        return (f'<div class="numwrap pop"><div class="num" data-pre="{_e(pre)}" data-to="{num}" data-suf="{_e(suf)}" '
                f'data-dec="{dec}">{_e(v.number)}</div>'
                f'<div class="numlabel rise" style="animation-delay:.9s">{_e(v.subtext)}</div></div>')
    if L == "chat":
        n = max(1, len(v.messages))
        step = max(0.5, (dur - 0.6) / (n + 0.5))
        bubbles = "".join(
            f'<div class="bub {"me" if m.from_me else "them"} pop" style="animation-delay:{0.3 + k * step:.2f}s">{_e(m.text)}</div>'
            for k, m in enumerate(v.messages[:4]))
        return f'<div class="chat"><div class="chathead"><span class="dot"></span>Messages</div>{bubbles}</div>'
    if L == "list":
        n = max(1, len(v.items))
        step = max(0.35, (dur - 0.8) / (n + 0.5))
        rows = "".join(f'<div class="row slide" style="animation-delay:{0.4 + k * step:.2f}s"><b>✓</b><span>{_e(t)}</span></div>'
                       for k, t in enumerate(v.items[:4]))
        return f'<div class="list">{rows}</div>'
    if L == "compare":
        lrows = "".join(f'<div class="crow">✗ {_e(t)}</div>' for t in v.items[:3])
        rrows = "".join(f'<div class="crow">✓ {_e(t)}</div>' for t in v.right_items[:3])
        return (f'<div class="compare"><div class="col left slide" style="animation-delay:.3s"><h3>{_e(v.left_label or "Before")}</h3>{lrows}</div>'
                f'<div class="vs pop" style="animation-delay:.6s">VS</div>'
                f'<div class="col right slide" style="animation-delay:{min(1.2, dur / 3):.2f}s"><h3>{_e(v.right_label or "After")}</h3>{rrows}</div></div>')
    if L == "app":
        type_end = 0.4 + len(v.prompt) / 28
        lines = "".join(f'<div class="resp rise" style="animation-delay:{type_end + 0.3 + k * 0.45:.2f}s">{_e(t)}</div>'
                        for k, t in enumerate(v.items[:3]))
        return (f'<div class="app pop"><div class="bar"><i></i><i></i><i></i><span>AI assistant</span></div>'
                f'<div class="input"><span class="type" data-start="0.4" data-text="{_e(v.prompt)}"></span><span class="caret">|</span></div>'
                f'{lines}</div>')
    if L == "chart":
        vals = v.values[: len(v.items)] or [1]
        top = max(vals) or 1
        bars = "".join(
            f'<div class="barcol"><div class="val rise" style="animation-delay:{0.9 + k * 0.15:.2f}s">{val:g}</div>'
            f'<div class="bar grow" style="height:{max(4, 100 * val / top):.0f}%;animation-delay:{0.3 + k * 0.15:.2f}s"></div>'
            f'<div class="lab">{_e(lab)}</div></div>'
            for k, (lab, val) in enumerate(zip(v.items[:5], vals)))
        return f'<div class="chart">{bars}</div>'
    if L == "story":
        prop = f'<div class="prop">{_e(v.icon)}</div>' if v.icon else ""
        window = ('<div class="window"><i class="moon"></i><b></b><b></b><b></b></div>' if v.setting == "night"
                  else '<div class="window day"><u></u><u></u><u></u></div><div class="clock"><i></i></div>')
        return (f'<div class="room set-{v.setting} pop">{window}{person(v.who, v.human, talking)}'
                f'<div class="desk"></div><div class="laptop"><div class="screen"></div></div>{prop}</div>')
    if L == "step":
        return (f'<div class="stepwrap"><div class="stepcard pop"><span>STEP</span><b>{_e(v.number or "1")}</b></div>'
                f'<div class="icon pop" style="animation-delay:.3s">{_e(v.icon) or "👉"}</div></div>')
    if L == "comment":
        return (f'<div class="cbox pop"><div class="av"></div><span class="type" data-start="0.6" data-text="{_e(v.prompt)}"></span>'
                f'<span class="caret">|</span><b class="post">Post</b></div>')
    if L == "quote":
        return ""
    return ""


def scene_html(v: SceneVisual, theme: dict, words: list[dict], dur: float, index: int, total: int,
               offset: float = 0.0, timer: bool = False, captions: str = "classic", speaker: str = "narrator",
               series: str = "", chapters: list[str] | None = None, chapter: int = 0, hud: bool = False) -> str:
    """words: [{"w": "Hello", "s": 0.1, "e": 0.4}] relative to the scene start.
    offset: when this scene starts in the video. timer: show a running stopwatch (speedrun videos)."""
    big = v.layout in ("title", "quote", "comment")
    headline = (f'<div class="headline quote"><span class="type" data-start="0.2" data-text="{_e(v.headline.replace("*", ""))}"></span></div>'
                if v.layout == "quote" else f'<div class="headline">{_rich(v.headline)}</div>')
    sub = f'<div class="sub rise" style="animation-delay:.6s">{_e(v.subtext)}</div>' if v.subtext and v.layout != "big_number" else ""
    bubble = '<div class="think pop" style="animation-delay:.4s">…</div>' if v.mascot == "thinking" else ""
    mascot_mood = "happy" if v.mascot == "none" and speaker == "bot" else v.mascot
    mascot = "" if mascot_mood == "none" else MASCOT.format(mood=mascot_mood, bubble=bubble)
    if speaker == "bot":
        mascot = mascot.replace('class="bot', 'class="bot talk', 1)
    is3d = v.layout in ("skit3d", "cutaway")
    if is3d:
        mascot = ""
    story_talk = v.layout == "story" and speaker in ("guy", "boss")
    if speaker in ("guy", "boss") and not story_talk and not is3d:  # the speaking character pops in at the bottom right
        mascot += person(speaker, "happy", True, " cameo")
    progress = f'<div class="progress"><i style="width:{100 * (index + 1) / total:.1f}%"></i></div>'
    if timer:
        progress += f'<div class="timer" data-offset="{offset:.3f}">00:00</div>'
    if v.layout == "story":
        mascot = mascot.replace('class="bot', 'class="bot instory', 1)
    top_extra = f'<div class="series">{_e(series)}</div>' if series else ""
    if chapters:
        dots = "".join(f'<div class="chap{" done" if k + 1 < chapter else ""}{" now" if k + 1 == chapter else ""}">'
                       f'<i></i><span>{k + 1:02d} {_e(c)}</span></div>' for k, c in enumerate(chapters[:5]))
        top_extra += f'<div class="chapters">{dots}</div>'
    font = FONT_CSS() if captions in ("punchy", "single") or hud else ""
    if hud:
        progress += hud_html(v, dur)
    return PAGE.format(
        css=CSS, bg1=theme["bg1"], bg2=theme["bg2"], text=theme["text"], accent=theme["accent"],
        accent2=theme["accent2"], card=theme["card"], muted=theme.get("muted", "rgba(127,127,127,.8)"),
        cap=theme.get("caption", "#ffffff"), capline=theme.get("caption_outline", "#000000"),
        topcls="top big" if big else "top", headline=headline, sub=sub, mid=_mid(v, dur, story_talk),
        mascot=mascot, progress=progress + top_extra, words=json.dumps(words), js=JS,
        capn={"classic": 3, "punchy": 2, "single": 1}.get(captions, 3), font=font,
        stagecls=f"stage cap-{captions}" + (" has-ch" if chapters else "") + (" l3d" if is3d else ""),
        extra=script_tag(v, dur, speaker) if is3d else "", css3d=(CSS3D + (f":root{{--accent3d:{theme['accent3d']}}}" if theme.get("accent3d") else "") if is3d else "") + (HUD_CSS if hud else ""),
    )


def hud_html(v: SceneVisual, dur: float) -> str:
    """An open-world-game screen: mini-map, health/armor, wanted stars, mission text, end banner.
    Drawn from scratch (no game assets)."""
    stars = "".join(f'<i class="{"on" if k < v.wanted else ""}">★</i>' for k in range(5))
    obj = f'<div class="hobj rise" style="animation-delay:.3s">{_rich(v.objective)}</div>' if v.objective else ""
    banner = ""
    if v.banner:
        text, cls = {"passed": ("MISSION PASSED", "passed"), "failed": ("MISSION FAILED", "wasted"),
                     "wasted": ("WASTED", "wasted"), "busted": ("BUSTED", "busted")}[v.banner]
        sub = '<div class="hsub">RESPECT +</div>' if v.banner == "passed" else ""
        delay = max(0.2, min(dur * 0.45, dur - 1.4))
        banner = f'<div class="hban {cls}" style="animation-delay:{delay:.2f}s"><b>{text}</b>{sub}</div>'
        if v.banner in ("failed", "wasted", "busted"):
            banner += f'<style>#gl,.mid,.top{{animation:gray .6s {delay:.2f}s both}}</style>'
    return (f'<div class="hud"><div class="hmap"><div class="hroads"></div><div class="harrow">▲</div></div>'
            f'<div class="hbars"><i class="hp"></i><i class="ar"></i></div><div class="hstars{" hot" if v.wanted else ""}">{stars}</div></div>'
            f'{obj}{banner}')


HUD_CSS = """
.hud{position:absolute;inset:0;pointer-events:none;z-index:40}
.hmap{position:absolute;left:56px;bottom:250px;width:300px;height:300px;border-radius:50%;overflow:hidden;
  border:8px solid rgba(0,0,0,.65);background:#3d4a3f;box-shadow:0 8px 30px rgba(0,0,0,.4)}
.hroads{position:absolute;inset:-60%;background:
  linear-gradient(90deg,transparent 47%,#c9c3b3 47%,#c9c3b3 53%,transparent 53%),
  linear-gradient(0deg,transparent 30%,#c9c3b3 30%,#c9c3b3 35%,transparent 35%,transparent 70%,#c9c3b3 70%,#c9c3b3 74%,transparent 74%),
  linear-gradient(35deg,transparent 60%,#9fd4ff 60%,#9fd4ff 75%,transparent 75%),#55705a;animation:mapspin 9s linear infinite}
@keyframes mapspin{to{transform:rotate(60deg) translateY(40px)}}
.harrow{position:absolute;left:50%;top:50%;transform:translate(-50%,-55%);font-size:54px;color:#fff;text-shadow:0 0 6px #000}
.hbars{position:absolute;left:56px;bottom:214px;width:300px;display:flex;gap:8px}
.hbars i{height:18px;border:3px solid rgba(0,0,0,.7);border-radius:4px}
.hbars .hp{flex:1.4;background:#5fd16b}.hbars .ar{flex:1;background:#5aa9ff}
.hstars{position:absolute;right:56px;top:92px;font-size:64px;letter-spacing:2px}
.hstars i{font-style:normal;color:rgba(0,0,0,.45);-webkit-text-stroke:3px rgba(255,255,255,.75)}
.hstars i.on{color:#fff;-webkit-text-stroke:3px #000;text-shadow:0 0 12px rgba(255,255,255,.8)}
.hstars.hot i.on{animation:blink .5s steps(2) infinite}
@keyframes blink{50%{color:#ffd84d}}
.hobj{position:absolute;left:80px;right:80px;bottom:640px;text-align:center;font-family:'Anton','Inter',sans-serif;
  font-size:58px;color:#fff;text-shadow:0 0 4px #000,0 4px 0 #000,3px 3px 0 #000,-3px 3px 0 #000;z-index:41}
.hobj .hl{color:#ffd84d}
.hban{position:absolute;left:0;right:0;top:760px;text-align:center;z-index:42;animation:banin .5s cubic-bezier(.2,1.5,.4,1) both}
.hban b{display:block;font-family:'Anton','Inter',sans-serif;font-weight:400;font-size:150px;letter-spacing:4px;
  -webkit-text-stroke:6px #000;paint-order:stroke fill}
.hban.passed b{color:#ffd84d}.hban.wasted b{color:#e63946}.hban.busted b{color:#5aa9ff}
.hban .hsub{font-family:'Anton','Inter',sans-serif;font-size:64px;color:#fff;-webkit-text-stroke:4px #000;paint-order:stroke fill}
.hban.wasted,.hban.busted{background:linear-gradient(transparent,rgba(0,0,0,.55) 30%,rgba(0,0,0,.55) 70%,transparent);padding:30px 0}
@keyframes banin{from{transform:scale(1.8);opacity:0}to{transform:none;opacity:1}}
@keyframes gray{to{filter:grayscale(1) brightness(.75)}}
"""


_FONT = None


def FONT_CSS() -> str:
    """The Anton font (SIL Open Font License), embedded so pages need no network."""
    global _FONT
    if _FONT is None:
        import base64
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "Anton-Regular.ttf"
        _FONT = ("@font-face{font-family:'Anton';src:url(data:font/ttf;base64,"
                 + base64.b64encode(path.read_bytes()).decode() + ") format('truetype')}") if path.exists() else ""
    return _FONT


PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
:root{{--bg1:{bg1};--bg2:{bg2};--text:{text};--accent:{accent};--accent2:{accent2};--card:{card};--muted:{muted};--cap:{cap};--capline:{capline}}}
{css}{font}{css3d}</style></head><body>
<div class="bg"></div><div class="grid"></div>
<div class="{stagecls}">
  <div class="{topcls}">{headline}{sub}</div>
  <div class="mid">{mid}</div>
  <div class="caps"></div>
  {mascot}
  {progress}
</div>
<script>window.WORDS={words};window.CAPN={capn};{js}</script>{extra}</body></html>"""

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:1080px;height:1920px;overflow:hidden}
body{font-family:'Inter','Inter Display','DejaVu Sans',sans-serif;color:var(--text);background:var(--bg1)}
.bg{position:absolute;inset:0;background:radial-gradient(1200px 900px at 20% 10%,var(--bg2),transparent 70%),
  radial-gradient(900px 900px at 90% 80%,color-mix(in srgb,var(--accent2) 22%,transparent),transparent 70%),var(--bg1)}
.grid{position:absolute;inset:-160px;opacity:.10;background-image:linear-gradient(var(--text) 2px,transparent 2px),
  linear-gradient(90deg,var(--text) 2px,transparent 2px);background-size:80px 80px;animation:drift 8s linear infinite}
@keyframes drift{to{transform:translate(80px,80px)}}
.stage{position:absolute;inset:0;animation:enter .45s cubic-bezier(.2,.9,.3,1) both}
@keyframes enter{from{transform:scale(1.07);filter:blur(14px);opacity:0}to{transform:none;filter:none;opacity:1}}
.top{position:absolute;left:70px;right:70px;top:230px;height:430px;display:flex;flex-direction:column;justify-content:flex-end;overflow:hidden}
.top.big{height:520px}
.headline{font-weight:900;font-size:104px;line-height:1.04;letter-spacing:-3px}
.headline .w{display:inline-block;animation:wordin .5s cubic-bezier(.2,1.5,.4,1) both}
.headline .hl{color:var(--accent)}
.headline.quote{font-size:92px}
@keyframes wordin{from{transform:translateY(60px) scale(.8);opacity:0}to{transform:none;opacity:1}}
.sub{margin-top:24px;font-size:46px;font-weight:600;color:var(--muted)}
.mid{position:absolute;left:60px;right:60px;top:700px;height:520px;display:flex;align-items:center;justify-content:center}
.pop{animation:pop .55s cubic-bezier(.2,1.6,.4,1) both}
@keyframes pop{from{transform:scale(.3);opacity:0}to{transform:none;opacity:1}}
.rise{animation:rise .5s ease-out both}
@keyframes rise{from{transform:translateY(40px);opacity:0}to{transform:none;opacity:1}}
.slide{animation:slide .5s cubic-bezier(.2,1.2,.4,1) both}
@keyframes slide{from{transform:translateX(-120px);opacity:0}to{transform:none;opacity:1}}
.grow{animation:grow .8s cubic-bezier(.2,1,.3,1) both;transform-origin:bottom}
@keyframes grow{from{transform:scaleY(0)}to{transform:none}}
.icon{font-size:300px;line-height:1;filter:drop-shadow(0 30px 40px rgba(0,0,0,.35))}
.icon.pop{animation:pop .6s cubic-bezier(.2,1.6,.4,1) both,float 2.4s ease-in-out .9s infinite alternate}
@keyframes float{to{transform:translateY(-26px) rotate(-4deg)}}
.numwrap{text-align:center}
.num{font-size:220px;font-weight:900;letter-spacing:-8px;color:var(--accent);text-shadow:0 20px 60px color-mix(in srgb,var(--accent) 40%,transparent)}
.numlabel{font-size:50px;font-weight:700;margin-top:10px}
.chat{width:860px;background:var(--card);border-radius:48px;padding:36px;box-shadow:0 30px 80px rgba(0,0,0,.25)}
.chathead{font-size:34px;font-weight:700;color:var(--muted);margin-bottom:22px;display:flex;align-items:center;gap:14px}
.chathead .dot{width:22px;height:22px;border-radius:50%;background:var(--accent)}
.bub{max-width:78%;font-size:42px;font-weight:600;line-height:1.2;padding:22px 30px;border-radius:36px;margin:14px 0;width:fit-content}
.bub.them{background:color-mix(in srgb,var(--text) 14%,transparent);border-bottom-left-radius:10px}
.bub.me{margin-left:auto;background:var(--accent);color:var(--bg1);border-bottom-right-radius:10px}
.list{width:900px}
.row{display:flex;align-items:center;gap:30px;background:var(--card);border-radius:34px;padding:28px 36px;margin:18px 0;font-size:52px;font-weight:800}
.row b{flex:none;width:76px;height:76px;border-radius:50%;background:var(--accent);color:var(--bg1);display:flex;align-items:center;justify-content:center;font-size:44px}
.compare{display:flex;align-items:center;gap:20px;width:960px}
.col{flex:1;border-radius:36px;padding:30px;min-height:420px;background:var(--card)}
.col h3{font-size:44px;font-weight:900;margin-bottom:20px}
.col.right{background:var(--accent);color:var(--bg1)}
.col.left{opacity:.85}
.crow{font-size:38px;font-weight:700;margin:16px 0;line-height:1.15}
.vs{font-size:56px;font-weight:900;color:var(--accent2)}
.app{width:900px;background:var(--card);border-radius:40px;overflow:hidden;box-shadow:0 30px 80px rgba(0,0,0,.3)}
.app .bar{display:flex;gap:12px;align-items:center;padding:24px 30px;background:color-mix(in srgb,var(--text) 10%,transparent)}
.app .bar i{width:22px;height:22px;border-radius:50%;background:var(--accent2)}
.app .bar i:nth-child(2){background:var(--accent)}.app .bar i:nth-child(3){background:var(--muted)}
.app .bar span{margin-left:16px;font-size:30px;font-weight:700;color:var(--muted)}
.input{margin:30px;padding:26px 30px;border-radius:28px;border:4px solid var(--accent);font-size:44px;font-weight:600;min-height:110px}
.caret{color:var(--accent);animation:blink .9s steps(1) infinite}
@keyframes blink{50%{opacity:0}}
.resp{margin:0 30px 22px;font-size:40px;font-weight:600;line-height:1.25;padding-left:24px;border-left:8px solid var(--accent2)}
.chart{display:flex;align-items:flex-end;gap:34px;height:480px;width:900px}
.barcol{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;height:100%}
.barcol .bar{width:100%;border-radius:22px 22px 8px 8px;background:var(--accent)}
.barcol:nth-child(even) .bar{background:var(--accent2)}
.val{font-size:42px;font-weight:900;margin-bottom:12px}
.lab{font-size:32px;font-weight:700;margin-top:14px;text-align:center;color:var(--muted)}
.caps{position:absolute;left:50px;right:50px;top:1255px;text-align:center;font-weight:900;font-size:76px;
  text-transform:uppercase;line-height:1.1;letter-spacing:-1px;color:var(--cap);
  text-shadow:0 0 2px var(--capline),0 6px 0 var(--capline),4px 4px 0 var(--capline),-4px 4px 0 var(--capline),4px -4px 0 var(--capline),-4px -4px 0 var(--capline)}
.caps span{display:inline-block;margin:0 .14em}
.caps .on{color:var(--accent);transform:scale(1.12)}
.progress{position:absolute;left:0;right:0;top:0;height:10px;background:rgba(127,127,127,.25)}
.progress i{display:block;height:100%;background:var(--accent)}
/* mascot */
.bot{position:absolute;left:90px;top:1450px;width:220px;height:300px;animation:bob 1.6s ease-in-out infinite alternate}
@keyframes bob{to{transform:translateY(-16px)}}
.antenna{position:absolute;left:104px;top:0;width:12px;height:46px;background:var(--text)}
.antenna i{position:absolute;left:-12px;top:-24px;width:36px;height:36px;border-radius:50%;background:var(--accent2)}
.head{position:absolute;left:10px;top:40px;width:200px;height:150px;border-radius:40px;background:var(--accent2);box-shadow:inset 0 -12px 0 rgba(0,0,0,.15)}
.face{position:absolute;inset:22px;border-radius:26px;background:#141414}
.eye{position:absolute;top:30px;width:30px;height:40px;border-radius:12px;background:#fff;animation:blinkeye 3.2s infinite}
.eye.l{left:36px}.eye.r{right:36px}
@keyframes blinkeye{0%,92%,100%{transform:scaleY(1)}95%{transform:scaleY(.1)}}
.mouth{position:absolute;left:50%;bottom:14px;width:46px;height:20px;margin-left:-23px;border:6px solid #fff;border-top:none;border-radius:0 0 30px 30px}
.body{position:absolute;left:40px;top:196px;width:140px;height:96px;border-radius:30px;background:var(--accent2)}
.chest{position:absolute;left:46px;top:26px;width:48px;height:48px;border-radius:50%;background:var(--accent)}
.arm{position:absolute;top:12px;width:30px;height:84px;border-radius:16px;background:var(--accent2);transform-origin:top center}
.arm.l{left:-36px;transform:rotate(18deg)}.arm.r{right:-36px;transform:rotate(-18deg)}
.mood-happy .arm.r{animation:wave .5s ease-in-out infinite alternate}
@keyframes wave{from{transform:rotate(-150deg)}to{transform:rotate(-110deg)}}
.mood-shocked .eye{height:52px;width:40px;border-radius:50%;top:22px}
.mood-shocked .mouth{width:40px;height:40px;margin-left:-20px;border:6px solid #fff;border-radius:50%;bottom:8px}
.mood-shocked .arm.l{transform:rotate(150deg)}.mood-shocked .arm.r{transform:rotate(-150deg)}
.mood-thinking .eye{height:22px;top:22px}
.mood-thinking .mouth{width:30px;height:0;border-width:6px 0 0 0;border-radius:0;margin-left:-15px;bottom:22px}
.mood-thinking .arm.r{transform:rotate(-140deg)}
.mood-smug .eye{height:16px;top:44px;border-radius:8px}
.mood-smug .mouth{width:40px;border-radius:0 0 30px 0;margin-left:-10px}
.mood-sad .eye{height:28px;top:40px}
.mood-sad .mouth{border-top:6px solid #fff;border-bottom:none;border-radius:30px 30px 0 0;bottom:18px}
.mood-sad .arm.l,.mood-sad .arm.r{transform:rotate(4deg)}
/* timer (speedrun) */
.timer{position:absolute;left:50%;top:70px;transform:translateX(-50%);font-size:110px;font-weight:900;letter-spacing:2px;
  font-variant-numeric:tabular-nums;padding:6px 40px;border-radius:30px;background:rgba(0,0,0,.55);color:#fff}
.timer~*{}
/* step */
.stepwrap{display:flex;align-items:center;gap:60px}
.stepcard{width:340px;height:340px;border-radius:60px;background:var(--accent);color:var(--bg1);display:flex;flex-direction:column;
  align-items:center;justify-content:center;box-shadow:0 30px 80px color-mix(in srgb,var(--accent) 40%,transparent)}
.stepcard span{font-size:60px;font-weight:900;letter-spacing:6px}.stepcard b{font-size:200px;font-weight:900;line-height:.9}
.stepwrap .icon{font-size:240px}
/* comment end card */
.cbox{width:900px;display:flex;align-items:center;gap:26px;background:#fff;color:#111;border-radius:70px;padding:30px 40px;
  font-size:64px;font-weight:800;box-shadow:0 30px 80px rgba(0,0,0,.35)}
.cbox .av{flex:none;width:80px;height:80px;border-radius:50%;background:linear-gradient(135deg,var(--accent),var(--accent2))}
.cbox .caret{color:#111}.cbox .post{margin-left:auto;font-size:52px;color:#2f7cf6}
/* story: the guy at the desk, at night */
.room{position:relative;width:960px;height:520px}
.window{position:absolute;left:640px;top:-10px;width:300px;height:230px;border-radius:24px;border:14px solid color-mix(in srgb,var(--card) 70%,#000);
  background:linear-gradient(#0b1230,#1d2a5c);overflow:hidden}
.window .moon{position:absolute;right:50px;top:40px;width:80px;height:80px;border-radius:50%;background:#fff6c8;box-shadow:0 0 50px #fff6c8}
.window b{position:absolute;width:8px;height:8px;border-radius:50%;background:#fff;animation:twinkle 1.6s ease-in-out infinite alternate}
.window b:nth-of-type(1){left:50px;top:60px}.window b:nth-of-type(2){left:140px;top:150px;animation-delay:.5s}.window b:nth-of-type(3){left:240px;top:90px;animation-delay:1s}
@keyframes twinkle{to{opacity:.2}}
.guy{position:absolute;left:250px;top:10px;width:420px;height:470px}
.guy .shirt{position:absolute;left:40px;top:300px;width:340px;height:240px;border-radius:120px 120px 0 0;background:#e9e9ef}
.guy .hface{position:absolute;left:40px;top:40px;width:340px;height:300px;border-radius:48% 48% 46% 46%;background:#f4c9a1;
  box-shadow:inset -18px -22px 0 rgba(0,0,0,.08);z-index:2}
.guy .hair{position:absolute;left:30px;top:0;width:360px;height:150px;z-index:3;
  background:radial-gradient(circle at 15% 70%,#3a2418 46px,transparent 47px),radial-gradient(circle at 35% 45%,#3a2418 56px,transparent 57px),
  radial-gradient(circle at 60% 40%,#3a2418 60px,transparent 61px),radial-gradient(circle at 85% 65%,#3a2418 50px,transparent 51px)}
.glass{position:absolute;top:110px;width:120px;height:120px;border-radius:50%;border:16px solid #151515;background:rgba(255,255,255,.35);overflow:hidden}
.glass.l{left:38px}.glass.r{right:38px}
.glass i{position:absolute;left:28px;top:24px;width:32px;height:40px;border-radius:50%;background:#1b1b1b;box-shadow:8px -6px 0 -4px #fff inset}
.bridge{position:absolute;left:150px;top:160px;width:40px;height:14px;background:#151515}
.hmouth{position:absolute;left:135px;top:240px;width:70px;height:28px;border:8px solid #6b2e22;border-top:none;border-radius:0 0 40px 40px}
.blush{position:absolute;top:220px;width:50px;height:26px;border-radius:50%;background:rgba(255,120,120,.45)}
.blush.l{left:30px}.blush.r{right:30px}
.h-sleeping .glass i{height:6px;top:50px;border-radius:4px;box-shadow:none}
.h-sleeping .hmouth{width:30px;left:155px;height:16px;border-radius:50%;border:7px solid #6b2e22}
.h-sleeping{animation:snore 2.4s ease-in-out infinite}
@keyframes snore{50%{transform:translateY(14px) rotate(-3deg)}}
.zz{position:absolute;left:-40px;top:0;font-size:70px;font-weight:900;color:var(--text);z-index:4}
.zz i{display:inline-block;animation:zz 1.8s ease-out infinite}.zz i:nth-child(2){animation-delay:.6s}.zz i:nth-child(3){animation-delay:1.2s}
@keyframes zz{from{opacity:0;transform:translate(0,40px)}50%{opacity:1}to{opacity:0;transform:translate(30px,-50px)}}
.h-shocked .glass i{width:44px;height:56px;left:22px;top:16px}
.h-shocked .hmouth{width:56px;height:60px;left:142px;border:8px solid #6b2e22;border-radius:50%;background:#4a1d15}
.h-shocked{animation:jolt .25s ease-in-out 3}
@keyframes jolt{50%{transform:translateY(-30px)}}
.h-panicking .glass i{width:40px;height:50px;left:26px;top:18px;animation:dart .3s steps(2) infinite}
.h-panicking .hmouth{border-top:8px solid #6b2e22;border-bottom:none;border-radius:40px 40px 0 0;top:250px}
.h-panicking{animation:shake .12s linear infinite}
@keyframes dart{50%{transform:translateX(18px)}}
.h-thinking .glass i{top:12px;left:44px}
.h-thinking .hmouth{width:44px;height:0;left:150px;border-width:8px 0 0 0;border-radius:0}
.h-smug .glass i{height:16px;top:44px}
.h-smug .hmouth{border-radius:0 0 40px 0;left:150px}
.h-happy .hmouth{width:90px;left:125px;height:40px}
.desk{position:absolute;left:-40px;right:-40px;top:420px;height:120px;border-radius:20px;background:linear-gradient(#a86b3c,#7a4a26);z-index:5}
.laptop{position:absolute;left:330px;top:355px;width:300px;height:72px;z-index:6}
.laptop .screen{position:absolute;inset:0;border-radius:16px 16px 0 0;background:#2b2f3a;border:10px solid #c9ccd6;
  box-shadow:0 -40px 120px color-mix(in srgb,var(--accent) 55%,transparent)}
.prop{position:absolute;left:700px;top:290px;font-size:130px;z-index:7;animation:buzz .09s linear infinite}
@keyframes buzz{0%{transform:translate(0,0) rotate(0)}25%{transform:translate(-5px,2px) rotate(-5deg)}75%{transform:translate(5px,-2px) rotate(5deg)}}
@keyframes shake{0%,100%{transform:translateX(0)}50%{transform:translateX(-8px)}}
/* caption styles */
.cap-punchy .caps,.cap-single .caps{font-family:'Anton','DejaVu Sans Condensed',sans-serif;font-weight:400;letter-spacing:1px}
.cap-punchy .caps{font-size:112px}
.cap-single .caps{font-size:150px;top:1235px}
.cap-single .caps .on{transform:none}
/* talking */
.talk .hmouth{animation:talk .16s ease-in-out infinite alternate}
@keyframes talk{from{height:12px}to{height:46px}}
.bot.talk .mouth{animation:botalk .16s ease-in-out infinite alternate}
@keyframes botalk{from{height:8px}to{height:30px}}
/* boss: white hair, tie, square glasses */
.who-boss .hair{background:radial-gradient(circle at 18% 70%,#f1f1f1 50px,transparent 51px),radial-gradient(circle at 40% 45%,#f1f1f1 60px,transparent 61px),
  radial-gradient(circle at 62% 42%,#f1f1f1 62px,transparent 63px),radial-gradient(circle at 84% 68%,#f1f1f1 52px,transparent 53px)}
.who-boss .hface{background:#e9b48c}
.who-boss .glass{border-radius:22px;height:100px;top:120px}
.who-boss .shirt{background:#2d3242}
.tie{position:absolute;left:150px;top:10px;width:40px;height:150px;background:#c8323a;clip-path:polygon(25% 0,75% 0,100% 80%,50% 100%,0 80%)}
.tear{position:absolute;top:220px;width:26px;height:60px;border-radius:50% 50% 50% 50%/30% 30% 70% 70%;background:#7fd3ff;animation:tear 1s ease-in infinite}
.tear.l{left:70px}.tear.r{right:70px;animation-delay:.5s}
@keyframes tear{from{transform:translateY(0);opacity:1}to{transform:translateY(90px);opacity:0}}
.h-crying .hmouth{border-top:8px solid #6b2e22;border-bottom:none;border-radius:40px 40px 0 0;top:250px;width:80px;left:130px}
.h-crying .glass i{height:10px;top:46px;border-radius:5px}
.sweat{position:absolute;right:20px;top:40px;width:34px;height:52px;border-radius:50% 50% 50% 50%/30% 30% 70% 70%;background:#9fe0ff;animation:tear 1.4s ease-in infinite}
.h-sweating .hmouth{width:60px;height:0;left:140px;border-width:8px 0 0 0;border-radius:0}
/* office setting */
.set-office .window.day{background:linear-gradient(#bfe3ff,#e8f4ff)}
.window.day u{position:absolute;bottom:0;width:70px;background:#7d8fb3}
.window.day u:nth-child(1){left:20px;height:120px}.window.day u:nth-child(2){left:110px;height:170px}.window.day u:nth-child(3){left:200px;height:95px}
.clock{position:absolute;left:40px;top:10px;width:120px;height:120px;border-radius:50%;background:#fff;border:10px solid #2d3242}
.clock i{position:absolute;left:50px;top:18px;width:8px;height:44px;background:#2d3242;transform-origin:bottom;animation:tickt 6s steps(12) infinite}
@keyframes tickt{to{transform:rotate(360deg)}}
.set-office .laptop .screen{box-shadow:none}
/* the speaking character's cameo in non-story scenes */
.guy.cameo{left:auto;right:30px;top:1380px;transform:scale(.62);transform-origin:top right;position:absolute}
.guy.cameo .shirt{height:160px}
/* series label and chapter timeline */
.series{position:absolute;left:0;right:0;top:150px;text-align:center;font-size:34px;font-weight:800;letter-spacing:6px;color:var(--muted)}
.series:after{content:"";display:block;width:70px;height:6px;margin:16px auto 0;background:var(--accent);border-radius:3px}
.has-ch .mid{height:450px}
.chapters{position:absolute;left:60px;right:60px;top:1175px;display:flex;justify-content:space-between;
  border-top:4px solid color-mix(in srgb,var(--muted) 45%,transparent)}
.chap{position:relative;flex:1;padding-top:26px;font-size:24px;font-weight:800;letter-spacing:2px;color:var(--muted);text-transform:uppercase}
.chap i{position:absolute;left:0;top:-14px;width:24px;height:24px;border-radius:50%;background:color-mix(in srgb,var(--muted) 60%,transparent)}
.chap.done i,.chap.now i{background:var(--accent)}.chap.now{color:var(--text)}
.chap.now i{box-shadow:0 0 0 10px color-mix(in srgb,var(--accent) 30%,transparent)}
.has-ch .caps{top:1265px}
.bot.instory{left:auto;right:70px;transform:scale(1.15)}
.think{position:absolute;left:210px;top:-10px;font-size:64px;font-weight:900;background:var(--card);border-radius:30px;padding:0 20px 18px;color:var(--text)}
"""

JS = r"""
function contentH(box){let s=0;for(const c of box.children){const cs=getComputedStyle(c);
  s+=c.offsetHeight+parseFloat(cs.marginTop)+parseFloat(cs.marginBottom)}return s}
function tooWide(el){for(const w of el.querySelectorAll('.w,.type')){if(w.offsetLeft+w.offsetWidth>el.clientWidth+2)return true}return false}
function fit(el,min){let fs=parseFloat(getComputedStyle(el).fontSize);const box=el.parentElement;
  while((contentH(box)>box.clientHeight||tooWide(el))&&fs>min){fs-=4;el.style.fontSize=fs+'px'}}
function fitAll(){document.querySelectorAll('.type').forEach(t=>{t.textContent=t.dataset.text});
  const h=document.querySelector('.headline');if(h)fit(h,52);
  document.querySelectorAll('.bub,.row,.crow,.resp,.cbox').forEach(e=>{let fs=parseFloat(getComputedStyle(e).fontSize);
    while(e.scrollWidth>e.clientWidth+2&&fs>26){fs-=2;e.style.fontSize=fs+'px'}});
  const mid=document.querySelector('.mid');const inner=mid&&mid.firstElementChild;
  if(inner){let s=1;while(inner.offsetHeight*s>mid.clientHeight&&s>.6){s-=.05}inner.style.zoom=s}
  document.querySelectorAll('.type').forEach(t=>{t.textContent=''})}
function chunks(words){const out=[];let cur=[];words.forEach((w,i)=>{cur.push(i);
  if(cur.length>=(window.CAPN||3)||/[.,!?;:]$/.test(w.w)){out.push(cur);cur=[]}});if(cur.length)out.push(cur);return out}
const CH=chunks(WORDS);
function fmt(n,d){return n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d})}
window.tick=function(t){
  const tm=document.querySelector('.timer');if(tm){const s=Math.floor(parseFloat(tm.dataset.offset)+t);
    tm.textContent=String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0')}
  const caps=document.querySelector('.caps');let idx=-1;
  for(let i=0;i<WORDS.length;i++){if(t>=WORDS[i].s)idx=i}
  if(idx<0){caps.innerHTML=''}else{const c=CH.find(c=>c.includes(idx));
    caps.innerHTML=c.map(i=>'<span class="'+(i===idx?'on':'')+'">'+WORDS[i].w.replace(/[&<>]/g,'')+'</span>').join(' ')}
  document.querySelectorAll('.num').forEach(n=>{const to=parseFloat(n.dataset.to),d=+n.dataset.dec;
    const p=Math.min(1,Math.max(0,(t-.35)/1.3)),e=1-Math.pow(1-p,3);
    n.textContent=n.dataset.pre+fmt(to*e,d)+n.dataset.suf});
  document.querySelectorAll('.type').forEach(el=>{const st=parseFloat(el.dataset.start||0),txt=el.dataset.text;
    el.textContent=txt.slice(0,Math.max(0,Math.floor((t-st)*28)))});
};
"""
