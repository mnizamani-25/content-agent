"""Directs a video: from a script to voices, exact timing, sound, captions and the final cut.

    plan()   voices, word timings, soundtrack, captions and the shot list, all in one folder ("the job")
    film()   the 3D shots, in Blender's own Python (shoot.py). Several computers can each take a part.
    join()   parts + sound + captions = the finished video

Scenes with the skit3d or cutaway layout are filmed in 3D; every other layout is an animated page (scenes.py), recorded in plan().
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from .. import align, sound, tts, voices
from ..config import ROOT, Config
from . import act, machines, things

log = logging.getLogger(__name__)

SIZE = [720, 1280]  # what's drawn; the finished picture is 1080x1920
LEAD, GAP, HOLD = .07, .13, .55  # silence before a line, after it, and extra at the very end (seconds)
FONTS = ROOT / "assets" / "fonts"
CUE = re.compile(r"\s*\[([a-z_ ]+)\]\s*")


def blender() -> str | None:
    """The Python that has Blender in it, if this computer has one (BLENDER_PYTHON)."""
    exe = os.environ.get("BLENDER_PYTHON", "")
    return exe if exe and Path(exe).exists() else None


def fingerprint(script_file: Path) -> str:
    """So a finished video can be matched with the exact script it was made from."""
    return hashlib.sha256(script_file.read_bytes()).hexdigest()


def is_3d(scene) -> bool:
    return scene.visual.layout == "skit3d" or scene.visual.layout == "cutaway" and bool(scene.visual.parts)


def can_film(script) -> bool:
    """Game-screen, stopwatch and chapter videos have overlays that only the animated pages can draw."""
    return any(map(is_3d, script.scenes)) and not (script.hud or script.timer or script.chapters)


def cues_in(text: str) -> tuple[str, list[tuple[int, str]]]:
    """"Sir. [crickets] That's a mug." -> the words to say, and which sound comes before which word."""
    out, cues = [], []
    for k, part in enumerate(CUE.split(text)):
        if k % 2:
            cues.append((len([w for w in " ".join(out).replace("*", "").split() if align.spoken(w)]), part.strip().replace(" ", "_")))
        elif part.strip():
            out.append(part.strip())
    return " ".join(out), cues


# ----- 1. everything but the 3D pictures -----
def plan(script, theme: dict, cfg: Config, job: Path, in_3d: bool = True, pages: bool = True) -> dict:
    """Writes job/job.json, sound.wav, captions.ass and (for scenes that aren't 3D, unless pages is off) parts/*.mp4."""
    in_3d = in_3d and can_film(script)
    job.mkdir(parents=True, exist_ok=True)
    (job / "parts").mkdir(exist_ok=True)
    for old in (job / "parts").glob("*.mp4"):
        old.unlink()
    fps = int(cfg.get("fps", 60))
    said, lines = [cues_in(s.narration) for s in script.scenes], []
    for sc, (text, _) in zip(script.scenes, said):
        if text:
            who = sc.speaker
            name = script.voice if who == "narrator" else (cfg.get("cast") or {}).get(who)
            lines.append({"who": who, "text": text, "mood": _mood(sc), "how": sc.how, "preset": tts.preset(cfg, name)})
    recorded = iter(voices.record(lines, cfg, job / "tts"))
    t, scenes, takes, tracks, marks = 0.0, [], [], [], []
    for i, (sc, (text, cues)) in enumerate(zip(script.scenes, said)):
        audio = next(recorded) if text else np.zeros(0, np.float32)
        long = len(audio) / voices.RATE
        d = (LEAD + long + GAP + sc.pause if text else (sc.seconds or 1.2) + sc.pause) + (HOLD if i == len(script.scenes) - 1 else 0)
        d = math.ceil(d * fps) / fps
        words = (align.words(audio, voices.RATE, text) or tts.word_times(text, long)) if text else []
        keys = _keys(text)
        words = [{**w, "s": round(w["s"] + LEAD, 3), "e": round(w["e"] + LEAD, 3), "p": [[p, round(a + LEAD, 3), round(b + LEAD, 3)] for p, a, b in w.get("p", [])],
                  **({"key": 1} if k < len(keys) and keys[k] else {})} for k, w in enumerate(words)]
        solid = in_3d and is_3d(sc)
        place = "" if not solid else sc.visual.setting3d if sc.visual.layout != "cutaway" else "machine" if any(p.spin or p.move for p in sc.visual.parts) else "workshop"
        scenes.append({"index": i, "start": round(t, 4), "end": round(t + d, 4), "speaker": sc.speaker, "narration": text, "words": words,
                       "visual": sc.visual.model_dump(), "solid": solid, "place": place})
        if text:
            tracks.append((t + LEAD, audio, i))
        for k, name in cues:
            marks.append((t + (words[k]["s"] - .03 if k < len(words) else words[-1]["e"] + .05 if words else .05), name))
        marks += [(t + .02 + .25 * k, name) for k, name in enumerate(sc.sfx)]
        t += d
    total = round(t, 4)
    loud = _loudness(tracks, total)
    data = {"fps": fps, "size": SIZE, "samples": 5, "accent": theme.get("accent2", "#ff7a5c"), "world": list(script.world), "seconds": total, "loud": loud, "loud_rate": 100, "seed": sum(map(ord, script.title)) % 1000,
            "things": {x.name: {"parts": [p.model_dump() for p in x.parts], "size": x.size} for x in script.things},
            "scenes": [s for s in scenes if s["solid"]], "flat": [s["index"] for s in scenes if not s["solid"]],
            "timeline": [{k: s[k] for k in ("index", "start", "end", "words")} for s in scenes]}
    takes = act.make_takes(data["scenes"], data["things"], data["world"])
    shots = act.plan_shots(takes, data["scenes"])
    where = {s["index"]: take for s, take in zip(data["scenes"], takes)}
    pan = {i: next((max(-1, min(1, m.at[0] / .7)) for m in where[i].members if m.speaks), 0.0) if i in where else 0.0 for i in range(len(scenes))}
    more, foley = _noises(takes, shots)
    tags = {}
    for s, take in zip(data["scenes"], takes):
        if act.is_machine(s):
            tags[s["index"]] = machines.labels(machines.Machine(s["visual"]), {**s, "index": take.index}, [x.view for x in shots if x.scene == take.index], FONTS / "Fredoka-Bold.ttf",
                                               top=430 if s["index"] == 0 and s["visual"]["headline"].strip() else 300)
            more += [(b["start"], "pop") for b in tags[s["index"]]]
            foley += _running(machines.Machine(s["visual"]), s, tags[s["index"]])
    for i, (s, sc) in enumerate(zip(scenes, script.scenes)):
        if not s["solid"]:
            from .. import sfx
            marks += [c for c in sfx.cues_for_scene(sc, s["start"], s["end"] - s["start"], script.scenes[i - 1] if i else None) if c[1] not in sc.sfx]
    from ..video import pick_music
    sound.build([(at, a, pan[i], "" if scenes[i]["place"] in ("workshop", "machine") else scenes[i]["place"]) for at, a, i in tracks], scenes, marks + more, foley, script.music_mood, total, job / "sound.wav",
                music_db=20 * math.log10(max(.01, cfg.get("music_volume", .3)) / .3), seed=sum(map(ord, script.title)) % 1000, song=pick_music(script.music_mood),
                ending=_ending(takes, total))
    for s, take in zip(data["scenes"], takes):  # a card ("5 minutes later") leaves before the camera cuts to a face
        s["cut"] = next(x.end for x in shots if x.scene == take.index)
        both = {m.who for m in take.members if m.holds and things.thing(m.holds)[0] not in things.ONE_HAND}  # words go under what they hold in front of them
        s["low"] = [(x.start, x.end) for x in shots if x.scene == take.index and (x.kind == "medium" and x.on in both or x.kind in ("two", "wide") and things.at_their_feet(take.props))]
    captions(script, scenes, job / "captions.ass", tags)
    (job / "job.json").write_text(json.dumps(data))
    if pages:
        _pages(script, scenes, theme, job, fps)
    log.info("Planned %.1fs: %d lines, %d scenes in 3D, %d shots", total, len(lines), len(takes), len(shots))
    return data


def _mood(sc) -> str:
    v = sc.visual
    if sc.speaker in v.cast:
        i = v.cast.index(sc.speaker)
        return v.moods[i] if i < len(v.moods) else "neutral"
    return "happy" if sc.speaker == "narrator" else "neutral"


def _keys(text: str) -> list[bool]:
    """Which words are marked with *asterisks*."""
    out = []
    for i, part in enumerate(text.split("*")):
        out += [bool(i % 2) for w in part.split() if align.spoken(w)]
    return out


def _loudness(tracks, total: float) -> list[float]:
    """How loud the voices are, 100 times a second, from 0 to 1: this opens the mouths."""
    out, hop = np.zeros(int(total * 100) + 2), voices.RATE // 100
    for at, a, _ in tracks:
        n = len(a) // hop
        if n:
            e = np.sqrt(np.mean(a[:n * hop].reshape(n, hop) ** 2, axis=1))
            e = np.convolve(np.clip(e / (np.percentile(e, 92) or 1), 0, 1), np.ones(3) / 3, mode="same")
            i = int(at * 100)
            out[i:i + n] = np.maximum(out[i:i + n], e[:len(out) - i])
    return [round(float(x), 2) for x in out]


FLOWS = {"rush": "air gas steam smoke exhaust wind vapor breath breeze", "gurgle": "water coffee milk juice oil soap soda refrigerant coolant liquid drink rain fuel gasoline",
         "current": "electricity electric current power signal charge electrons light laser data sound radio microwave wave"}


def _running(m: "machines.Machine", scene: dict, tags: list[dict]) -> list:
    """What you hear of a machine: a zap or a bang when something goes off in it, what flows (as its name comes up, or softly
    if it has no name), and the knock of its biggest moving part each time that turns around."""
    a, b, out = scene["start"], scene["end"] - .1, []
    side = lambda p: max(-.8, min(.8, float(p[0])))  # noqa: E731
    bangs = [(at, f) for f in m.flashes for at in f.times(a, b)]
    out += [(at, "zap" if f.size < .16 else "bang", (-5 if f.size < .16 else -12) - (4 if n else 0), side(f.at)) for n, (at, f) in enumerate(bangs)]
    for f in m.flows:
        words = {machines.root(w) for w in f.label.split()}
        kind = next((k for k, v in FLOWS.items() if words & {machines.root(w) for w in v.split()}), "rush")
        when = next((x["start"] for x in tags if x["text"] == f.label), None) if f.label else None
        if when is not None:
            out.append((max(a, when - .12), kind, -12, side(f.line.mean(0))))
        elif not bangs and not any(q.label for q in m.flows) and all(k != kind for _, k, *_ in out):
            out.append((a + .10, kind, -18, side(f.line.mean(0))))
    big = max((p for p in m.parts if np.linalg.norm(p.move) > .05), key=lambda p: float(np.linalg.norm(p.move) * p.half.prod()), default=None)
    if big and big.speed <= 3:
        for k in range(math.ceil((a * big.speed - .25) * 2), math.ceil((b * big.speed - .25) * 2)):
            at = (k / 2 + .25) / big.speed
            if all(abs(at - t) > .08 for t, _ in bangs):
                out.append((at, "knock", -17 if k % 2 else -20, side(big.at)))
    return out


def _ending(takes, seconds: float) -> tuple[float, bool] | None:
    """A silent last scene: the music's last note comes when they look at us. If something hits (a thing that lands, a facepalm), the band
    stops at the last word, so that's all you hear."""
    last = takes[-1] if takes else None
    if last is None or last.words or last.setting == "workshop" or last.end < seconds - .05:
        return None
    look = min((x for x in (act.Performance(m, last).look for m in last.members) if x), default=.55 * (last.end - last.start))
    lands = [p.landed for p in last.props if p.landed > last.start]
    return min(max([last.start + look, *(t + .45 for t in lands)]), seconds - .5), bool(lands) or any("facepalm" in m.action for m in last.members)


def _noises(takes, shots) -> tuple[list, list]:
    """The sounds that come from the picture itself: (effects, small noises of clothes, hands and things)."""
    cues, foley, had, signs = [], [], {}, {}
    for s in shots:
        if s.whip:
            cues.append((s.start, "whoosh"))
        if s.shake:
            foley.append((s.start, "thud_*", -13, 0))
    for k, (a, b) in enumerate(zip(shots, shots[1:])):
        if a.lit and not b.lit:  # it flickers a few times before it's really gone
            again = k + 2 < len(shots) and shots[k + 2].lit
            (foley if again else cues).append((b.start, "snap_*", -13, 0) if again else (b.start, "lights_out"))
    fell = set()
    for take in takes:
        for p in take.props:  # what falls in is heard when it lands
            if p.landed and id(p) not in fell:
                fell.add(id(p))
                some = p.spots if len(p.spots) < 16 else p.spots[::len(p.spots) // 14]
                if p.size > .75:
                    foley += [(p.landed, "thud_*", -4, 0), (p.landed, "bang", -9, 0), (p.landed, "boom", -13, 0)]  # you should feel it
                for q in some:
                    pan = max(-1, min(1, q[0] / .7))
                    foley.append((q[5], ("thud_*" if p.size > .3 else "put_*") if len(some) == 1 else "put_*", (-6 if p.size > .3 else -9) if len(some) == 1 else -17, pan))
                foley += [(q[5] + .02, things.SOUND[p.name], -10 if len(some) == 1 else -19, max(-1, min(1, q[0] / .7))) for q in some[::1 if len(some) < 4 else 3] if p.name in things.SOUND]
        for m in take.members:
            perf, pan = act.Performance(m, take), max(-1, min(1, m.at[0] / .7))
            hands = [act.IDX[h + a] for h in ("hr", "hl") for a in "xyz"]
            parts = m.action.split("+")
            before = perf.events[0][1]
            for k, (at, goal) in enumerate(perf.events[1:]):
                far = float(np.abs(goal[hands] - before[hands]).sum())
                if far > .22 and m.who != "bot":
                    foley.append((take.start + at + .02, "cloth_*", -19 + min(7, far * 6), pan))
                elif far > .22:
                    foley.append((take.start + at, "servo_*", -18, pan))
                if far > 1.2 and goal[act.IDX["hrz"]] > .4:  # both hands fly up
                    foley.append((take.start + at + .03, "whoosh_*", -9, pan))
                doing = parts[min(k, len(parts) - 1)]
                if doing == "facepalm" and far > .1:
                    foley.append((take.start + at + .15, "slap" if m.who != "bot" else "clank", -3 if m.who != "bot" else -5, pan))
                if doing in ("desk", "lean_in") and far > .1:
                    foley.append((take.start + at + .15, "put_*", -25, pan))
                before = goal
            if m.mood != m.before and m.mood in ("sweating", "panicking", "crying"):  # the first drop
                foley.append((take.start + (.15 if m.speaks else getattr(perf, "react", 0) + .2), "plip", -16, pan))
            if parts[0] == "type":
                foley.append((take.start + .03, "typing", -22, pan))
            thing = things.thing(m.holds)[0]
            if thing and had.get(m.who) != thing:
                foley.append((take.start + .05, "pick_1" if thing != "phone" else "handset", -21, pan))
            had[m.who] = thing
            if m.sign and signs.get(m.who) != m.sign:
                cues.append((take.start + .02, "pop"))
            signs[m.who] = m.sign
    return cues, foley


def _page(script, s: dict, theme: dict, total: int) -> str:
    from ..scenes import scene_html

    sc = script.scenes[s["index"]]
    return scene_html(sc.visual, theme, s["words"], s["end"] - s["start"], s["index"], total, s["start"], script.timer, script.captions,
                      sc.speaker, script.series, script.chapters, sc.chapter, script.hud)


def _pages(script, scenes, theme, job: Path, fps: int) -> None:
    """Record the scenes that aren't 3D, named after their first frame."""
    from .. import render

    for s in scenes:
        if not s["solid"]:
            n = round(s["end"] * fps) - round(s["start"] * fps)
            render.render([(_page(script, s, theme, len(scenes)), n / fps)], job / "parts" / f"{round(s['start'] * fps):05d}.mp4", fps)


# ----- captions -----
HEAD = """[Script Info]
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: word,Fredoka Bold,128,&H00FFFFFF,&H00180F14,&H78000000,0,1,11,4,5,60,60,0,1
Style: title,Fredoka Bold,92,&H00FFFFFF,&H00180F14,&H78000000,0,1,10,4,8,60,60,0,1
Style: label,Fredoka Bold,44,&H00FFFFFF,&H00180F14,&H78000000,0,1,7,2,8,60,60,0,1
Style: tag,Fredoka Bold,50,&H00FFFFFF,&H00331F14,&H00000000,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
YELLOW = r"{\c&H2FD9FF&}"
WORD_Y, LOW_Y = 1310, 1405  # where the spoken words are; lower when someone holds something in front of them


def _ts(t: float) -> str:
    c = max(0, round(t * 100))
    return f"{c // 360000}:{c // 6000 % 60:02d}:{c // 100 % 60:02d}.{c % 100:02d}"


def _shouted(w: dict) -> bool:
    return bool(w.get("key")) or (w["w"].isupper() and len(re.sub(r"\W", "", w["w"])) > 1)


def chunks(words: list[dict]) -> list[list[dict]]:
    """One word at a time. Very quick ones share a caption so nothing flickers; the word that matters stands alone."""
    out, cur = [], []
    for w, nxt in zip(words, [*words[1:], None]):
        cur.append(w)
        if nxt is None:
            out.append(cur)
            break
        shown = nxt["s"] - cur[0]["s"]
        if (shown >= .27 or re.search(r"[.!?,;:…]$", w["w"]) or len(" ".join(x["w"] for x in cur)) + 1 + len(nxt["w"]) > 14
                or (_shouted(nxt) != _shouted(w) and shown >= .12)):
            out.append(cur)
            cur = []
    return out


def _wrap(text: str, size: int, width: int = 900) -> str:
    """Two lines at most (three for long ones), split where they come out equally long."""
    words, per = text.split(), .56 * size
    if len(text.replace("*", "")) * per <= width:
        return text
    best = min(range(1, len(words)), key=lambda k: max(len(" ".join(words[:k]).replace("*", "")), len(" ".join(words[k:]).replace("*", "")))) if len(words) > 1 else 0
    return r"\N".join((" ".join(words[:best]), " ".join(words[best:]))) if best else text


def _tag(b: dict) -> list[str]:
    """A machine part's label: a dark pill with its name, and a thin line to the part that follows it."""
    x, y, w, h = b["x"], b["y"], b["w"], b["h"]
    q, k = h / 2, h / 2 * .448
    pill = (f"m {q:.0f} 0 l {w - q:.0f} 0 b {w - k:.0f} 0 {w:.0f} {k:.0f} {w:.0f} {q:.0f} b {w:.0f} {h - k:.0f} {w - k:.0f} {h:.0f} {w - q:.0f} {h:.0f} "
            f"l {q:.0f} {h:.0f} b {k:.0f} {h:.0f} 0 {h - k:.0f} 0 {q:.0f} b 0 {k:.0f} {k:.0f} 0 {q:.0f} 0")
    pop = r"\fscx40\fscy40\t(0,90,\fscx106\fscy106)\t(90,150,\fscx100\fscy100)\fad(0,80)"
    ev = []
    for (at, px, py), nxt in zip(b["line"], [*b["line"][1:], (b["end"],)]):
        ex = max(x - w / 2 + q, min(x + w / 2 - q, px))  # leaves the pill where the part is
        ey = y + (h / 2 - 4) * (1 if py > y else -1)
        long = math.hypot(px - ex, py - ey) or 1
        nx, ny, r = (py - ey) / long * 2.6, (ex - px) / long * 2.6, 9
        dot = f"m {px - r:.1f} {py:.1f} b {px - r:.1f} {py - 1.33 * r:.1f} {px + r:.1f} {py - 1.33 * r:.1f} {px + r:.1f} {py:.1f} b {px + r:.1f} {py + 1.33 * r:.1f} {px - r:.1f} {py + 1.33 * r:.1f} {px - r:.1f} {py:.1f}"
        ev.append(f"Dialogue: 0,{_ts(at)},{_ts(nxt[0])},tag,,0,0,0,,{{\\an7\\pos(0,0)\\bord2\\p1}}m {ex + nx:.1f} {ey + ny:.1f} l {px + nx:.1f} {py + ny:.1f} {px - nx:.1f} {py - ny:.1f} {ex - nx:.1f} {ey - ny:.1f} {dot}")
    ev.append(f"Dialogue: 1,{_ts(b['start'])},{_ts(b['end'])},tag,,0,0,0,,{{\\pos({x:.0f},{y:.0f})\\bord0\\c&H33211A&\\1a&H18&{pop}\\p1}}{pill}")
    ev.append(f"Dialogue: 1,{_ts(b['start'])},{_ts(b['end'])},tag,,0,0,0,,{{\\pos({x:.0f},{y:.0f})\\bord0{pop}}}{b['text']}")
    return ev


HEART = "m 24 44 b 8 32 0 24 0 14 b 0 5 7 0 13 0 b 18 0 22 3 24 7 b 26 3 30 0 35 0 b 41 0 48 5 48 14 b 48 24 40 32 24 44"
BUBBLE = "m 8 0 l 40 0 b 45 0 48 3 48 8 l 48 24 b 48 29 45 32 40 32 l 22 32 l 10 44 l 12 32 l 8 32 b 3 32 0 29 0 24 l 0 8 b 0 3 3 0 8 0"
PLUS = "m 17 0 l 29 0 l 29 16 l 46 16 l 46 28 l 29 28 l 29 44 l 17 44 l 17 28 l 0 28 l 0 16 l 17 16"


def reminder(script, scenes: list[dict]) -> list[str]:
    """The last seconds: the question for the comments, and LIKE, COMMENT, FOLLOW popping up one by one. At the top, away from faces,
    the spoken words and the apps' own buttons, and only for people who watched to the end: a request halfway makes them leave."""
    last, end = scenes[-1], scenes[-1]["end"]
    if script.soundtrack or not last["solid"] or end < 8:
        return []
    start = end - 2.6
    for s in scenes:  # not on top of a "5 minutes later" or the title
        if s["visual"].get("card") or s is scenes[0]:
            start = max(start, min(s["end"], s["start"] + 1.5) + .05)
    if end - start < 1:
        return []
    ask = script.ask.strip()
    pop = r"\fscx50\fscy50\t(0,90,\fscx108\fscy108)\t(90,150,\fscx100\fscy100)"
    ev, y = [], 330 if ask else 250
    if ask:
        ev.append(f"Dialogue: 3,{_ts(start)},{_ts(end)},title,,0,0,0,,{{\\an5\\pos(540,244)\\fs{min(76, int(900 / max(1, len(ask)) / .54))}{pop}}}{YELLOW}{ask}")
    for k, (x, icon, colour, word) in enumerate(((210, HEART, "&H5A4BFF&", "LIKE"), (505, BUBBLE, "&HFFC46F&", "COMMENT"), (840, PLUS, "&H7BE07B&", "FOLLOW"))):
        at = start + .25 + .22 * k
        wide = 29 * len(word)
        ev.append(f"Dialogue: 3,{_ts(at)},{_ts(end)},tag,,0,0,0,,{{\\an5\\pos({x - wide / 2 - 18:.0f},{y})\\bord5\\3c&H180F14&\\c{colour}{pop}\\p1}}{icon}")
        ev.append(f"Dialogue: 3,{_ts(at)},{_ts(end)},tag,,0,0,0,,{{\\an5\\pos({x + 24},{y})\\bord6\\3c&H180F14&{pop}}}{word}")
    return ev


def captions(script, scenes: list[dict], out: Path, tags: dict | None = None) -> Path:
    ev = []
    for s in scenes:
        if not s["solid"]:
            continue
        for b in (tags or {}).get(s.get("index"), []):
            ev += _tag(b)
        groups = chunks(s["words"])
        for g, nxt in zip(groups, [*groups[1:], None]):
            a, b = s["start"] + g[0]["s"] - .04, s["start"] + g[-1]["e"] + .16
            if nxt:
                b = min(b, s["start"] + nxt[0]["s"] - .04) if nxt[0]["s"] - g[-1]["e"] > .2 else s["start"] + nxt[0]["s"] - .04
            b = min(b, s["end"])
            text = " ".join(f"{YELLOW}{w['w']}{{\\c}}" if _shouted(w) else w["w"] for w in g)
            text = re.sub(r"[.,;:](?=(\{\\c\})?$)", "", text.replace("...", "…"))
            size = min(156 if any(map(_shouted, g)) else 128, int(900 / max(1, len(" ".join(w["w"] for w in g))) / .56))  # the word that matters is bigger
            y = LOW_Y if any(p <= max(a, s["start"]) + .05 < q for p, q in s.get("low", [])) else WORD_Y
            ev.append(f"Dialogue: 1,{_ts(max(s['start'], a))},{_ts(b)},word,,0,0,0,,{{\\pos(540,{y})\\fs{size}\\fscx80\\fscy80\\t(0,60,\\fscx107\\fscy107)\\t(60,110,\\fscx100\\fscy100)}}{text}")
        if s["visual"].get("card"):
            ev.append(f"Dialogue: 2,{_ts(s['start'])},{_ts(min(s['end'], s['start'] + 1.5, max(s['start'] + 1, s.get('cut', s['end']))))},title,,0,0,0,,{{\\pos(540,230)\\fs100\\fad(60,160)}}{YELLOW}{_wrap(s['visual']['card'], 100)}")
    first = scenes[0]
    if first["solid"] and script.scenes[0].visual.headline.strip():  # who and what, for people watching without sound
        head = script.scenes[0].visual.headline.strip()
        size = 92 if len(head) <= 34 else 78
        rich = re.sub(r"\*([^*]+)\*", lambda m: YELLOW + m.group(1) + r"{\\c}".replace(r"\\", "\\"), _wrap(head, size))
        end = min(first["end"], max(first["start"] + 2.2, first["end"])) - .02
        pop = r"\fscx70\fscy70\t(0,90,\fscx105\fscy105)\t(90,150,\fscx100\fscy100)\fad(0,120)"
        y = 272 if script.series else 214  # Instagram's buttons cover the top 210
        if script.series:
            ev.append(f"Dialogue: 2,{_ts(0)},{_ts(end)},label,,0,0,0,,{{\\pos(540,{y - 62})\\fad(0,120)}}{script.series}")
        ev.append(f"Dialogue: 2,{_ts(0)},{_ts(end)},title,,0,0,0,,{{\\pos(540,{y})\\fs{size}{pop}}}{rich}")
    ev += reminder(script, scenes)
    out.write_text(HEAD + "\n".join(ev) + "\n")
    return out


# ----- 2. filming -----
def film(job: Path, part: str = "1/1") -> None:
    """Film (part k of n of) the 3D scenes on this computer. It already uses the whole processor: one at a time is fastest."""
    exe = blender()
    if not exe:
        raise RuntimeError("No Blender here: set BLENDER_PYTHON to a Python with `bpy` and `opencv-python-headless`")
    subprocess.run([exe, str(Path(__file__).with_name("shoot.py")), str((job / "job.json").resolve()), str((job / "parts").resolve()), "--part", part],
                   check=True, stderr=subprocess.DEVNULL)


def storyboard(script, theme: dict, cfg: Config, job: Path, out: Path, together: int = 4) -> list[Path]:
    """A picture of every shot with its captions on it, 10 to a sheet, to check the staging before filming (about a minute)."""
    from .. import render

    exe = blender()
    data = plan(script, theme, cfg, job, in_3d=bool(exe), pages=False)
    for old in job.glob("shot-*.jpg"):
        old.unlink()
    pics: list[tuple[float, str, Path]] = []
    if data["scenes"]:
        (job / "small.json").write_text(json.dumps({**data, "size": [360, 640], "out": [540, 960]}))
        shoot = str(Path(__file__).with_name("shoot.py"))
        runs = [subprocess.Popen([exe, shoot, str((job / "small.json").resolve()), str((job / "shot.jpg").resolve()), "--stills", "shots", "--part", f"{q + 1}/{together}"],
                                 stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL) for q in range(together)]
        if any([r.wait() for r in runs]):
            raise RuntimeError("The test pictures stopped with an error")
        for i, s in enumerate(act.plan_shots(act.make_takes(data["scenes"], data["things"], data["world"]), data["scenes"])):
            pics.append(((s.start + s.end) / 2, f"scene {data['scenes'][s.scene]['index'] + 1}   {s.kind} {s.on}", job / f"shot-{i + 1:02d}.jpg"))
    for s in data["timeline"]:
        if s["index"] in data["flat"]:
            pic, d = job / f"shot-flat-{s['index'] + 1:02d}.jpg", s["end"] - s["start"]
            render.still(_page(script, s, theme, len(data["timeline"])), max(0, d - .35), pic)
            pics.append((s["end"] - .35, f"scene {s['index'] + 1}   {script.scenes[s['index']].visual.layout}", pic))
    done = []
    for k, (t, name, pic) in enumerate(sorted(pics)):
        burn = "" if "flat" in pic.name else f"setpts=PTS+{t:.3f}/TB,ass={job / 'captions.ass'}:fontsdir={FONTS},setpts=PTS-STARTPTS,"
        label = f"{k + 1}   {int(t // 60)}\\:{t % 60:04.1f}   {name}"
        cap = job / f"cap-{k + 1:02d}.jpg"
        _ff("-loop", "1", "-i", str(pic), "-frames:v", "1", "-vf", f"{burn}scale=360:640,drawtext=fontfile={FONTS / 'Anton-Regular.ttf'}:text='{label}':x=6:y=5:"
            "fontsize=19:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=4", str(cap))
        done.append(cap)
    sheets = []
    for k in range(0, len(done), 10):
        some, sheet = done[k:k + 10], out.with_name(f"{out.stem}-board-{k // 10 + 1}.jpg")
        _ff(*[x for p in some for x in ("-i", str(p))], "-filter_complex",
            "".join(f"[{q}:v]" for q in range(len(some))) + f"concat=n={len(some)}:v=1:a=0,tile=5x{(len(some) + 4) // 5}:padding=5", "-frames:v", "1", "-q:v", "3", str(sheet))
        sheets.append(sheet)
    return sheets


# ----- 3. the final cut -----
def _ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def join(job: Path, out: Path) -> Path:
    data = json.loads((job / "job.json").read_text())
    parts = sorted((job / "parts").glob("[0-9]*.mp4"))
    have = sum(int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(p)],
                                  capture_output=True, text=True, check=True).stdout.strip().strip(",")) for p in parts)
    want = round(data["seconds"] * data["fps"])
    if abs(have - want) > 2:
        raise RuntimeError(f"Some of the film is missing: {have} of {want} frames in {len(parts)} parts")
    (job / "parts.txt").write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    _ff("-f", "concat", "-safe", "0", "-i", str(job / "parts.txt"), "-i", str(job / "sound.wav"), "-vf", f"ass={job / 'captions.ass'}:fontsdir={FONTS}", "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-profile:v", "high", "-r", str(data["fps"]), "-g", str(data["fps"] * 2),
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out))
    return out


def build(script, theme: dict, cfg: Config, job: Path, out: Path) -> list[dict]:
    """The whole thing on this computer. 3D scenes use the older, simpler 3D look if there's no Blender here."""
    data = plan(script, theme, cfg, job, in_3d=bool(blender()))
    if data["scenes"]:
        film(job)
    join(job, out)
    (job / "timeline.json").write_text(json.dumps(data["timeline"]))
    return data["timeline"]
