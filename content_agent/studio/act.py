"""The acting and the camera: turns a script's scenes into shots, and every character into motion.

No Blender in here, only numbers, so it can be tested on its own. Every part of the body moves on a spring: it starts
before the word, overshoots a little and settles, and nobody ever stands frozen.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

import numpy as np

from . import machines
from .things import ONE_HAND, Prop, arrange, said, thing

# Hand positions are measured from the waist, for a grown-up: x to the right of the picture, y away from the camera, z up.
# h: where the wrist is, f: where the back of the hand faces, d: where the fingers point (0 0 0 = along the arm).
UP, AWAY, FLAT = (0, .1, 1), (0, 1, 0), (0, -.2, 1)
OPEN_R = dict(hrf=(.2, -.25, -1), hrd=(-.45, -.85, .28))
OPEN_L = dict(hlf=(-.2, -.25, -1), hld=(.45, -.85, .28))
POSES = {
    "rest": {},
    "explain": dict(hr=(-.25, -.27, .27), hl=(.25, -.27, .27), **OPEN_R, **OPEN_L),
    "right": dict(hr=(-.26, -.29, .33), **OPEN_R, sway=-2),
    "left": dict(hl=(.26, -.29, .33), **OPEN_L, sway=2),
    "shrug": dict(hr=(-.37, -.15, .33), hl=(.37, -.15, .33), hrf=(.3, .1, -1), hlf=(-.3, .1, -1), hrd=(-1, -.35, .3), hld=(1, -.35, .3), tilt=9, bob=.012, lean=-3),
    "point": dict(hl=(.20, -.34, .40), hlf=(0, -.1, 1), hld=(.12, -1, .02), one_l=1, lean=5),
    "point_up": dict(hr=(-.27, -.20, .60), hrf=(0, .9, .2), hrd=(0, -.05, 1), one_r=1, nod=-4),
    "hips": dict(hr=(-.285, -.03, .07), hl=(.285, -.03, .07), er=(-1, .25, .1), el=(1, .25, .1), hrf=(-.6, -.8, 0), hlf=(.6, -.8, 0), hrd=(.7, -.2, -.6), hld=(-.7, -.2, -.6)),
    "crossed": dict(hr=(.08, -.215, .245), hl=(-.08, -.235, .30), er=(-.8, -.3, -.9), el=(.8, -.3, -.9), hrf=(0, -1, .1), hlf=(0, -1, .1), hrd=(1, .05, .16), hld=(-1, .05, .10), lean=-3),
    "chin": dict(hr=(-.075, -.27, .455), hl=(-.02, -.225, .20), hrf=(-.5, -.8, 0), hrd=(.1, .1, 1), hlf=(0, -1, .2), hld=(-1, 0, .1), tilt=-6),
    "cheeks": dict(hr=(-.285, -.17, .62), hl=(.285, -.17, .62), er=(-1, -.1, -.6), el=(1, -.1, -.6), hrf=(-1, -.2, 0), hlf=(1, -.2, 0), hrd=(.1, 0, 1), hld=(-.1, 0, 1)),
    "head": dict(hr=(-.33, -.06, .72), hl=(.33, -.06, .72), er=(-1, .1, .1), el=(1, .1, .1), hrf=(-1, -.1, .1), hlf=(1, -.1, .1), hrd=(.45, 0, 1), hld=(-.45, 0, 1)),
    "facepalm": dict(hr=(-.105, -.30, .690), er=(-1, -.2, -.5), hrf=(0, -1, .1), hrd=(.40, .10, .90), nod=20, tilt=-7, lean=5, reach=.32),
    "belly": dict(hr=(-.10, -.225, .14), hl=(.10, -.225, .11), hrf=(0, -1, 0), hlf=(0, -1, 0), hrd=(1, 0, .1), hld=(-1, 0, .1), lean=9, nod=-6),
    "fists": dict(hr=(-.315, -.10, .095), hl=(.315, -.10, .095), hrf=(-1, -.3, 0), hlf=(1, -.3, 0), lean=9),
    "cheer": dict(hr=(-.33, -.07, .78), hl=(.33, -.07, .78), er=(-1, 0, .2), el=(1, 0, .2), hrf=(0, 1, 0), hlf=(0, 1, 0), hrd=UP, hld=UP, bob=.02, nod=-8, lean=-3),
    "throw": dict(hr=(-.38, -.13, .60), hl=(.38, -.13, .60), hrf=(.1, .9, -.3), hlf=(-.1, .9, -.3), hrd=(-.5, -.2, 1), hld=(.5, -.2, 1), lean=-7, nod=-5),
    "stop": dict(hr=(-.17, -.35, .44), hl=(.17, -.35, .44), hrf=(0, 1, 0), hlf=(0, 1, 0), hrd=UP, hld=UP, lean=-6),
    "phone": dict(hl=(.315, -.055, .60), el=(1, -.2, -.5), hlf=(1, -.15, 0), hld=(-.03, -.10, 1), tilt=5),
    "phone_out": dict(hl=(.10, -.35, .42), hlf=(0, -.5, -.6), hld=(-.1, -.3, 1), nod=10),
    "type": dict(hr=(-.105, -.335, .205), hl=(.105, -.335, .205), hrf=FLAT, hlf=FLAT, hrd=(.12, -1, -.12), hld=(-.12, -1, -.12), nod=7, lean=3),
    "desk": dict(hr=(-.19, -.315, .205), hl=(.19, -.315, .205), hrf=FLAT, hlf=FLAT, hrd=(.35, -1, -.05), hld=(-.35, -1, -.05), lean=3),
    "lean_in": dict(hr=(-.20, -.34, .205), hl=(.20, -.34, .205), hrf=FLAT, hlf=FLAT, hrd=(.35, -1, 0), hld=(-.35, -1, 0), lean=13, nod=-7),
    "beg": dict(hr=(-.032, -.28, .36), hl=(.032, -.28, .36), hrf=(-1, 0, 0), hlf=(1, 0, 0), hrd=UP, hld=UP, lean=8, tilt=6, nod=-4),
    "collar": dict(hr=(-.09, -.225, .415), hrf=(-.4, -.9, 0), hrd=(.25, .15, 1), tilt=-5, nod=-3),
    "scratch": dict(hr=(-.33, -.03, .70), er=(-1, .1, 0), hrf=(-1, .1, .2), hrd=(.5, .1, 1), tilt=9),
    "wave": dict(hr=(-.37, -.14, .62), er=(-1, .1, -.5), hrf=(0, 1, 0), hrd=UP, tilt=-5),
    "wipe": dict(hr=(-.135, -.285, .585), hl=(.135, -.285, .585), hrf=(-.3, -1, 0), hlf=(.3, -1, 0), hrd=(.35, .1, 1), hld=(-.35, .1, 1), nod=9, lean=5),
    "hold": dict(hr=(-.15, -.29, .30), hl=(.15, -.29, .30), hrf=(-1, -.2, -.3), hlf=(1, -.2, -.3), hrd=(.15, -.7, .7), hld=(-.15, -.7, .7), nod=5),
    "show": dict(hr=(-.15, -.33, .40), hl=(.15, -.33, .40), hrf=(-1, .3, 0), hlf=(1, .3, 0), hrd=(.1, -.4, 1), hld=(-.1, -.4, 1), lean=4),
    "thumbs_up": dict(hr=(-.21, -.33, .37), hrf=(-1, -.2, .1), hrd=(.55, -.8, 0), lean=3),
    "salute": dict(hr=(-.27, -.21, .69), er=(-1, -.1, .1), hrf=(-.3, -.3, 1), hrd=(.75, -.1, .35)),
    "sleep": dict(nod=24, tilt=10, lean=9, bob=-.012),
}
HELD_UP = {  # "show" for what fits in one hand: its front to us
    "card": dict(hr=(-.19, -.34, .43), er=(-1, -.1, -.7), hrf=(0, 1, 0), hrd=(.10, -.10, 1), lean=3),
    "phone": dict(hl=(.19, -.34, .43), el=(1, -.1, -.7), hlf=(0, 1, 0), hld=(-.10, -.10, 1), lean=3),
}
# What someone does while they listen, and while they talk, for every mood (used when the script doesn't say).
LISTEN = {"neutral": "rest", "happy": "rest", "shocked": "throw", "angry": "hips", "panicking": "cheeks", "crying": "wipe", "sleeping": "sleep", "thinking": "chin",
          "smug": "crossed", "laughing": "belly", "sweating": "collar", "deadpan": "rest", "confused": "scratch", "sad": "rest"}
TALK = {"neutral": ("right", "explain"), "happy": ("explain", "left"), "shocked": ("throw", "stop"), "angry": ("point", "fists"), "panicking": ("throw", "head"),
        "crying": ("beg", "wipe"), "sleeping": ("sleep",), "thinking": ("chin", "point_up"), "smug": ("left", "crossed"), "laughing": ("belly", "point"),
        "sweating": ("explain", "collar"), "deadpan": ("rest", "right"), "confused": ("shrug", "scratch"), "sad": ("right", "rest")}
BODY = {"happy": dict(lean=-1), "shocked": dict(lean=-6, nod=-3), "angry": dict(lean=5, nod=5), "panicking": dict(lean=3), "crying": dict(nod=9, lean=5), "sad": dict(nod=9, lean=4),
        "sleeping": dict(nod=22, tilt=9), "thinking": dict(tilt=-6), "smug": dict(lean=-4, tilt=6, nod=-4), "sweating": dict(lean=-2, nod=2), "confused": dict(tilt=9)}
LOW = {"rest", "hips", "fists", "belly"}  # hands that would go through a desk

SIZES = ("wide", "two", "medium", "closeup", "low", "over", "insert")
STATES = ("lights off", "plugged", "fridge open", "fridge empty", "night", "christmas")  # what can be different about a place
# Where people stand in each set: (x, y, yaw); things to look at closely: (x, y, z, how wide the picture is).
MARKS = {
    "callcenter": {"desk": (0, .02, 0), "left": (-.62, .30, 20), "right": (.61, .28, -20)},
    "home": {"centre": (-.05, -.05, 0), "left": (-.44, 0, 16), "right": (.40, .02, -16), "far left": (-.66, .02, 18), "middle": (-.03, .36, 0), "far right": (.58, .04, -18), "tree": (1.02, .50, .92, 1.45), "plug": (1.10, -.10, .50, .84)},
    "kitchen": {"centre": (-.05, -.05, 0), "left": (-.44, 0, 16), "right": (.40, .02, -16), "far left": (-.66, .02, 18), "middle": (-.03, .36, 0), "far right": (.58, .04, -18), "fridge": (-1.25, 1.15, .95, 1.6),
                "stove": (.84, 1.3, .84, .80), "sink": (-.16, 1.3, .85, 1.1), "table": (1.56, .42, .68, .95)},
    "office": {"centre": (0, 0, 0), "left": (-.42, 0, 18), "right": (.42, .02, -18), "far left": (-.62, .02, 20), "middle": (0, .38, 0), "far right": (.62, .04, -20)},
    "street": {"centre": (0, 0, 0), "left": (-.42, 0, 18), "right": (.42, .02, -18), "far left": (-.62, .02, 20), "middle": (0, .38, 0), "far right": (.62, .04, -20)},
    "store": {"centre": (0, 0, 0), "left": (-.42, 0, 18), "right": (.42, .02, -18), "far left": (-.62, .02, 20), "middle": (0, .38, 0), "far right": (.62, .04, -20)},
    "stage": {"centre": (0, 0, 0), "left": (-.42, 0, 18), "right": (.42, .02, -18), "far left": (-.62, .02, 20), "middle": (0, .38, 0), "far right": (.62, .04, -20)},
}

CH = ["lean", "sway", "twist", "bob", "squash", "nod", "turn", "tilt", "one_r", "one_l", "reach"]
VEC = ["hr", "hl", "hrf", "hlf", "hrd", "hld", "er", "el"]
FACE = ("open", "arc", "wide", "slant", "low", "brow", "angle", "curve", "lift", "mw", "mo", "smile", "round", "side", "wavy", "gx", "gz")
KEYS = CH + [f"{v}{a}" for v in VEC for a in "xyz"] + [f"f_{k}" for k in FACE]
IDX = {k: i for i, k in enumerate(KEYS)}
_FREQ = {"lean": 2.1, "sway": 1.8, "twist": 2.1, "bob": 3.2, "squash": 4.5, "nod": 3.3, "turn": 3.0, "tilt": 2.6, "one_r": 9, "one_l": 9}
FREQ = np.array([_FREQ.get(k, 11.0 if k.startswith("f_") else 3.6 if k[:2] in ("hr", "hl") and k[2] in "xyz" else 4.6) for k in KEYS])
DAMP = np.array([.42 if k == "squash" else .95 if k.startswith("f_") or k.startswith("one") else .60 if k in ("bob", "nod", "turn", "tilt") else .66 for k in KEYS])


@dataclass
class Shot:
    start: float
    end: float
    kind: str  # wide, two, medium, closeup, low, over, insert
    on: str  # who or what it's about
    scene: int
    zoom: tuple = (1.0, 1.045)
    shake: float = 0.0
    whip: bool = False
    place: str = ""  # a cutaway to another set, without people ("insert tree@home")
    lit: bool = False  # the moment before the lights go out: still show them on
    titled: bool = False  # the opening title is on screen: keep eyes out from under it
    view: object = None  # a machine on its table: how the camera goes around it (machines.View)
    bumps: tuple = ()  # (when, how hard): something heavy lands and the camera feels it


@dataclass
class Member:
    """One character in one scene."""
    who: str
    mood: str
    before: str  # the mood they had until now
    speaks: bool
    action: str = ""
    holds: str = ""
    sign: str = ""
    at: tuple = (0, 0, 0)  # x, y, yaw
    desk: bool = False
    look: float | None = None  # which way the others are (degrees), None = nobody there
    seed: int = 0
    turn: float | None = None  # when a listener's face changes: on camera if there's a shot of them (plan_shots knows)


@dataclass
class Take:
    """One scene: who's in it, where, and the line that's said."""
    index: int
    start: float
    end: float
    setting: str
    words: list
    members: list[Member] = field(default_factory=list)
    speaker: str = ""
    state: list = field(default_factory=list)
    props: list[Prop] = field(default_factory=list)  # what's standing around
    fresh: str = ""  # the thing that's new in this scene


def _vec(pose: dict, base: dict) -> dict:
    """A pose as numbers for every channel, on top of the relaxed one."""
    out = dict(base)
    for k, v in pose.items():
        if k in VEC:
            for a, x in zip("xyz", v):
                out[k + a] = x
        else:
            out[k] = out.get(k, 0) + v
    return out


def rest(desk: bool) -> dict:
    p = dict(hr=(-.265, -.035, .085), hl=(.265, -.035, .085), hrf=(-.85, -.5, 0), hlf=(.85, -.5, 0), hrd=(0, 0, 0), hld=(0, 0, 0), er=(-.7, .35, -.6), el=(.7, .35, -.6))
    if desk:
        p.update({k: v for k, v in POSES["desk"].items() if k in VEC})
    return _vec(p, {k: 0.0 for k in KEYS})


def beats(words: list) -> list[float]:
    """The words that get a nod or a hand beat: long, shouted or at the end of a phrase, never two in a row."""
    out = []
    for w in words:
        raw = w["w"]
        n = len(re.sub(r"\W", "", raw))
        strong = (raw.isupper() and n > 1) * 3 + (n >= 6) * 1.5 + (n >= 4) + bool(re.search(r"[!?.,]$", raw))
        if strong >= 1 and (not out or w["s"] - out[-1] > .42):
            out.append(w["s"])
    return out


def heard(take: Take) -> float:
    """When a listener has heard enough to react: right after the first key word, or a bit past the middle of the line."""
    key = next((w["e"] + .08 for w in take.words if w.get("key") or (w["w"].isupper() and len(re.sub(r"\W", "", w["w"])) > 1)), None)
    return min(max(.25, key or (take.words[-1]["e"] * .55 if take.words else 0)), max(.25, take.end - take.start - .7))


def _mood_face(mood: str) -> dict:
    from .moods import MOODS

    m = MOODS.get(mood, MOODS["neutral"])
    return {f"f_{k}": float(m.get(k, 0)) for k in FACE}


class Performance:
    """Works out one character's movement through one scene: ask it for any moment with at(t)."""

    RATE = 120

    def __init__(self, m: Member, take: Take):
        self.m, self.take = m, take
        rng = np.random.default_rng(1000 + m.seed * 17 + take.index * 131)
        self.rng, self.look, d = rng, 0.0, take.end - take.start  # look: when they look at us in a silent scene
        self.phase = rng.uniform(0, 6.28, 6)
        base = rest(m.desk)
        ev = [(0.0, self._target(base, m.before, self._pose(m.before, m.speaks, 0, first=True), glance=0))]
        words, talk_end = take.words, (take.words[-1]["e"] if take.words else 0)
        if m.speaks:
            ev.append((.0, self._target(base, m.mood, self._pose(m.mood, True, 0), glance=0)))
            switch = [w["e"] + .02 for w in words[:-1] if re.search(r"[.!?,]$", w["w"]) and .6 < w["e"] < talk_end - .5]
            if not switch and talk_end > 2.0:
                switch = [b for b in beats(words) if b > talk_end * .45][:1]
            for i, s in enumerate(switch[:3]):
                ev.append((s, self._target(base, m.mood, self._pose(m.mood, True, i + 1), glance=(i + 1) % 2)))
            ev.append((talk_end + .10, self._target(base, m.mood, self._pose(m.mood, True, len(switch[:3])), glance=1)))
        else:  # listeners react after they've heard enough
            react = .12 if m.before == m.mood else m.turn if m.turn is not None else heard(take)
            ev.append((react, self._target(base, m.mood, self._pose(m.mood, False, 0), glance=0)))
            if not words and self._pose(m.mood, False, 0) == "facepalm":  # and then they look at us from behind that hand
                self.look = react + min(.95, .45 * (d - react))
                ev.append((self.look, self._target(base, m.mood, "facepalm", glance=3)))
            elif not words and m.mood not in ("deadpan", "sleeping", "crying", "laughing"):  # a silent look: a glance at the trouble, then right at us
                self.look = react + .62 * (d - react)
                ev += [(at, self._target(base, m.mood, self._pose(m.mood, False, 0), glance=g)) for at, g in ((react + .30 * (d - react), 2), (self.look, 3))]
            elif d - react > 1.8:
                ev.append((react + 1.2, self._target(base, m.mood, self._pose(m.mood, False, 0), glance=1)))
            self.react = react
        self.events = sorted(ev, key=lambda e: e[0])
        self.hits = beats(words) if m.speaks else []
        self.landings = [(p.spots[0][5] - take.start, p.spots[0][0] - m.at[0], p.size * min(3, len(p.spots)) ** .5) for p in take.props if p.landed > take.start]
        self.blinks, t = [], rng.uniform(.3, 1.4)
        while t < d:
            self.blinks.append(t)
            t += rng.uniform(1.6, 3.6) if rng.random() > .18 else .28
        if m.mood == "sleeping":
            self.blinks = []
        self._run(d)

    def _pose(self, mood: str, speaks: bool, i: int, first=False) -> str:
        m = self.m
        what = thing(m.holds)[0]
        both = what and what not in ONE_HAND  # it takes two hands, so they can't wave at the same time
        if m.action and not first:
            parts = m.action.split("+")  # "phone+point": one after the other
            name = parts[min(i, len(parts) - 1)]
            if not both or name in ("show", "hold"):
                return name
        if both:
            return "show" if speaks and what != "mug" else "hold"
        if m.holds.split(":")[0] == "phone" or m.action.startswith("phone"):
            return "phone"
        if speaks and not first:
            options = TALK.get(mood, TALK["neutral"])
            return options[(i + m.seed) % len(options)]
        name = LISTEN.get(mood, "rest")
        return "desk" if m.desk and name in LOW else name

    def _target(self, base: dict, mood: str, pose: str, glance: int) -> np.ndarray:
        m = self.m
        p = POSES.get(pose, {})
        if pose in ("show", "hold"):
            p = HELD_UP.get(thing(m.holds)[0], p)
        if pose == "phone" and m.speaks:  # the free hand talks too
            p = {**p, "hr": POSES["right"]["hr"], **OPEN_R}
        v = _vec({**p}, base)
        for k, x in BODY.get(mood, {}).items():
            v[k] += x * .7
        v.update(_mood_face(mood))
        if mood == "happy" and not glance:
            v.update(f_arc=0.0, f_open=1.0, f_brow=.6)
        if pose == "facepalm":  # eyes closed. The hand only opens up for a look at us
            v["nod"] -= 9 * (glance == 3)
            v.update({} if glance == 3 else dict(f_open=0.0, f_arc=0.0, f_wide=0.0))
        yaw = m.at[2]
        if m.look is None:  # alone: talk to somewhere just beside the camera
            aim = -yaw * .8 + (7 if m.seed % 2 else -7) * (0 if glance else 1)
        else:  # face the other person, but cheat towards the camera so we see the face
            aim = (m.look - yaw) * (.62 if not glance else .18) - yaw * (.1 if not glance else .75)
        if glance == 2:
            aim = (30 if m.seed % 2 else -30) if m.look is None else m.look - yaw
            v["f_brow"] -= .25
        if glance == 3:  # caught: the mouth closes a little, the head comes forward
            aim, v["f_mo"], v["nod"], v["lean"] = -yaw, v["f_mo"] * .45, v["nod"] + 5, v["lean"] + 4
        aim = max(-42.0, min(42.0, aim))
        v["turn"] += aim * .8
        v["twist"] += aim * .16
        v["f_gx"] += max(-1.0, min(1.0, aim / 34)) if v["f_gx"] == 0 else 0
        return np.array([v[k] for k in KEYS])

    def _run(self, d: float):
        n = int(math.ceil((d + .2) * self.RATE)) + 2
        dt = 1 / self.RATE
        w = 2 * math.pi * FREQ
        x = self.events[0][1].copy()
        vel = np.zeros_like(x)
        out = np.empty((n, len(x)))
        k, target = 0, self.events[0][1]
        jolt = {"shocked": -.055, "panicking": -.035, "laughing": .03, "angry": .02}.get(self.m.mood, 0) if self.m.mood != self.m.before else 0
        jolt_at = 0.02 if self.m.speaks else getattr(self, "react", .1)
        for i in range(n):
            t = i * dt
            while k < len(self.events) and self.events[k][0] <= t + 1e-9:
                target = self.events[k][1]
                k += 1
            goal = target
            if self.hits or jolt:
                goal = target.copy()
                for h in self.hits:  # a beat: the hands and head dip just before the word lands, then bounce back
                    q = t - (h - .07)
                    if 0 <= q < .13:
                        goal[IDX["nod"]] += 11
                        goal[IDX["bob"]] -= .012
                        goal[IDX["hrz"]] -= .055
                        goal[IDX["hlz"]] -= .055
                        goal[IDX["f_brow"]] += .35
                if jolt and 0 <= t - jolt_at < .09:
                    goal[IDX["squash"]] += jolt
                    goal[IDX["bob"]] += .035 if jolt < 0 else 0
            for _ in range(2):
                acc = w * w * (goal - x) - 2 * DAMP * w * vel
                vel += acc * dt / 2
                x = x + vel * dt / 2
            out[i] = x
        self.table = out

    def at(self, t: float) -> tuple[dict, dict]:
        """(body pose, face) at t seconds into the scene."""
        m, ph = self.m, self.phase
        q = max(0.0, min(t * self.RATE, len(self.table) - 1.001))
        i = int(q)
        x = self.table[i] * (1 - (q - i)) + self.table[i + 1] * (q - i)
        v = {k: float(x[j]) for k, j in IDX.items()}
        # always alive: breathing, weight shifting, small looks
        energy = {"sleeping": .4, "deadpan": .35, "panicking": 1.7, "laughing": 1.5, "shocked": 1.2, "happy": 1.2}.get(m.mood, 1.0)
        v["sway"] += .9 * energy * math.sin(t * 1.35 + ph[0])
        v["twist"] += 1.1 * energy * math.sin(t * .9 + ph[1])
        v["turn"] += 1.8 * energy * math.sin(t * .8 + ph[2])
        v["nod"] += .9 * math.sin(t * 1.7 + ph[3])
        breath = math.sin(t * (5.5 if m.mood in ("panicking", "shocked") else 2.1) + ph[4])
        v["hrz"] += .004 * breath
        v["hlz"] += .004 * breath
        act = self._action(t)
        if m.mood == "laughing" or (m.mood == "crying" and not m.speaks):
            b = math.sin(t * (19 if m.mood == "laughing" else 11))
            v["bob"] += .009 * b
            v["nod"] += 2.2 * b
        if m.mood == "panicking" or act in ("head", "cheeks", "throw"):
            v["turn"] += 2.4 * math.sin(t * 21 + ph[5])
            v["hrx"] += .007 * math.sin(t * 29)
            v["hlx"] += .007 * math.sin(t * 27 + 1)
        if act == "type":  # in bursts, never like a machine
            busy, beat = min(1.0, max(0.0, 1.2 + 1.7 * math.sin(t * 3.7 + ph[1]))), t * 25 + 2.4 * math.sin(t * 3.1 + ph[2])
            v["hrz"] += .020 * busy * max(0, math.sin(beat + ph[0]))
            v["hlz"] += .020 * busy * max(0, math.sin(beat * .83 + ph[0] + 2.6))
            v["hrx"] += .025 * math.sin(t * 5.3)
            v["hlx"] += .025 * math.sin(t * 4.7 + 1)
        if act == "wave":
            v["hrx"] += .055 * math.sin(t * 13)
            v["hrdx"] += .55 * math.sin(t * 13)
        if act == "cheer":
            v["bob"] += .045 * abs(math.sin(t * 8.5))
        if act == "scratch":
            v["hrz"] += .012 * math.sin(t * 26)
        if act in ("nod", "yes"):
            v["nod"] += 9 * math.sin(t * 13)
        if act in ("shake", "no"):
            v["turn"] += 15 * math.sin(t * 12)
        if m.who == "bot":
            v["bob"] += .014 * math.sin(t * 2.6 + ph[1])
        for at, side, big in self.landings:  # something came down next to them: a hop, and a look at it
            h = t - at
            if 0 <= h < .26:
                v["bob"] += min(.085, .10 * big) * math.sin(math.pi * h / .26)
            if .04 < h < .85 and m.mood != "sleeping":
                w = min(1.0, (h - .04) / .12, (.85 - h) / .22)
                way = max(-1.0, min(1.0, side * 2.2))
                v["turn"] += 13 * way * w
                v["nod"] += 7 * w
                v["f_gx"] += (way - v["f_gx"]) * w
                v["f_gz"] += (-.75 - v["f_gz"]) * w
        pose = {k: v[k] for k in CH}
        for k in VEC:
            pose[k] = tuple(v[k + a] for a in "xyz")
        for k in ("hrd", "hld"):
            if sum(c * c for c in pose[k]) < .02:
                pose[k] = None
        pose["breath"] = breath
        face = {k: v[f"f_{k}"] for k in FACE}
        # eyes jump instead of gliding
        sac = np.random.default_rng(int(t / .9) + m.seed * 31 + self.take.index * 7)
        face["gx"] += float(sac.uniform(-.22, .22))
        face["gz"] += float(sac.uniform(-.15, .15))
        blink = 0.0
        for b in self.blinks:
            u = (t - b) / .15
            if 0 <= u <= 1:
                blink = max(blink, math.sin(math.pi * min(1, u * 1.15)) if u < .87 else 0)
        face["blink"] = blink * (1 - min(1, max(0, face["arc"])))
        face["drip"] = {"crying": "tears", "sweating": "sweat", "panicking": "sweat"}.get(m.mood, "") if t > (.15 if m.speaks else getattr(self, "react", 0) + .2) else ""
        return pose, face

    def _action(self, t: float) -> str:
        parts = self.m.action.split("+") if self.m.action else []
        if not parts:
            return ""
        i = sum(1 for e in self.events[2:-1] if e[0] <= t) if self.m.speaks else 0
        return parts[min(i, len(parts) - 1)]


# ----- the mouth -----
# Every sound of speech: how far the mouth opens, and its shape from round (-1) to wide (1).
SOUNDS = {**dict.fromkeys(("AA", "AO", "AW"), (1.0, -.2)), **dict.fromkeys(("AE", "AY"), (1.0, .4)), "AH": (.75, 0), **dict.fromkeys(("EH", "EY"), (.7, .7)), **dict.fromkeys(("IH", "IY", "Y"), (.42, 1.0)),
          **dict.fromkeys(("OW", "OY"), (.65, -1.0)), **dict.fromkeys(("UH", "UW", "W"), (.45, -1.0)), **dict.fromkeys(("ER", "R"), (.42, -.6)), **dict.fromkeys(("M", "B", "P"), (0, 0)),
          **dict.fromkeys(("F", "V"), (.16, .1)), **dict.fromkeys(("S", "Z", "T", "D", "N", "L", "TH", "DH"), (.30, .4)), **dict.fromkeys(("SH", "ZH", "CH", "JH"), (.34, -.5)), **dict.fromkeys(("K", "G", "NG", "HH"), (.42, .1))}
ROUND, WIDE, SHUT = set("ouw"), set("eiyszc"), set("mbp")


def _shape(words: list, t: float) -> tuple[float, float] | None:
    for w in words:
        if w["s"] - .02 <= t < w["e"] + .02:
            for s, a, b in w.get("p") or []:
                if a <= t < b:
                    return SOUNDS.get(s, (.5, 0))
            letters = re.sub(r"[^a-z]", "", w["w"].lower()) or "a"
            c = letters[int(min(.999, max(0, (t - w["s"]) / max(.05, w["e"] - w["s"]))) * len(letters))]
            return .10 if c in SHUT else .42 if c in "fvsztdnlr" else 1.0, -1.0 if c in ROUND else .8 if c in WIDE else 0.0
    return None


def mouth(words: list, t: float, loud: float) -> tuple[float, float]:
    """(how far open, round -1 .. 1 wide) from the sound being said and how loud the voice is right now."""
    if words and t > words[-1]["e"] + .04:  # the line is over: a breath or an echo doesn't move the lips
        return 0.0, 0.0
    got = [q for q in (_shape(words, t + d) for d in (-.02, .015, .05)) if q]  # lips move a touch before the sound
    if not got:
        return min(.4, loud * .5), 0.0
    size, shape = (sum(q[i] for q in got) / len(got) for i in (0, 1))
    return max(.0, min(1.0, size * (.35 + .75 * loud))), shape


# ----- shots -----


def is_machine(scene: dict) -> bool:
    return scene["visual"].get("layout") == "cutaway"


def plan_shots(takes: list[Take], scenes: list[dict]) -> list[Shot]:
    """Cuts: about every two seconds, never the same framing twice in a row, and a reaction close-up on the big moments."""
    shots: list[Shot] = []
    both = [t.index for t, s in zip(takes, scenes) if is_machine(s)]
    for take, sc in zip(takes, scenes):
        v = sc["visual"]
        if is_machine(sc):
            ends = take.index in (min(both), max(both))
            m = machines.Machine(v)
            booms = [(at, min(.45, 1.3 * f.size)) for f in m.flashes if f.size >= .16 for at in f.times(take.start, take.end)]
            for view in machines.views(m, {**sc, "index": take.index}, lambda n, on=None: _cut_times(take, n, on), ends):  # noqa: B023
                shots.append(Shot(view.start, view.end, "machine", "", take.index, (1.0, 1.0), 1.0 if v.get("camera") == "shake" and view.start == take.start else 0.0,
                                  v.get("camera") == "whip" and view.start == take.start, view=view, bumps=tuple(b for b in booms if view.start <= b[0] < view.end)))
            continue
        d, who = take.end - take.start, [m.who for m in take.members]
        lead = take.speaker if take.speaker in who else (who[0] if who else "")
        other = next((w for w in who if w != lead), "")
        falling = sorted(min(q[5] for q in p.spots) - take.start for p in take.props if p.landed > take.start)
        plan = []
        for s in v.get("shots") or []:
            size, _, on = s.strip().partition(" ")
            if size in SIZES:
                plan.append((size, on.strip() or lead))
        if not plan:
            cam, feels = v.get("camera", "push_in"), {m.who: m.mood in ("shocked", "panicking", "crying", "laughing", "angry") for m in take.members}
            together = "over" if sum(s.kind in ("two", "over") for s in shots) % 2 else "two"  # everyone from the front, next time from the side
            if cam in ("low_angle", "closeup", "shake"):
                first = "low" if cam == "low_angle" else "closeup"
            elif len(who) > 1 and not any(s.kind in ("two", "over", "wide") for s in shots if s.scene >= take.index - 2):
                first = together
            else:  # one face at a time: from the waist up, and closer when it matters or when they've just been in the picture like that
                first = "closeup" if not take.words or feels.get(lead) or any((s.kind, s.on) == ("medium", lead) for s in shots[-4:]) else "medium"
            if shots and (shots[-1].kind, shots[-1].on) == (first, lead):
                first = "medium" if first != "medium" else "closeup"
            plan = [(first, lead)]
            if d > 2.5:
                strong = next((w for w in who if w != lead and feels[w]), "")
                plan.append(("closeup", strong) if strong else ("closeup", lead) if first != "closeup" else ("medium", other or lead))
            if d > 4.6:
                plan.append(("medium", lead))
            if len(falling) > 1:  # one thing after another: stay back and watch them all come down
                plan = [*([("medium", lead)] if falling[0] > 1.5 else []), ("two" if len(who) > 1 else "wide", lead)]
            elif take.fresh and (d > 1.3 or not who):  # something new in the room: everybody wants to see it
                plan = [*([("two" if len(who) > 1 else "medium", lead)] if who else []), ("insert", take.fresh)]
        on_word = {i: w["s"] - .06 for i, (size, on) in enumerate(plan) if i and size == "insert" and (w := said(on.partition("@")[0], take.words))}
        if falling:  # be there before it lands
            on_word |= {i: falling[0] - .45 for i, (size, _) in enumerate(plan) if i and size in ("two", "wide")}
        cuts = _cut_times(take, len(plan), on_word)
        for i, (size, on) in enumerate(plan):
            on, _, place = on.partition("@")
            hears = next((m for m in take.members if m.who == on and not m.speaks and m.turn is None), None) if take.words else None
            if hears and size in ("closeup", "medium", "low", "over"):  # we watch their face fall
                hears.turn = max(cuts[i] + .16, min(heard(take), cuts[i + 1] - .45))
            showing = next((thing(m.holds)[0] for m in take.members if m.who == on and m.holds and "show" in m.action.split("+")), "")
            if size == "closeup" and showing:  # in a face close-up the caption would cover the thing they're showing
                size, on = "insert", showing
            loud = v.get("camera") == "shake" and i == 0
            shot = Shot(take.start + cuts[i], take.start + cuts[i + 1], size, on, take.index,
                        zoom=(1.0, 1.05) if (take.index + i) % 3 else (1.045, 1.0), shake=1.0 if loud else 0.0, whip=v.get("camera") == "whip" and i == 0, place=place if place != take.setting else "",
                        titled=take.start < .01 and bool((v.get("headline") or "").strip()))
            shot.bumps = tuple((p.spots[0][5], min(1.0, p.size)) for p in take.props if p.size > .75 and shot.start <= p.spots[0][5] < shot.end) if not shot.place else ()
            held = any(thing(m.holds)[0] == on for m in take.members)
            if size == "insert" and not held:  # nobody moves in there, so the camera does
                shot.zoom = (1.0, 1.0 + min(.10, .055 * (shot.end - shot.start)))
                if any(q.startswith("lights off") for q in take.state) and shot.end - shot.start > .7:  # they go out while we watch
                    shots += _going_out(shot)
                    continue
            shots.append(shot)
    return shots


def _going_out(shot: Shot) -> list[Shot]:
    """The lights are on, flicker, and are gone."""
    long = shot.end - shot.start
    at = min(.55, .4 * long) if long < 1.05 else min(.50, .36 * long)
    steps = [at] if long < 1.05 else [at, at + .05, at + .12, at + .16, at + .25]  # on until, off until, on until...
    out, a = [], 0.0
    for k, b in enumerate([*steps, long]):
        z = [shot.zoom[0] + (shot.zoom[1] - shot.zoom[0]) * q / long for q in (a, b)]
        out.append(replace(shot, start=shot.start + a, end=shot.start + b if b < long else shot.end, zoom=tuple(z), lit=k % 2 == 0, **({} if k == 0 else {"whip": False, "shake": 0.0})))
        a = b
    return out


def _cut_times(take: Take, n: int, on: dict | None = None) -> list[float]:
    """Cut right before a word, as evenly as the line allows. on: {shot: when it should start}, for a cut on one exact word."""
    d = take.end - take.start
    if n == 1:
        return [0.0, d]
    starts = [w["s"] - .05 for w in take.words[1:]] + ([take.words[-1]["e"] + .06] if take.words else [])
    out = [0.0]
    for i in range(1, n):
        want = (on or {}).get(i) or (d * i / n if n > 2 else d * .56)
        ok = [s for s in starts if s > out[-1] + .55 and s < d - .5 * (n - i)]
        out.append(min(ok, key=lambda s: abs(s - want)) if ok else max(out[-1] + .4, want))
    return out + [d]


def place_cast(cast: list[str], marks: dict) -> list[tuple]:
    """Where everyone stands: (x, y, yaw, at the desk?). The cast is listed from left to right."""
    names = []
    if "desk" in marks:  # the one who works there sits behind the desk
        worker = next((c for c in cast if c in ("guy", "boss")), cast[0] if cast else "")
        side = 0
        for c in cast:
            if c == worker:
                names.append("desk")
            else:
                names.append(("right", "left")[side % 2])
                side += 1
    elif len(cast) == 1:
        names = ["centre"]
    elif len(cast) == 2:
        names = ["left", "right"]
    else:
        names = ["far left", "middle", "far right"]
    return [(*marks[n], n == "desk") for n in names]


def make_takes(scenes: list[dict], things: dict | None = None, world=()) -> list[Take]:
    """scenes: [{start, end, speaker, words, visual}]; things: {name: {size}} that the script built itself."""
    takes, last = [], {}
    for i, sc in enumerate(scenes):
        v = sc["visual"]
        cast = [] if is_machine(sc) else list(v.get("cast") or [])[:3]
        spots = place_cast(cast, MARKS.get(v.get("setting3d"), MARKS["office"]))
        take = Take(i, sc["start"], sc["end"], "workshop" if is_machine(sc) else v.get("setting3d", "office"), sc["words"], speaker=sc.get("speaker", ""), state=list(v.get("state") or []))

        def pick(key, k, default=""):
            seq = v.get(key) or []
            return seq[k] if k < len(seq) and seq[k] else default

        for k, c in enumerate(cast):
            mood = pick("moods", k, "neutral")
            x, y, yaw, desk = spots[k]
            others = [(spots[j][0] - x, spots[j][1] - y) for j in range(len(cast)) if j != k]
            if others and take.speaker in cast and cast[k] != take.speaker:
                j = cast.index(take.speaker)
                others = [(spots[j][0] - x, spots[j][1] - y)]
            look = None if not others else max(-80.0, min(80.0, math.degrees(math.atan2(others[0][0], max(.25, abs(others[0][1]) + .25)))))
            does, has = pick("actions", k), pick("holds", k)
            if thing(has)[0] in ONE_HAND and f"insert {thing(has)[0]}" in (v.get("shots") or []):  # a close look at it: then they hold it up
                does = "show"
            take.members.append(Member(c, mood, last.get(c, "neutral" if i == 0 else mood), c == take.speaker, does, has, pick("signs", k),
                                       (x, y, yaw), desk, look, seed=sum(map(ord, c)) % 7 + k))
            last[c] = mood
        takes.append(take)
    around = arrange([t.setting for t in takes], [len(t.members) for t in takes], [t.start for t in takes], [[] if is_machine(sc) else sc["visual"].get("props") or [] for sc in scenes],
                     {k: v["size"] for k, v in (things or {}).items()}, "christmas" in world, [t.words for t in takes])
    for take, (props, fresh) in zip(takes, around):
        take.props, take.fresh = props, fresh
    return takes


def stretches(scenes: list[dict], fps: int, k: int = 1, n: int = 1) -> list[tuple[int, int]]:
    """Part k of n: ranges of frame numbers. Scenes that aren't 3D leave gaps between them."""
    runs: list[list[int]] = []
    for sc in scenes:
        a, b = round(sc["start"] * fps), round(sc["end"] * fps)
        if runs and runs[-1][1] == a:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    total = sum(b - a for a, b in runs)
    # parts start on an even frame, so no in-between picture is drawn twice
    first, last, at, out = total * (k - 1) // n // 2 * 2, total if k == n else total * k // n // 2 * 2, 0, []
    for a, b in runs:
        x, y = max(a, a + first - at), min(b, a + last - at)
        if y > x:
            out.append((x, y))
        at += b - a
    return out
