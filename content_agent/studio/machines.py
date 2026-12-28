"""How the machines in "how it works" videos stand, move and are filmed, in plain numbers (no Blender in here). The camera
uses it for the picture and the director for the labels, so a label's line always ends right on its part.

Scripts say x = right, y = up, z = towards us. In here it's x = right, y = away from us, z = up, as in Blender, and every
machine is scaled to the same size: about 2 metres across, with its middle at 0, 0, 0.
"""
from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

AXES = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # the script's directions -> ours
FACING = ("gear", "fan", "torus")  # their axis points at us; the other shapes stand upright
W, H = 1080, 1920
MIDDLE = .42  # how far down the picture the machine's middle is: under the title, above the captions


def _turn(rot) -> np.ndarray:
    a, b, c = (math.radians(q) for q in ([*rot, 0, 0, 0])[:3])
    x = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return AXES @ x @ y @ z @ AXES.T


def curve(points, n: int = 160) -> np.ndarray:
    """A smooth line through the points, as n points at equal distances."""
    p = np.array(points, float)
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]
    p = p[keep]
    if len(p) < 2:
        return np.repeat(p[:1], n, axis=0)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        t = np.cumsum([0, *[max(1e-4, np.linalg.norm(v - u)) ** .5 for u, v in ((a, b), (b, c), (c, d))]])
        for q in np.linspace(t[1], t[2], 40, endpoint=False):
            def mix(u, v, i, j):
                return u * (t[j] - q) / (t[j] - t[i]) + v * (q - t[i]) / (t[j] - t[i])
            a1, a2, a3 = mix(a, b, 0, 1), mix(b, c, 1, 2), mix(c, d, 2, 3)
            out.append(mix(mix(a1, a2, 0, 2), mix(a2, a3, 1, 3), 1, 2))
    out = np.array([*out, p[-2]])
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))]
    want = np.linspace(0, far[-1], n)
    return np.stack([np.interp(want, far, out[:, k]) for k in range(3)], 1)


@dataclass
class Piece:
    shape: str
    size: list
    at: np.ndarray
    turn: np.ndarray
    half: np.ndarray  # half its size along its own axes
    color: str
    solid: bool
    label: str
    spin: float
    move: np.ndarray
    speed: float
    line: np.ndarray | None = None  # pipes: the way they go

    def where(self, t: float) -> np.ndarray:
        return self.at + self.move * math.sin(t * self.speed * 2 * math.pi)

    def corners(self) -> np.ndarray:
        if self.line is not None:
            return np.vstack([self.line + self.half, self.line - self.half])
        c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * self.half
        return np.vstack([(c @ self.turn.T) + self.at + s * self.move for s in (-1, 1)])


@dataclass
class Stream:
    line: np.ndarray
    color: str
    label: str
    speed: float
    long: float = 0.0

    def dots(self, t: float):
        """[(where, direction, size 0-1)] of the glowing drops at time t."""
        n = max(4, min(26, round(self.long / .29)))
        out = []
        for k in range(n):
            u = (t * min(self.speed, 1.1 / max(.4, self.long)) + k / n) % 1
            i = u * (len(self.line) - 1)
            a, b = self.line[int(i)], self.line[min(len(self.line) - 1, int(i) + 1)]
            out.append((a + (b - a) * (i % 1), b - a, min(1.0, min(u, 1 - u) * 9)))
        return out


@dataclass
class Flash:
    """A flow with only one point: a spark or a burst of fire. It goes off when parts with the same speed reach the end of
    their `move`, so a piston at the top gets its explosion."""
    at: np.ndarray
    color: str
    label: str
    speed: float
    size: float

    def since(self, t: float) -> float:
        """Seconds since it last went off."""
        return ((t * self.speed - .25) % 1) / self.speed

    def glow(self, t: float) -> float:
        """How bright it is, 0-1: there at once, gone in half a second."""
        s = self.since(t)
        return min(1.0, .35 + s / .05) * math.exp(-max(0.0, s - .06) / .13)

    def times(self, start: float, end: float) -> list[float]:
        """When it goes off between two moments."""
        first = math.ceil(start * self.speed - .25)
        return [(k + .25) / self.speed for k in range(first, first + 60) if (k + .25) / self.speed < end]


def _piece(p: dict) -> Piece:
    s = [abs(float(q)) for q in p.get("size") or []]
    shape = p.get("shape", "box")

    def g(k, other):
        return s[k] if k < len(s) and s[k] else other

    r = g(0, 1.0 if shape == "box" else .5)
    line = None
    if shape == "box":
        half = (r / 2, g(2, r) / 2, g(1, r) / 2)
    elif shape == "sphere":
        half = (r, r, r)
    elif shape == "torus":
        half = (r + g(1, .12), g(1, .12), r + g(1, .12))
    elif shape in ("gear", "fan"):
        half = (r, g(1, .25) / 2, r)
    elif shape == "pipe":
        r = g(0, .15)
        half = (r, r, r)
        pts = [AXES @ (np.array(q, float)[:3] + np.array(p.get("pos") or [0, 0, 0], float)) for q in p.get("points") or [] if len(q) >= 3]
        line = curve(pts if len(pts) > 1 else [AXES @ np.array(p.get("pos") or [0, 0, 0], float) + np.array([0, 0, z]) for z in (-.5, .5)], 80)
    else:  # cylinder, cone, coil
        half = (r, r, g(1, 1.0) / 2)
    move = list(p.get("move") or [])
    return Piece(shape, s, line.mean(0) if line is not None else AXES @ np.array(p.get("pos") or [0, 0, 0], float), _turn(p.get("rot") or []), np.array(half, float),
                 p.get("color") or "#8fb7ff", bool(p.get("solid")), (p.get("label") or "").strip(), float(p.get("spin") or 0),
                 AXES @ np.array(move, float) if len(move) == 3 else np.zeros(3), float(p.get("speed") or 1.5), line)


class Machine:
    def __init__(self, visual: dict):
        self.parts = [_piece(p) for p in (visual.get("parts") or [])[:40]]
        self.flows = [Stream(curve([AXES @ np.array(q, float)[:3] for q in f["points"] if len(q) >= 3]), f.get("color") or "#ffb020", (f.get("label") or "").strip(), float(f.get("speed") or .5))
                      for f in (visual.get("flows") or [])[:5] if sum(len(q) >= 3 for q in f.get("points") or []) > 1]
        self.flashes = [Flash(AXES @ np.array(f["points"][0], float)[:3], f.get("color") or "#ffb020", (f.get("label") or "").strip(), min(3.0, max(.2, float(f.get("speed") or .5))), min(1.5, max(.05, float(f.get("size") or .3))))
                        for f in (visual.get("flows") or [])[:5] if len(f.get("points") or []) == 1 and len(f["points"][0]) >= 3]
        # sized by its parts alone: flows change from scene to scene, and may come from outside the picture
        body = np.vstack([p.corners() for p in self.parts] or [f.line for f in self.flows] or [np.zeros((1, 3))])
        lo, hi = body.min(0), body.max(0)
        x, y, z = (hi - lo) / 2
        self.k, self.mid = 1 / max(.2, .95 * x + .45 * y, 1.02 * z), (lo + hi) / 2
        self.high = z * self.k  # half its height
        self.room = min(1.0, max(.84, (.95 * x + .45 * y) * self.k, .86 * self.high))  # a tall, narrow one can fill more of the picture
        for p in self.parts:
            p.at, p.half, p.move = (p.at - self.mid) * self.k, p.half * self.k, p.move * self.k
            p.size = [q * self.k if i < 2 or p.shape == "box" else q for i, q in enumerate(p.size)]
            if p.line is not None:
                p.line = (p.line - self.mid) * self.k
        for f in self.flows:
            f.line = (f.line - self.mid) * self.k
            f.long = float(np.linalg.norm(np.diff(f.line, axis=0), axis=1).sum())
        for f in self.flashes:
            f.at, f.size = (f.at - self.mid) * self.k, f.size * self.k
        self.floor = float((body.min(0)[2] - self.mid[2]) * self.k)

    def named(self) -> list:
        return [q for q in [*self.parts, *self.flows, *self.flashes] if q.label]

    def spot(self, q, t: float, side: int = 1) -> np.ndarray:
        """The point of a part (or flow) that its label points at."""
        if isinstance(q, Stream):  # the end that's farthest out, but still in the picture
            line = q.line[np.abs(q.line[:, 0]) < .86]
            return max(line if len(line) else q.line, key=lambda p: abs(p[0]) + .5 * abs(p[2]))
        if isinstance(q, Flash):
            return q.at
        if q.line is not None:
            return q.line[len(q.line) // 2]
        if q.solid or q.spin:
            return q.where(t) + np.array([0, -abs(q.turn @ q.half)[1] * .9, 0])
        far = np.abs(q.turn) @ q.half  # a housing is open at the front: point at its wall
        return q.where(t) + np.array([side * far[0] * .95, 0, far[2] * .45])


# ----- the camera -----
@dataclass
class View:
    start: float
    end: float
    around: tuple = (0.0, 0.0)  # degrees around the machine, from and to
    up: tuple = (12.0, 9.0)  # degrees above it
    wide: tuple = (2.3, 2.2)  # metres that fit across the picture
    aim: tuple = field(default_factory=lambda: (np.zeros(3), np.zeros(3)))
    whip: bool = False
    lens: float = 62
    soft: bool = False  # it goes in quickly and comes to rest, instead of drifting evenly
    line: float = MIDDLE  # how far down the picture its aim is
    about: str = ""  # the name of the part it goes in on

    def camera(self, t: float):
        """(where it is, what it looks at, lens) at t seconds into the video."""
        u = min(1.0, max(0.0, (t - self.start) / max(.05, self.end - self.start)))
        if self.soft:
            u = 1 - (1 - u) ** 1.7
        mix = lambda p: p[0] + (p[1] - p[0]) * u  # noqa: E731
        a = mix(self.around)
        if self.whip:
            a += math.copysign(40, self.around[0]) * max(0.0, 1 - (t - self.start) / .32) ** 3
        high = mix(self.wide) * H / W
        target = mix(self.aim) - np.array([0, 0, (.5 - self.line) * high])
        far, a, e = high / 2 * self.lens / 18, math.radians(a), math.radians(mix(self.up))
        return target + far * np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]), target, self.lens

    def seen(self, p, t: float) -> tuple[float, float]:
        """Where a point ends up in the 1080x1920 picture."""
        pos, target, lens = self.camera(t)
        f = target - pos
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1])
        r /= np.linalg.norm(r)
        v = np.asarray(p) - pos
        k = H / 2 * lens / 18 / max(.05, float(v @ f))
        return W / 2 + float(v @ r) * k, H / 2 - float(v @ np.cross(r, f)) * k


def views(m: Machine, scene: dict, cuts, whole: bool = True) -> list[View]:
    """The shots of a scene. whole: it starts with all of the machine, like the first and the last scene of a video. The others go in
    on the part that's talked about, every time from the other side, and cut to a second part on its word, so no two shots in a row
    look the same. cuts(n, on) says when to cut."""
    v, i, d = scene["visual"], scene["index"], scene["end"] - scene["start"]
    cam, side = v.get("camera", "push_in"), 1 if i % 2 else -1
    said = [t for t, _ in _times(m, scene, only_said=True)]
    other = next((t for t in said[1:] if .9 <= t <= d - .65), None)  # a second part
    n = 3 if d >= 6.6 else 2 if d >= 3.3 or other else 1
    first = "close" if cam == "closeup" else "whole" if whole or not said or cam == "whip" else "near"
    if first == "near" and n > 1 and not other and said[0] > .9:  # all of it, until the word that names the part
        first, other = "whole", said[0]
    second = "whole" if first == "close" or first == "near" and not other else "close" if first == "near" or whole else "near"
    at = [scene["start"] + c for c in cuts(n, {1: other} if other else None)]
    title = bool(v.get("headline"))
    zero, out = np.zeros(3), []
    for k in range(n):
        a, b, kind = at[k], at[k + 1], (first, second, first)[k]
        if kind == "whole":
            turn = {"orbit": (-38, 30), "whip": (-20, 0), "low_angle": (-24, -4)}.get(cam, (-30, -8))
            up = {"low_angle": (-1, 3), "orbit": (15, 10)}.get(cam, (14, 10))
            wide = {"push_in": (2.42, 2.12), "low_angle": (2.35, 2.2)}.get(cam, (2.3, 2.2))
            wide = tuple(q * m.room for q in wide)
            if title and k == 0:  # room for the title above it
                wide = (max(wide[0] * 1.06, 2.75 * m.high),) * 2
            out.append(View(a, b, (side * turn[0], side * turn[1]), up, (wide[0], wide[1] * (.97 if title and k == 0 else 1)), (zero, zero), cam == "whip" and k == 0,
                            line=MIDDLE + .022 * (title and k == 0)))
            continue
        q = _about(m, scene, a, b)
        mid = q.line[len(q.line) // 2] if isinstance(q, Stream) else q.at if isinstance(q, Flash) else q.where(0)
        name = q.label
        big = 1.4 if isinstance(q, (Stream, Flash)) else max(1.15, min(1.75, 3.2 * float((np.abs(q.turn) @ q.half)[[0, 2]].max())))
        if kind == "close":
            out.append(View(a, b, (-side * 30, -side * 14), (11, 8), (big * 1.06, big * .94), (mid * .85, mid * .95), about=name))
        else:  # most of the machine at first, so it's clear where the part is, and then right up to it
            turn = (-46, 12) if cam == "orbit" else (-36, -10)
            out.append(View(a, b, (side * turn[0], side * turn[1]), (-2, 4) if cam == "low_angle" else (15, 8), (min(2.1, big * 1.55), big * 1.02), (mid * .5, mid * .94), soft=True, about=name))
    return out


def _about(m: Machine, scene: dict, a: float, b: float):
    """The part that's talked about between a and b; else where it flashes; else whatever moves; else the flow."""
    said = [(t, q) for t, q in _times(m, scene, only_said=True) if a - .3 <= scene["start"] + t < b]
    if said:
        return said[0][1]
    if m.flashes:
        return m.flashes[0]
    moving = [p for p in m.parts if p.spin or p.move.any()]
    return moving[0] if moving else m.flows[0] if m.flows else max(m.parts, key=lambda p: p.solid) if m.parts else Stream(np.zeros((9, 3)), "", "", .5)


# ----- labels -----
def root(w: str) -> str:
    """A word as we compare it: small letters, no plural s."""
    w = re.sub(r"[^a-z0-9]", "", w.lower())
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def names(label: str, words) -> list[int]:
    """Which of these words name the part (their positions)."""
    keys = {root(w) for w in label.split()} - {"", "the", "and", "in", "out", "of", "to", "a", "main", "big", "small"}
    return [i for i, w in enumerate(words) if root(w) in keys]


def mentioned(labels, words) -> dict[str, list[int]]:
    """{label: positions of the words that name it}. A word that two parts share belongs to the one that's said most fully right
    there: "cold air" is no "Cold coil"."""
    hits = {q: names(q, words) for q in labels if q}
    keys = {q: {root(w) for w in q.split()} for q in hits}
    out: dict[str, list[int]] = {q: [] for q in hits}
    for i in sorted({i for h in hits.values() for i in h}):
        near = {root(w) for w in words[max(0, i - 2):i + 3]}
        score = {q: len(keys[q] & near) for q, h in hits.items() if i in h}
        best = max(score.values())
        out[next(q for q, n in score.items() if n == best)].append(i)
    return out


def _times(m: Machine, scene: dict, only_said: bool = False) -> list[tuple[float, object]]:
    """When each label comes up (seconds into the scene): on the word that names it, or one after the other."""
    d, words, out, rest = scene["end"] - scene["start"], scene["words"], [], []
    found = mentioned([q.label for q in m.named()], [w["w"] for w in words])
    for q in m.named():
        hit = found[q.label]
        if hit:
            out.append((max(.05, words[hit[0]]["s"] - .05), q))
        else:
            rest.append(q)
    if not only_said:
        out += [(.35 + k * min(1.0, max(.3, (d - 1.6) / max(1, len(rest)))), q) for k, q in enumerate(rest)]
    out.sort(key=lambda x: x[0])
    for k in range(1, len(out)):
        out[k] = (max(out[k][0], out[k - 1][0] + .4), out[k][1])
    return [x for x in out if x[0] < d - .5]


@lru_cache(maxsize=2)
def _widths(font: str) -> tuple[dict, float]:
    """How wide each letter of a font is, compared with the size it's asked for."""
    b = Path(font).read_bytes()
    tab = {b[12 + 16 * i:16 + 16 * i].decode(): struct.unpack(">I", b[20 + 16 * i:24 + 16 * i])[0] for i in range(struct.unpack(">H", b[4:6])[0])}
    many = struct.unpack(">H", b[tab["hhea"] + 34:tab["hhea"] + 36])[0]
    up, down = struct.unpack(">HH", b[tab["OS/2"] + 74:tab["OS/2"] + 78])
    wide = lambda g: struct.unpack(">H", b[tab["hmtx"] + 4 * min(g, many - 1):][:2])[0]  # noqa: E731
    out, c = {}, tab["cmap"]
    for i in range(struct.unpack(">H", b[c + 2:c + 4])[0]):
        q = c + struct.unpack(">I", b[c + 8 + 8 * i:c + 12 + 8 * i])[0]
        if struct.unpack(">H", b[q:q + 2])[0] != 4:
            continue
        n = struct.unpack(">H", b[q + 6:q + 8])[0] // 2
        row = lambda k: struct.unpack(f">{n}H", b[q + 14 + 2 * k * n + (2 if k else 0):][:2 * n])  # noqa: E731
        for j, (last, first, delta, off) in enumerate(zip(row(0), row(1), row(2), row(3))):
            for ch in range(first, min(last, 0x2100) + 1):
                if off:
                    p = q + 16 + 6 * n + 2 * j + off + 2 * (ch - first)
                    g = struct.unpack(">H", b[p:p + 2])[0]
                    g = (g + delta) % 65536 if g else 0
                else:
                    g = (ch + delta) % 65536
                out[chr(ch)] = wide(g)
    return out, up + down


def text_width(text: str, size: float, font: Path) -> float:
    w, em = _widths(str(font))
    return sum(w.get(c, w.get("n", 500)) for c in text) * size / em


def labels(m: Machine, scene: dict, shots: list[View], font: Path, size: int = 50, top: int = 330) -> list[dict]:
    """[{text, start, end, x, y, w, h, line: [(time, x, y)]}]: a pill beside each part, and where its line ends, over time."""
    out, times = [], _times(m, scene)
    for k, (t, q) in enumerate(times):
        a, end = scene["start"] + t, scene["end"]
        if k + 2 < len(times):  # two or three at a time: more is a mess on a phone
            end = min(end, max(a + 1.6, scene["start"] + times[k + 2][0]))
        for v in shots:
            s, e = max(a, v.start), min(end, v.end)
            if e - s < .3 or v.about and v.about != q.label and a < v.start - .05:  # the camera has moved on to another part
                continue
            w, h, mid, far = text_width(q.label, size, font) + 52, size + 30, (s + e) / 2, 90.0
            spot = m.spot
            if getattr(q, "line", None) is not None:  # a pipe or what flows in it: as far out as we can see it all the time
                inside = [p for p in q.line[::3] if all(70 < x < W - 70 and 300 < y < 1150 for x, y in (v.seen(p, t) for t in (s, mid, e)))]
                taken = [min(b["line"], key=lambda q: abs(q[0] - mid))[1:] for b in out if b["end"] > s and b["start"] < e]  # not where another label points already  # noqa: B023
                inside = [p for p in inside if all(math.dist(v.seen(p, mid), q) > 230 for q in taken)] or inside
                if inside:
                    end_of_it = max(inside, key=lambda p: abs(p[0]) + .5 * abs(p[2]))
                    spot = lambda *_: end_of_it  # noqa: E731, B023
            elif isinstance(q, Piece) and (q.solid or q.spin):  # beside the part, not on it
                far = max(far, (np.abs(q.turn) @ q.half)[0] * W / (v.wide[0] + v.wide[1]) * 2 + 40)
            side = 1 if v.seen(spot(q, mid), mid)[0] >= W / 2 else -1
            if isinstance(q, Piece) and not q.solid and not q.spin:  # a housing has two walls: the one with the most room
                side = -1 if sum(b["x"] > W / 2 for b in out if b["end"] > s) else 1
            x, y = v.seen(spot(q, mid, side), mid)
            if not (30 < x < W - 30 and 200 < y < 1260):
                continue
            bx = min(W - 44 - w / 2, max(44 + w / 2, x + side * (w / 2 + far)))
            by = min(1190.0, max(top + h / 2, y - 120))
            for _ in range(12):
                hit = next((b for b in out if b["end"] > s and b["start"] < e and abs(b["x"] - bx) < (b["w"] + w) / 2 + 12 and abs(b["y"] - by) < (b["h"] + h) / 2 + 14), None)
                if not hit:
                    break
                by = hit["y"] - (hit["h"] + h) / 2 - 16 if by <= hit["y"] and hit["y"] - h - 30 > top else hit["y"] + (hit["h"] + h) / 2 + 16
            n = max(2, math.ceil((e - s) * 30))
            out.append({"text": q.label, "start": s, "end": e, "x": bx, "y": by, "w": w, "h": h,
                        "line": [(s + (e - s) * i / n, *v.seen(spot(q, s + (e - s) * (i + .5) / n, side), s + (e - s) * (i + .5) / n)) for i in range(n)]})
    return out
