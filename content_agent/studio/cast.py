"""The cast: toy-like 3D people (and a robot) with faces that act. Runs inside Blender's Python.

Everyone faces -Y (towards the camera), stands on z=0 and is about 1.5 units tall. A figure is posed with
`Figure.pose(state)`: where the hands go (the arms bend by themselves), how the body and head tilt, and the face.
"""
from __future__ import annotations

import math

import numpy as np
from mathutils import Euler, Matrix, Vector

from .moods import MOODS, face_of  # noqa: F401
from .shapes import Patch, Soft, ball, block, clay, empty, material, ring, rod

LOOK = {
    "guy": dict(skin="#f6b382", hair="#4b2f1f", top="#2f74f0", trim="#ffffff", legs="#2c3350", shoes="#f4f4f6", brow="#38231a"),
    "boss": dict(skin="#f0ac80", hair="#eef0f4", top="#525b70", trim="#ffffff", legs="#3f4659", shoes="#22242c", brow="#d9dbe2", tie="#d8323c"),
    "customer": dict(skin="#cf9d7c", hair="#f0641c", top="#8d56ea", trim="#c9a9ff", legs="#3b3350", shoes="#f2c43d", brow="#a13c0c"),
    "mom": dict(skin="#f5b286", hair="#6d3b22", top="#f0668f", trim="#ffffff", legs="#3d4a73", shoes="#ffffff", brow="#4e2a18"),
    "kid": dict(skin="#f8bd8e", hair="#2b1c15", top="#ffc62e", trim="#ff7d2e", legs="#3a6fd0", shoes="#e84545", brow="#24160f"),
    "bot": dict(skin="#e9edf3", hair="#aeb7c4", top="#e9edf3", trim="#5b6675", legs="#8792a1", shoes="#5b6675", brow="#37e6ff"),
}
DARK, WHITE = "#17131a", "#ffffff"


class Face:
    """Eyes, brows and mouth laid on the head. Everything can move a little every frame."""

    def __init__(self, soft: Soft, parent, look: dict, screen=False, scale=1.0):
        self.s, self.screen = scale, screen
        ink = material("#37e6ff", "matte", glow=5.0) if screen else material(DARK, "matte", **{"Roughness": .45})
        lip = material("#37e6ff", "matte", glow=4.0) if screen else material("#5a1620", "matte")
        self.sclera = [Patch("sclera", soft, material(WHITE, "matte"), parent, 36, 5, disc=True) for _ in "lr"]
        self.eyes = [Patch("eye", soft, ink, parent, 40, 7, disc=True) for _ in "lr"]
        self.glint = [Patch("glint", soft, material(WHITE, "matte", glow=1.5), parent, 18, 3, disc=True) for _ in "lr"]
        self.brows = [Patch("brow", soft, ink if screen else material(look["brow"], "hair"), parent, 28, 4, disc=True) for _ in "lr"]
        self.mouth = Patch("mouth", soft, lip, parent, 34, 9)
        self.teeth = Patch("teeth", soft, material("#fffaf2", "plastic"), parent, 24, 4)
        self.tongue = Patch("tongue", soft, material("#e8646f", "skin"), parent, 24, 5)
        self.drops = [ball("drop", (.013, .008, .019), material("#58c4ff", "gloss"), parent) for _ in range(4)]
        self.soft = soft

    def set(self, f: dict, talk=0.0, shape=0.0, blink=0.0, t=0.0):
        """f: numbers named in FACE. talk: how far the mouth is open right now (0-1). shape: -1 round (o, u) to 1 wide (e, i)."""
        S = self.s
        for i, side in enumerate((-1, 1)):
            cx, cz = side * .098 * S, .018 * S
            d = self.eyes[i].uv
            wide = min(1.0, max(0.0, f["wide"]))
            up = max(0.0, f["open"] * (1 - blink))
            if wide > .05 and up < .4:  # big eyes shut in one go: no white left under the lid
                wide, up = 0.0, 0.0
            gx, gz = f["gx"] * .017 * S, f["gz"] * .015 * S
            # the dark part: a tall bean, or a small pupil when the eyes go wide
            w, h = (.036 * (1 - wide) + .021 * wide) * S, (.056 * (1 - wide) + .026 * wide) * S
            x, z = d[:, 0] * w, d[:, 1] * h
            lid = h * (2 * min(up, 1.1) - 1) + f["slant"] * h * .8 * side * d[:, 0]
            low = -h * (1 - 1.1 * f["low"]) + .35 * f["low"] * h * (1 - d[:, 0] ** 2)
            z = np.maximum(np.minimum(z, np.maximum(lid, low + .006 * S)), low)
            if wide > .5:  # pupils don't need lids, the white part has them
                z = d[:, 1] * h * min(1, up)
            arc = min(1.0, max(0.0, f["arc"]))
            if arc or up < .12:  # laughing (^ ^) or closed: a curved line
                hump = .034 * S * (1 if arc else -.35)
                line = hump * (1 - d[:, 0] ** 2) - hump * .4 + d[:, 1] * .0085 * S
                a = arc if arc else 1
                x, z = x * (1 - a) + d[:, 0] * .044 * S * a, z * (1 - a) + line * a
            self.eyes[i].lay(cx + x + gx * (1 + 1.2 * wide), cz + z + gz, lift=(.004 + .008 * wide) * S, dome=.006 * S * (1 - arc))
            self.sclera[i].show(wide > .05)
            if wide > .05:
                e = self.sclera[i].uv
                ww, hh = .058 * S * wide ** .3, .070 * S * wide ** .3
                top = hh * (2 * min(up, 1.05) - 1)
                self.sclera[i].lay(cx + e[:, 0] * ww, cz + np.minimum(e[:, 1] * hh, max(top, -hh + .008)), lift=.003 * S, dome=.006 * S)
            g = self.glint[i].uv
            on = up > .45 and arc < .3 and not self.screen
            self.glint[i].show(on)
            if on:
                k = 1 - .45 * wide
                self.glint[i].lay(cx + gx * (1 + 1.2 * wide) - .010 * S * k + g[:, 0] * .0095 * S * k,
                                  cz + gz + min(.024 * S * k, float(np.max(z)) - .014 * S) + g[:, 1] * .012 * S * k, lift=(.0125 + .008 * wide) * S)
            b = self.brows[i].uv
            bx = np.sign(b[:, 0]) * np.abs(b[:, 0]) ** .7 * .047 * S
            bz = np.sign(b[:, 1]) * np.abs(b[:, 1]) ** .7 * (.0115 if not self.screen else .007) * S * (1 - .25 * (b[:, 0] * side))
            bz = bz + f["curve"] * .016 * S * (1 - b[:, 0] ** 2)
            an = f["angle"] * side
            raise_ = f["brow"] + (f["lift"] * .8 if side > 0 else 0)
            by = cz + (.092 + .026 * raise_ + .016 * wide) * S - .010 * S * f["arc"]
            self.brows[i].lay(cx * 1.02 + bx * math.cos(an) - bz * math.sin(an), by + bx * math.sin(an) + bz * math.cos(an), lift=.007 * S, dome=.004 * S)
        # the mouth
        m = self.mouth.uv
        u, v = m[:, 0], m[:, 1]
        o = max(f["mo"], 0) if talk <= 0 else max(talk, .06)
        rnd = min(1, max(0, f["round"] * (1 if talk <= 0 else .35) + max(0, -shape) * .8))
        half = .062 * S * f["mw"] * (1 - .45 * rnd) * (1 + .18 * max(0, shape)) * (1 + .10 * o)
        cz, cx = -.090 * S, f["side"] * .020 * S
        smile = f["smile"] * (.75 if talk > 0 else 1)
        base = smile * .024 * S * (u ** 2 - .45) + f["side"] * .012 * S * u + f["wavy"] * .005 * S * np.sin(u * 9)
        cap = np.sqrt(np.clip(1 - np.abs(u) ** (2.2 + .8 * (1 - rnd)), 0, 1))
        line, hi, lo = .0052 * S, .020 * S * o * (1 + .7 * rnd), .064 * S * o * (1 + .15 * rnd)
        top, bot = base + cap * (line + hi * (1 - .75 * max(0, smile))), base - cap * (line + lo)
        self.mouth.lay(cx + u * half, cz + bot + (top - bot) * v, lift=.0045 * S)
        inside = o > .22 and not self.screen
        self.teeth.show(inside)
        self.tongue.show(inside and o > .3)
        if inside:
            at = lambda q, y: np.interp(q, u[:self._cols()], y[:self._cols()])
            q = self.teeth.uv[:, 0] * .80
            t2, b2 = at(q, top) - .003 * S, at(q, bot) + .003 * S
            th = np.minimum(.30 * (t2 - b2), .017 * S) * np.sqrt(np.clip(1 - np.abs(self.teeth.uv[:, 0]) ** 6, 0, 1))
            self.teeth.lay(cx + q * half, cz + t2 - th * (1 - self.teeth.uv[:, 1]), lift=.0062 * S)
            q = self.tongue.uv[:, 0] * .66
            t3, b3 = at(q, top), at(q, bot) + .003 * S
            bump = .46 * (t3 - b3) * np.sqrt(np.clip(1 - self.tongue.uv[:, 0] ** 2, 0, 1))
            self.tongue.lay(cx + q * half, cz + b3 + bump * self.tongue.uv[:, 1], lift=.0058 * S, dome=.003 * S)

    def _cols(self):
        return 34

    def drip(self, kind: str, t: float):
        """Sweat (temples) or tears (cheeks) that roll down; '' hides them."""
        for i, d in enumerate(self.drops):
            d.hide_render = d.hide_viewport = not kind
            if not kind:
                continue
            side, p = (-1 if i % 2 else 1), (t * (.55 if kind == "sweat" else .9) + i * .27) % 1.0
            if kind == "sweat":
                x, z = side * (.205 - .01 * i) * self.s, (.13 - .16 * p) * self.s
            else:
                x, z = side * (.118 + .012 * p) * self.s, (-.035 - .13 * p) * self.s
            y = -float(self.soft.front(x, z)) - .004
            d.location = (x, y, z)
            s = min(1, p * 5) * min(1, (1 - p) * 4)
            d.scale = (max(s, .01),) * 3


class Figure:
    """One character. Joints: root (feet) > hips > chest > neck/head, plus two arms that reach for a point."""

    def __init__(self, kind: str, name: str = "", look: dict | None = None):
        self.kind, L = kind, {**LOOK[kind], **(look or {})}
        self.look = L
        self.k = .80 if kind == "kid" else 1.0  # kids are smaller, with a relatively bigger head
        self.root = empty(name or kind)
        self.body = empty("body", self.root)
        self.legs_h = {"bot": .30, "kid": .34}.get(kind, .42)
        self.hips = empty("hips", self.body, (0, 0, self.legs_h))
        self.chest = empty("chest", self.hips, (0, 0, .04))
        self.torso = Soft(.225, .150, .265, 4.2, (.93, .98)) if kind != "bot" else Soft(.215, .170, .235, 3.6, (.80, 1.0))
        if kind == "kid":
            self.torso = Soft(.190, .135, .215, 4.0, (1.0, .92))
        c = self.torso.c
        skin, top = material(L["skin"], "plastic" if kind == "bot" else "skin"), material(L["top"], "plastic" if kind == "bot" else "cloth")
        self.torso.mesh("torso", top, self.chest, (0, 0, c))
        self.neck = empty("neck", self.chest, (0, 0, 2 * c - .012))
        hs = {"kid": 1.02}.get(kind, 1.0)
        self.skull = Soft(.262 * hs, .232 * hs, .250 * hs, 3.4, (.95, 1.0))
        if kind == "bot":
            self.skull = Soft(.285, .215, .225, 5.0)
        self.head = empty("head", self.neck, (0, 0, self.skull.c - .012))
        rod("neckbit", (0, 0, -.06), (0, 0, .05), .070, skin, self.neck)
        self._head(L, skin)
        self._body(L, skin, top)
        self._arms(L, skin, top)
        self._legs(L)
        self.held = {}

    # ----- parts -----
    def _head(self, L, skin):
        kind, h, s = self.kind, self.head, self.skull
        if kind == "bot":
            s.mesh("skull", skin, h)
            glass = Soft(.245, .215, .180, 5.0)
            glass.mesh("visor", material("#10151f", "gloss"), h, (0, -.012, -.004), keep=lambda x, y, z: y < -.05)
            self.visor = glass
            holder = empty("facebase", h, (0, -.012, -.004))
            self.face = Face(glass, holder, L, screen=True, scale=1.08)
            for sd in (-1, 1):
                rod("ear", (sd * .275, 0, 0), (sd * .325, 0, 0), .062, material(L["trim"], "plastic"), h)
            rod("stalk", (0, 0, .21), (0, 0, .33), .011, material(L["trim"], "metal"), h)
            self.bulb = ball("bulb", .034, material("#ff4d6a", "gloss", glow=2.5), h, (0, 0, .35))
            return
        s.mesh("skull", skin, h, div=26)
        self.face = Face(s, h, L, scale=1.0)
        ball("nose", (.023, .021, .020), skin, h, (0, -float(s.front(0, -.028)) - .006, -.028))
        for sd in (-1, 1):
            ball("ear", (.026, .040, .050), skin, h, (sd * (s.a + .008), .005, -.012))
        hair = material(L["hair"], "hair")
        cap = Soft(s.a + .020, s.b + .020, s.c + .020, s.n, s.taper)
        if kind == "guy":
            cap.mesh("cap", hair, h, (0, .004, .006), keep=lambda x, y, z: z > .118 + .5 * max(0, -y - .10) or (y > .02 and z > -.10 + .25 * (abs(x) < .16)))
            fr = [(-.19, -.19, .20, .070), (-.10, -.225, .225, .076), (.0, -.225, .232, .074), (.10, -.215, .222, .078), (.19, -.18, .20, .070),
                  (-.15, -.08, .262, .092), (.02, -.09, .285, .098), (.16, -.06, .262, .092), (-.08, .08, .275, .10), (.10, .10, .27, .10),
                  (-.23, -.05, .16, .060), (.23, -.05, .16, .060), (-.05, -.19, .275, .062), (.12, -.17, .272, .060)]
            clay("curls", fr, hair, h, voxel=.013, smooth=4)
            gl = material("#1b1a22", "gloss")
            y = -float(s.front(.10, .02)) - .020
            for sd in (-1, 1):
                ring("lens", .077, .0085, gl, h, (sd * .098, y, .016))
                rod("temple", (sd * .172, y + .004, .03), (sd * (s.a + .010), -.02, .02), .006, gl, h)
            rod("bridge", (-.024, y - .002, .03), (.024, y - .002, .03), .0065, gl, h)
        elif kind == "boss":
            clay("tufts", [(sd * .245, y, z, r) for sd in (-1, 1) for y, z, r in ((-.03, .03, .055), (.05, .0, .075), (.11, .03, .085), (.05, .07, .062))]
                 + [(x, .215, z, .070) for x in (-.16, -.05, .05, .16) for z in (-.02, .05)], hair, h, smooth=5)
            y = -float(s.front(0, -.062)) - .004
            clay("moustache", [(sd * x, y + yy, z, r) for sd in (-1, 1) for x, yy, z, r in
                               ((.020, -.004, -.058, (.030, .022, .020)), (.050, 0, -.064, (.030, .020, .019)), (.080, .008, -.076, (.022, .016, .015)))],
                 hair, h, voxel=.007, smooth=3)
        elif kind == "customer":
            rng = np.random.default_rng(4)
            blobs = []
            for a in np.linspace(0, 2 * math.pi, 15, endpoint=False):
                for lift, r in ((.13, .075), (.24, .085)):
                    x, y = math.cos(a) * (.235 if lift < .2 else .165), math.sin(a) * (.21 if lift < .2 else .15)
                    if lift < .2 and y < -.12 and abs(x) < .15:
                        continue
                    blobs.append((x, y + .02, lift + rng.uniform(-.015, .015), r + rng.uniform(-.008, .012)))
            blobs += [(sd * .255, .03 + yy, z, .062) for sd in (-1, 1) for yy, z in ((0, .05), (.06, -.03), (.10, .05))] + [(0, .0, .27, .13), (-.09, -.14, .235, .066), (.07, -.15, .24, .07)]
            clay("curls", blobs, hair, h, voxel=.015, smooth=3)
        elif kind == "mom":
            cap.mesh("cap", hair, h, (0, .006, .008), keep=lambda x, y, z: z > .125 + .55 * max(0, -y - .06) or (y > .035 and z > -.07))
            clay("fringe", [(-.17, -.185, .165, (.075, .045, .060)), (-.07, -.215, .200, (.085, .042, .050)), (.05, -.218, .205, (.085, .042, .046)),
                            (.16, -.19, .175, (.075, .045, .055)), (-.245, -.08, .07, (.035, .055, .100)), (.245, -.08, .07, (.035, .055, .100))], hair, h, smooth=5)
            ball("bun", (.105, .100, .095), hair, h, (0, .10, .305))
            for sd in (-1, 1):
                ball("earring", .014, material("#ffd257", "metal"), h, (sd * (s.a + .012), -.004, -.072))
        elif kind == "kid":
            cap.mesh("cap", hair, h, (0, .004, .006), keep=lambda x, y, z: z > .135 + .4 * max(0, -y - .10) or (y > .04 and z > -.06))
            for x, y, z, tx, tz in ((-.16, -.15, .20, -.22, .31), (-.06, -.18, .225, -.07, .355), (.06, -.18, .225, .09, .345), (.16, -.14, .20, .23, .30),
                                    (-.10, .02, .245, -.14, .37), (.05, .03, .25, .07, .39), (.17, .06, .20, .25, .30), (-.18, .08, .19, -.25, .28), (0, .15, .22, 0, .33)):
                rod("spike", (x, y, z - .04), (tx, y - .03, tz - .02), .082, hair, h, r2=.022)

    def _body(self, L, skin, top):
        kind, t, c = self.kind, self.torso, self.torso.c
        lay = empty("lay", self.chest, (0, 0, c))
        if kind == "bot":
            block("panel", (.20, .02, .13), material(L["trim"], "plastic"), lay, (0, -float(t.front(0, .02)) + .002, .02), .012)
            self.bar = block("bar", (.13, .012, .022), material("#37e6ff", "matte", glow=5), lay, (0, -float(t.front(0, .02)) - .010, .02), .006)
            return
        if kind == "boss":
            shirt = Patch("shirt", t, material("#f7f8fb", "cloth"), lay, 16, 14)
            u, v = shirt.uv[:, 0], shirt.uv[:, 1]
            z = -.06 + v * .315
            shirt.lay(u * (.012 + .085 * v), z, lift=.003)
            tie = Patch("tie", t, material(L["tie"], "cloth"), lay, 12, 20)
            u, v = tie.uv[:, 0], tie.uv[:, 1]
            w = np.interp(v, [0, .10, .78, .86, .87, 1], [.002, .034, .020, .017, .026, .030])
            tie.lay(u * w, -.16 + v * .385, lift=.010, dome=.004)
            for sd in (-1, 1):  # lapels
                lap = Patch("lapel", t, material("#626c83", "cloth"), lay, 10, 14)
                u, v = lap.uv[:, 0], lap.uv[:, 1]
                inner = .014 + .083 * v
                outer = inner + np.interp(v, [0, .62, .70, 1], [.004, .078, .050, .045])
                lap.lay(sd * (inner + (outer - inner) * (u + 1) / 2) if sd > 0 else -(outer - (outer - inner) * (u + 1) / 2), -.06 + v * .30, lift=.009)
            for z in (-.10, -.17):
                ball("button", (.011, .006, .011), material("#2b2f3a", "plastic"), lay, (0, -float(t.front(0, z)) - .005, z))
        else:
            for sd in (-1, 1):  # collar
                col = Patch("collar", t, material(L["trim"], "cloth"), lay, 10, 8)
                u, v = col.uv[:, 0], col.uv[:, 1]
                x0 = .012 + .010 * v
                x1 = np.interp(v, [0, .35, 1], [.055, .105, .125])
                x = x0 + (x1 - x0) * (u + 1) / 2
                col.lay(x if sd > 0 else -(x1 - (x1 - x0) * (u + 1) / 2), c - .072 + v * .062 - .02 * (1 - np.abs(x) / .13), lift=.010)
            if kind in ("guy",):
                for z in (c - .10, c - .15):
                    ball("button", (.008, .005, .008), material("#ffffff", "plastic"), lay, (0, -float(t.front(0, z)) - .003, z))
            if kind == "customer":  # a zip-up hoodie
                line = [(0, -float(t.front(0, z)) - .002, z) for z in (.17, .11, .05, -.01, -.07, -.13, -.19, -.24)]
                for a, b in zip(line, line[1:]):  # follows the belly
                    rod("zip", a, b, .0055, material("#d9d2ee", "plastic"), lay)
                for sd in (-1, 1):
                    rod("cord", (sd * .04, -float(t.front(.04, .17)) - .012, .175), (sd * .045, -float(t.front(.045, .06)) - .012, .07), .006, material("#ffffff", "cloth"), lay)
            if kind == "kid":
                p = Patch("star", t, material(L["trim"], "cloth"), lay, 40, 4, disc=True)
                th = np.arctan2(p.uv[:, 1], p.uv[:, 0])
                rad = np.hypot(p.uv[:, 0], p.uv[:, 1]) * (.052 + .022 * np.cos(5 * (th - math.pi / 2)))
                p.lay(rad * np.cos(th), rad * np.sin(th) - .01, lift=.003)

    def _arms(self, L, skin, top):
        kind, c = self.kind, self.torso.c
        bot = kind == "bot"
        self.sh = Vector((self.torso.a * self.torso.taper[1] - .010, 0, 2 * c - .085))
        self.l1, self.l2 = (.185, .175) if kind != "kid" else (.150, .140)
        r = .062 if kind != "kid" else .054
        self.arm, self.index = {}, {}
        for sd, s in (("r", -1), ("l", 1)):  # r: the character's own right hand, on the left of the picture
            up, low, hand = empty("upper", self.chest), empty("lower", self.chest), empty("hand", self.chest)
            rod("sleeve", (0, 0, 0), (0, 0, self.l1), r * (.70 if bot else 1.08), top if not bot else material(L["trim"], "plastic"), up, r2=r * (.6 if bot else .98))
            short = kind in ("guy", "kid", "mom")
            if short:
                rod("cuff", (0, 0, self.l1 * .80), (0, 0, self.l1 * .97), r * 1.10, material(L["trim"], "cloth"), up)
            rod("fore", (0, 0, 0), (0, 0, self.l2), r * (.62 if bot else .86 if short else .98), skin if short else (material(L["trim"], "plastic") if bot else top), low, r2=r * (.62 if bot else .78 if short else .9))
            if not short and not bot:
                rod("wrist", (0, 0, self.l2 * .92), (0, 0, self.l2 * 1.02), r * .92, material(L["trim"] if kind == "boss" else L["trim"], "cloth"), low)
            palm = material(L["trim"], "plastic") if bot else skin
            ball("palm", (.056, .044, .058) if kind != "kid" else (.050, .040, .052), palm, hand, (0, 0, .030))
            ball("fingers", (.050, .030, .044) if kind != "kid" else (.045, .028, .040), palm, hand, (0, -.004, .074))
            rod("thumb", (s * .036, -.004, .018), (s * .062, .010, .060), .017, palm, hand)
            one = rod("index", (-s * .012, -.002, .085), (-s * .014, -.004, .165), .0165, palm, hand, r2=.014)
            self.arm[sd] = (s, up, low, hand)
            self.index[sd] = one

    def _legs(self, L):
        self.leg = {}
        if self.kind == "bot":
            rod("post", (0, 0, .10), (0, 0, .34), .055, material(L["trim"], "metal"), self.body)
            ball("base", (.190, .165, .075), material(L["top"], "plastic"), self.body, (0, 0, .105))
            ring("glow", .150, .012, material("#37e6ff", "matte", glow=4), self.body, (0, 0, .055)).rotation_euler = (math.pi / 2, 0, 0)
            return
        cloth, shoe = material(L["legs"], "cloth"), material(L["shoes"], "plastic")
        r = .078 if self.kind != "kid" else .066
        block("seat", (.350 * (self.torso.a / .225), .215, .15), cloth, self.hips, (0, 0, .02), .070, 6)
        for sd, s in (("r", -1), ("l", 1)):
            up, low, foot = empty("thigh", self.body), empty("shin", self.body), empty("foot", self.body)
            rod("thigh", (0, 0, 0), (0, 0, self.legs_h * .47), r, cloth, up, r2=r * .94)
            rod("shin", (0, 0, 0), (0, 0, self.legs_h * .45), r * .94, cloth, low, r2=r * .9)
            block("shoe", (.128, .218, .090), shoe, foot, (0, -.035, .049), .040, 5)
            block("sole", (.124, .214, .034), material("#ffffff" if L["shoes"] != "#ffffff" else "#d7dae2", "plastic"), foot, (0, -.035, .017), .014, 3)
            self.leg[sd] = (s, up, low, foot)

    # ----- posing -----
    @staticmethod
    def _bend(a: Vector, b: Vector, l1: float, l2: float, hint: Vector):
        """Two bones from a that reach for b: where the elbow (or knee) goes, and where the end lands."""
        d = b - a
        dist = max(1e-5, d.length)
        reach = min(dist, (l1 + l2) * .999)
        d = d / dist
        end = a + d * reach
        q = (l1 * l1 - l2 * l2 + reach * reach) / (2 * reach)
        h = math.sqrt(max(0, l1 * l1 - q * q))
        side = hint - d * hint.dot(d)
        side = side.normalized() if side.length > 1e-5 else Vector((0, 1, 0))
        return a + d * q + side * h, end

    @staticmethod
    def _aim(o, at: Vector, to: Vector, front: Vector):
        """Point the object's Z from `at` to `to`, with its front (-Y) as close to `front` as it can be."""
        z = (to - at).normalized()
        y = -(front - z * front.dot(z))
        y = y.normalized() if y.length > 1e-4 else z.orthogonal().normalized()
        x = y.cross(z)
        o.rotation_mode = "QUATERNION"
        o.location = at
        o.rotation_quaternion = Matrix((x, y, z)).transposed().to_quaternion()

    def pose(self, p: dict):
        """p: x, y, z, yaw (degrees); lean (forward), sway, twist (body, degrees); bob (up/down); squash; nod (down), turn, tilt (head, degrees);
        reach: how much longer the arms may get (.3 = 30%); free: which hands are empty ("rl"), so they stay out of the head;
        hr, hl: hand targets (x, y, z) measured from the chest's base; hrf, hlf: which way each palm's back faces;
        fr, fl: feet targets measured from the root; sit: 0-1."""
        k = self.k
        self.root.location = (p["x"], p["y"], p["z"])
        self.root.rotation_euler = (0, 0, math.radians(p["yaw"]))
        sq = 1 + p.get("squash", 0)
        self.root.scale = (k / math.sqrt(sq), k / math.sqrt(sq), k * sq)
        self.hips.location = (p.get("hipx", 0), p.get("hipy", 0), self.legs_h + p.get("bob", 0))
        self.hips.rotation_euler = Euler((math.radians(p["lean"] * .35), math.radians(p["sway"] * .4), math.radians(p["twist"] * .3)))
        self.chest.rotation_euler = Euler((math.radians(p["lean"] * .65), math.radians(p["sway"] * .6), math.radians(p["twist"] * .7)))
        br = 1 + .012 * p.get("breath", 0)
        self.chest.scale = (br, br, 1)
        self.neck.rotation_euler = Euler((math.radians(p["nod"] * .35), math.radians(p["tilt"] * .3), math.radians(p["turn"] * .4)))
        self.head.rotation_euler = Euler((math.radians(p["nod"] * .65), math.radians(p["tilt"] * .7), math.radians(p["turn"] * .6)))
        for sd, (s, up, low, hand) in self.arm.items():
            a = Vector((s * self.sh.x, self.sh.y, self.sh.z))
            hint, goal, aim = Vector(p.get("e" + sd) or (s * .7, .35, -.6)), Vector(p["h" + sd]), p.get(f"h{sd}d")
            arm = self.l1 + self.l2
            long = min(max(1.0, (goal - a).length / arm), 1 + max(0.0, p.get("reach", 0)))  # cartoon arms: some poses may stretch them
            elbow, wrist = self._bend(a, goal, self.l1 * long, self.l2 * long, hint)
            if sd in p.get("free", ""):
                out = self._clear(wrist, Vector(aim) if aim else wrist - elbow)
                if out.length > 1e-4:
                    long = min(max(long, (wrist + out - a).length / arm), 1.35)
                    elbow, wrist = self._bend(a, wrist + out, self.l1 * long, self.l2 * long, hint)
            up.scale = low.scale = (1, 1, long)
            front = Vector(p.get(f"h{sd}f") or (0, -1, 0))
            self._aim(up, a, elbow, front)
            self._aim(low, elbow, wrist, front)
            to = wrist + (Vector(aim) if aim else (wrist - elbow))  # which way the fingers point (default: along the forearm)
            self._aim(hand, wrist, to, front)
            self.index[sd].hide_render = p.get("one_" + sd, 0) < .5
        for sd, (s, up, low, foot) in self.leg.items():
            hx, hy = p.get("hipx", 0), p.get("hipy", 0)
            a = Vector((s * .092 * (self.torso.a / .225) + hx, hy, self.legs_h + p.get("bob", 0)))
            f = Vector(p.get("f" + sd) or (s * .098, 0, 0))
            knee, ankle = self._bend(a, f + Vector((0, 0, .075)), self.legs_h * .47, self.legs_h * .45, Vector((s * .10, -1, .1)))
            self._aim(up, a, knee, Vector((0, -1, 0)))
            self._aim(low, knee, ankle, Vector((0, -1, 0)))
            foot.location = ankle - Vector((0, 0, .075))
            foot.rotation_euler = (math.radians(p.get("f" + sd + "p", 0)), 0, math.radians(s * 7))

    def _clear(self, wrist: Vector, way: Vector) -> Vector:
        """How far a hand has to move so it lies on the head instead of going into it."""
        tip = self.neck.rotation_euler.to_matrix()
        turn, at, move = tip @ self.head.rotation_euler.to_matrix(), self.neck.location + tip @ self.head.location, Vector((0, 0, 0))
        back, way, s = turn.transposed(), way.normalized(), self.skull
        b = s.b + (.014 if self.kind == "bot" else 0)  # its screen sticks out
        for _ in range(4):
            push = Vector((0, 0, 0))
            for d, r in ((.030, .042), (.074, .028)):  # the palm and the fingers
                q = back @ (wrist + move + way * d - at)
                k = float(s.k(q.z))
                size = (s.a * k, b * k, s.c)
                f = sum(abs(q[i] / size[i]) ** s.n for i in range(3)) ** (1 / s.n)  # 1 on the skin, less inside
                if f < .2:
                    continue
                n = Vector([math.copysign(abs(q[i]) ** (s.n - 1) / size[i] ** s.n, q[i]) for i in range(3)]) / f ** (s.n - 1)
                gap = (f - 1) / n.length
                if gap < r and (r - gap) > push.length:
                    push = n.normalized() * (r - gap)
            if push.length < 5e-4:
                break
            move += turn @ push
        return move

    def rest(self) -> dict:
        """A relaxed standing pose: every number `pose` needs."""
        s = self.sh.x
        return dict(x=0, y=0, z=0, yaw=0, lean=0, sway=0, twist=0, bob=0, nod=0, turn=0, tilt=0,
                    hr=(-s - .055, -.035, .085 * (2 * self.torso.c / .53)), hl=(s + .055, -.035, .085 * (2 * self.torso.c / .53)),
                    hrf=(-.85, -.5, 0), hlf=(.85, -.5, 0))

    # ----- things to wear -----
    def headset(self):
        dark, pad = material("#23262f", "plastic"), material("#3a3f4c", "cloth")
        s = self.skull
        ring("band", s.a + .040, .015, dark, self.head, (0, .01, .015), (8, 172), squash=(s.c + .062) / (s.a + .040))
        for sd in (-1, 1):
            rod("cup", (sd * (s.a + .004), .01, -.008), (sd * (s.a + .046), .01, -.008), .054, pad, self.head)
        pts = [Vector((s.a + .040, -.02, -.035)), Vector((s.a + .030, -.13, -.095)), Vector((.175, -s.b - .030, -.128)), Vector((.105, -s.b - .046, -.128))]
        for a, b in zip(pts, pts[1:]):
            rod("boom", a, b, .0075, dark, self.head)
        ball("mic", (.026, .020, .018), pad, self.head, pts[-1])

    def lanyard(self, color="#1f4fd6"):
        t, c = self.torso, self.torso.c
        lay = empty("lay", self.chest, (0, 0, c))
        strap = material(color, "cloth")
        for sd in (-1, 1):
            p = Patch("strap", t, strap, lay, 4, 16)
            u, v = p.uv[:, 0], p.uv[:, 1]
            p.lay(sd * (.008 + .118 * v ** .9) + u * .0095, -.055 + v * (c + .035), lift=.012)
        y = -float(t.front(0, -.10)) - .016
        block("badge", (.105, .010, .135), material("#ffffff", "plastic"), lay, (0, y, -.125), .008)
        block("photo", (.040, .012, .046), material("#8fb6ff", "matte"), lay, (-.022, y - .002, -.105), .004)
        block("line", (.070, .012, .010), material("#2b3350", "matte"), lay, (0, y - .002, -.155), .002)
        block("line", (.050, .012, .010), material("#9aa3b8", "matte"), lay, (0, y - .002, -.173), .002)
