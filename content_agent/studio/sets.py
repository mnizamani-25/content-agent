"""The places: furnished rooms and a street, plus the things people hold. Runs inside Blender's Python.

Everything is built from the same rounded shapes as the cast, so it all looks like one toy world. The camera looks
towards +Y. A set function builds its furniture and returns `Place`: the lights, and named `marks` where people stand.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .act import MARKS
from .shapes import ball, block, clay, empty, material, ring, rod

FONT = Path(__file__).resolve().parents[2] / "assets" / "fonts" / "Anton-Regular.ttf"
WOOD, DARKWOOD, INK, PAPER = "#dca06a", "#8a5a3c", "#262a35", "#fbf8f1"


@dataclass
class Place:
    lights: list = field(default_factory=list)  # (kind, position, aim, size, power, colour)
    air: tuple = ("#cfe3ff", 0.5)  # light from everywhere: colour, strength
    marks: dict = field(default_factory=dict)  # name: (x, y, yaw)
    desk: float = 0.0  # height of the desk in front of the "desk" mark (0 = none)
    parts: list = field(default_factory=list)  # (thing, rule): only there when rule(the scene's state) says so


# ----- helpers -----
def group(name, at=(0, 0, 0), yaw=0.0, parent=None):
    g = empty(name, parent, at)
    g.rotation_euler = (0, 0, math.radians(yaw))
    return g


def text(s, size, color, parent=None, at=(0, 0, 0), depth=0.02, glow=0.0, kind="plastic", tilt=90):
    """Solid 3D letters, centred, facing the front."""
    c = bpy.data.curves.new("text", "FONT")
    c.body, c.size, c.align_x, c.align_y = s, size, "CENTER", "CENTER"
    c.extrude, c.bevel_depth, c.bevel_resolution, c.resolution_u, c.space_character = depth / 2, min(.005, size * .022), 2, 4, 1.05
    c.offset = -c.bevel_depth
    c.font = next((f for f in bpy.data.fonts if f.filepath == str(FONT)), None) or bpy.data.fonts.load(str(FONT))
    o = bpy.data.objects.new("text", c)
    bpy.context.scene.collection.objects.link(o)
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(o)
    o = bpy.data.objects.new("text", me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.clear()
    me.materials.append(material(color, kind, glow))
    o.parent, o.location, o.rotation_euler = parent, at, (math.radians(tilt), 0, 0)
    return o


def _all(g):
    out = [g]
    for c in g.children:
        out += _all(c)
    return out


def fuse(g):
    """Melt a group's pieces into one object: hundreds of small things slow every frame down."""
    bpy.context.view_layer.update()
    objs = [o for o in _all(g) if o.type == "MESH"]
    if len(objs) < 2:
        return g
    inv = g.matrix_world.inverted()
    for o in objs:
        m = inv @ o.matrix_world
        if o.data.users > 1:
            o.data = o.data.copy()
        o.data.transform(m)
        if m.determinant() < 0:
            o.data.flip_normals()
        o.parent, o.matrix_world = None, Matrix.Identity(4)
    with bpy.context.temp_override(active_object=objs[0], object=objs[0], selected_objects=objs, selected_editable_objects=objs):
        bpy.ops.object.join()
    objs[0].parent, objs[0].matrix_local = g, Matrix.Identity(4)
    for o in _all(g)[1:]:
        if o.type == "EMPTY" and not o.children:
            bpy.data.objects.remove(o)
    return g


# ----- furniture -----
def desk(p, at, w=1.35, d=.58, h=.60, yaw=0, wood=WOOD, panel="#f1ece2"):
    g = group("desk", at, yaw, p)
    block("top", (w, d, .045), material(wood, "plastic", **{"Roughness": .45}), g, (0, 0, h - .022), .016)
    for s in (-1, 1):
        block("side", (.05, d * .88, h - .05), material(panel, "matte"), g, (s * (w / 2 - .06), 0, (h - .05) / 2), .014)
    block("front", (w - .16, .03, h * .62), material(panel, "matte"), g, (0, -d * .32, h * .62), .010)
    return g


def monitor(p, at, yaw=0, ui="#2f6fe0", size=1.0, back="#2b2f3a"):
    """Seen from behind when yaw is 0 (its user sits further back); 180 shows the screen."""
    g = group("monitor", at, yaw, p)
    w, h = .50 * size, .30 * size
    block("case", (w, .035, h), material(back, "plastic"), g, (0, 0, .13 + h / 2), .016)
    s = group("screen", (0, .0185, .13 + h / 2), 180, g)
    block("glass", (w - .03, .004, h - .03), material("#dfeaff", "matte", glow=1.1), s, (0, 0, 0), 0)
    block("bar", (w - .03, .006, .032), material(ui, "matte", glow=1.0), s, (0, -.001, h / 2 - .032), 0)
    for k, (ww, c) in enumerate(((.30, "#9db4d8"), (.22, "#9db4d8"), (.26, "#ff8f6b"), (.16, "#9db4d8"))):
        block("row", (ww * size, .006, .016), material(c, "matte", glow=.8), s, (-(w - .08 - ww * size) / 2, -.001, h / 2 - .085 - k * .038), 0)
    block("logo", (.05, .004, .05), material("#5b6272", "plastic"), g, (0, -.019, .13 + h / 2), .012)
    block("neck", (.045, .03, .14), material(back, "plastic"), g, (0, -.004, .075), .008)
    block("foot", (.20, .13, .014), material(back, "plastic"), g, (0, 0, .008), .006)
    return g


def keyboard(p, at, yaw=0, color="#f3f1ec"):
    g = group("keys", at, yaw, p)
    block("base", (.34, .12, .016), material(color, "plastic"), g, (0, 0, .008), .006)
    for r in range(4):
        for c in range(11):
            block("key", (.024, .021, .010), material("#ffffff" if (r + c) % 7 else "#ffb35c", "plastic"), g, (-.142 + c * .0284, -.040 + r * .0265, .019), .003, 1)
    return fuse(g)


def mug(p, at, color="#ff6b5e", yaw=30):
    g = group("mug", at, yaw, p)
    rod("cup", (0, 0, .02), (0, 0, .085), .036, material(color, "gloss"), g)
    rod("coffee", (0, 0, .100), (0, 0, .108), .029, material("#4a2a18", "gloss"), g)
    ring("handle", .024, .007, material(color, "gloss"), g, (.045, 0, .052), (-90, 90), 16)
    return g


def papers(p, at, yaw=8, n=4):
    g = group("papers", at, yaw, p)
    for i in range(n):
        block("sheet", (.17, .23, .003), material(PAPER, "matte"), g, ((i % 2) * .008, (i % 3) * .006, .002 + i * .003), 0).rotation_euler = (0, 0, i * .05)
    for k in range(5):
        block("ink", (.11 if k % 2 else .13, .008, .001), material("#9aa3b5", "matte"), g, (0, .07 - k * .03, .0025 + n * .003), 0)
    return g


def desk_phone(p, at, yaw=0, color="#e04a3f"):
    g = group("phone", at, yaw, p)
    block("base", (.17, .16, .045), material(color, "plastic"), g, (0, 0, .024), .018, taper=(1, .8))
    rod("grip", (-.075, 0, .066), (.075, 0, .066), .018, material(color, "plastic"), g)
    for s in (-1, 1):
        ball("end", (.028, .034, .020), material(color, "plastic"), g, (s * .075, 0, .056))
    return g


def plant(p, at, size=1.0, pot="#f4f1ea", leaf="#3fa36b", seed=1):
    g = group("plant", at, 0, p)
    rng = np.random.default_rng(seed)
    block("pot", (.26 * size, .26 * size, .24 * size), material(pot, "plastic"), g, (0, 0, .12 * size), .05 * size, taper=(.74, 1))
    ball("soil", (.105 * size, .105 * size, .02), material("#5b3a28", "matte"), g, (0, 0, .235 * size))
    for k in range(11):
        a, r = k * 2.4 + rng.uniform(-.3, .3), rng.uniform(.10, .30) * size
        h = (.62 - r / size * .75 + rng.uniform(-.05, .05)) * size
        tip = Vector((math.cos(a) * r, math.sin(a) * r, .22 * size + h))
        rod("stem", (0, 0, .22 * size), tip * .82 + Vector((0, 0, .02)), .008 * size, material("#2f7d50", "matte"), g, segs=8)
        o = ball("leaf", (.062 * size, .018 * size, .135 * size), material(leaf if k % 3 else "#57bd7f", "plastic"), g, tip, 14)
        o.rotation_mode, o.rotation_quaternion = "QUATERNION", (tip - Vector((0, 0, .2 * size))).to_track_quat("Z", "Y")
    return fuse(g)


def chair(p, at, yaw=0, color="#ff7a5c"):
    """An office chair; the seat's front looks towards -Y."""
    g = group("chair", at, yaw, p)
    c, m = material(color, "cloth"), material("#3a3f4c", "plastic")
    block("seat", (.44, .42, .08), c, g, (0, 0, .36), .035, 5)
    block("back", (.42, .08, .50), c, g, (0, .22, .72), .038, 5)
    rod("post", (0, 0, .08), (0, 0, .33), .025, m, g)
    rod("spine", (0, .20, .36), (0, .24, .55), .022, m, g)
    for k in range(5):
        a = k * math.tau / 5 + .3
        rod("leg", (0, 0, .07), (math.cos(a) * .24, math.sin(a) * .24, .045), .017, m, g)
        ball("wheel", .027, m, g, (math.cos(a) * .24, math.sin(a) * .24, .027), 12)
    return fuse(g)


def shelf(p, at, w=.95, h=1.75, yaw=0, wood=WOOD, seed=3, rows=4):
    g = group("shelf", at, yaw, p)
    m, rng = material(wood, "matte"), np.random.default_rng(seed)
    for s in (-1, 1):
        block("side", (.045, .30, h), m, g, (s * (w / 2 - .022), 0, h / 2), .010)
    block("rear", (w - .05, .02, h - .03), material("#c48a58" if wood == WOOD else "#6f4730", "matte"), g, (0, .13, h / 2), 0)
    books = ("#e4574c", "#3f83e0", "#f5c244", "#4bb27a", "#8a63d8", "#f3efe6", "#ef8b45", "#2f4a73")
    for r in range(rows + 1):
        z = .03 + r * (h - .06) / rows
        block("plank", (w - .05, .29, .035), m, g, (0, 0, z), .008)
        if r == rows:
            break
        x = -w / 2 + .06
        while x < w / 2 - .12:
            if rng.random() < .22:
                kind = rng.integers(3)
                if kind == 0:
                    ball("globe", .07, material("#4bb2c9", "gloss"), g, (x + .08, -.02, z + .09))
                elif kind == 1:
                    block("box", (.15, .16, .13), material(str(rng.choice(books)), "matte"), g, (x + .08, -.01, z + .085), .014)
                else:
                    rod("vase", (x + .08, 0, z + .05), (x + .08, 0, z + .13), .042, material("#ffffff", "gloss"), g, r2=.022)
                x += .19
                continue
            t, hh = rng.uniform(.028, .055), rng.uniform(.19, .29)
            block("book", (t, .20, hh), material(str(rng.choice(books)), "matte"), g, (x + t / 2, -.02, z + .018 + hh / 2), .006, 2)
            x += t + .004
    return fuse(g)


def window(p, at, w=1.7, h=1.25, sky=("#8fd0ff", "#e8f6ff"), glow=2.2, blinds=0.0, frame="#ffffff", city=True, seed=5, night=False):
    """A window in the back wall with a bright view."""
    g = group("window", at, 0, p)
    fr = material(frame, "plastic")
    for k in range(6):  # the sky, brighter towards the bottom
        t = k / 5
        c = tuple((1 - t) * a + t * b for a, b in zip(_mix(sky[1]), _mix(sky[0])))
        block("sky", (w, .01, h / 6 + .002), material(c, "matte", glow=glow), g, (0, .040, -h / 2 + (k + .5) * h / 6), 0)
    if city:
        rng, x = np.random.default_rng(seed), -w / 2
        while x < w / 2 - .02:
            bw, bh = min(rng.uniform(.10, .24), w / 2 - x), rng.uniform(.18, .62) * h
            block("tower", (bw - .006, .012, bh), material(str(rng.choice(["#1d2a55", "#263668", "#18224a"] if night else ["#7fb0dc", "#9cc4e8", "#6d9fd0"])), "matte", glow=.9), g, (x + bw / 2, .026, -h / 2 + bh / 2), 0)
            for r in range(int(bh / .075)):
                for q in range(max(1, int(bw / .05))):
                    if rng.random() < .5:
                        block("lit", (.018, .004, .030), material("#fff3c9", "matte", glow=2.0), g, (x + .03 + q * .045, .018, -h / 2 + .05 + r * .075), 0)
            x += bw
    for s in (-1, 1):
        block("post", (.06, .12, h + .12), fr, g, (s * (w / 2 + .02), -.01, 0), .014)
        block("rail", (w + .10, .12, .06), fr, g, (0, -.01, s * (h / 2 + .02)), .014)
    block("mid", (.035, .06, h), fr, g, (0, -.01, 0), .008)
    block("sill", (w + .22, .20, .045), fr, g, (0, -.03, -h / 2 - .06), .014)
    if blinds:
        for k in range(int(blinds * h / .062)):
            block("slat", (w - .02, .045, .008), material("#fdfaf3", "matte"), g, (0, -.02, h / 2 - .03 - k * .062), 0).rotation_euler = (.5, 0, 0)
    return fuse(g)


def windows(p, at, w, h, **kw):
    """The same window by day and by night: returns the two parts and when each one is there."""
    day, night = group("day", parent=p), group("night", parent=p)
    window(day, at, w, h, **kw)
    window(night, at, w, h, **{**kw, "sky": ("#141f48", "#3c4f94"), "glow": .8, "night": True})
    return [(day, lambda q: "night" not in q), (night, lambda q: "night" in q)]


def garland(p, a, b, n=16, sag=.10):
    """A string of coloured bulbs between two points."""
    a, b = Vector(a), Vector(b)
    pts = [a.lerp(b, k / n) - Vector((0, 0, sag * math.sin(math.pi * ((k / n * 3) % 1)))) for k in range(n + 1)]
    for q, r in zip(pts, pts[1:]):
        rod("wire", q, r, .006, material("#2f6b48", "matte"), p, segs=6)
    for k, q in enumerate(pts):
        ball("bulb", .030, material(("#ff2a1a", "#ffb414", "#1fdc5a", "#2a8cff")[k % 4], "matte", glow=4), p, q - Vector((0, .01, .03)), 10)
    return p


def _mix(c):
    from .shapes import rgb
    return rgb(c)


def curtain(p, at, h=1.7, w=.34, color="#ff9c7a"):
    g = group("curtain", at, 0, p)
    for k in range(5):
        rod("fold", (-w / 2 + (k + .5) * w / 5, (k % 2) * .03, -h / 2), (-w / 2 + (k + .5) * w / 5, (k % 2) * .03, h / 2), w / 8.5, material(color, "cloth"), g, segs=12)
    return fuse(g)


def panel_light(p, at, size=(.95, .42), glow=5.0):
    g = group("panel", at, 0, p)
    block("frame", (size[0] + .06, size[1] + .06, .03), material("#ffffff", "matte"), g, (0, 0, 0), .008)
    block("lamp", (size[0], size[1], .012), material("#fff6e6", "matte", glow=glow), g, (0, 0, -.014), 0)
    return g


def cubicle(p, at, yaw=0, w=1.35, h=1.02, color="#7fa9c9"):
    g = group("cubicle", at, yaw, p)
    for x, y, ww, r in ((0, .42, w, 0), (-w / 2, .02, .80, 90), (w / 2, .02, .80, 90)):
        q = group("wall", (x, y, 0), r, g)
        block("felt", (ww, .05, h - .07), material(color, "cloth"), q, (0, 0, h / 2), .016)
        block("cap", (ww + .03, .065, .04), material("#f3f1ec", "plastic"), q, (0, 0, h), .014)
    for k, c in enumerate(("#ffd84d", "#ff8fa3", "#9be38b")):
        block("note", (.085, .006, .085), material(c, "matte"), g, (-.42 + k * .12, .39, .84 - (k % 2) * .05), 0).rotation_euler = (0, .1 * (k - 1), 0)
    return g


def clock(p, at, r=.17, rim="#262a35"):
    g = group("clock", at, 0, p)
    o = rod("face", (0, .012, 0), (0, -.004, 0), r, material("#ffffff", "plastic"), g, segs=40)
    o.scale = (1, 1, .5)
    ring("rim", r, .016, material(rim, "plastic"), g, (0, -.05, 0))
    for a, ll in ((55, .55), (-20, .8)):
        rod("hand", (0, -.10, 0), (math.sin(math.radians(a)) * r * ll, -.10, math.cos(math.radians(a)) * r * ll), .008, material(rim, "matte"), g, segs=8)
    return g


def picture(p, at, w=.42, h=.52, art="hills", frame="#ffffff"):
    g = group("picture", at, 0, p)
    block("frame", (w, .035, h), material(frame, "plastic"), g, (0, 0, 0), .010)
    if art == "hills":
        block("sky", (w - .07, .01, h - .07), material("#ffd9a8", "matte"), g, (0, -.016, 0), 0)
        ball("sun", (.05, .006, .05), material("#ff7a5c", "matte"), g, (.07, -.022, .08))
        for x, r, c in ((-.08, .13, "#5fae8b"), (.09, .11, "#3f8f74")):
            ball("hill", (r, .008, r * .8), material(c, "matte"), g, (x, -.022, -h / 2 + .06))
    elif art == "chart":
        block("sheet", (w - .05, .01, h - .05), material("#ffffff", "matte"), g, (0, -.016, 0), 0)
        for k, v in enumerate((.10, .16, .13, .24, .31)):
            block("bar", (.045, .008, v), material(("#3f83e0", "#ff7a5c")[k == 4], "matte"), g, (-w * .32 + k * w * .16, -.024, -h / 2 + .06 + v / 2), .004)
    else:
        block("sheet", (w - .05, .01, h - .05), material("#2f6fe0", "matte"), g, (0, -.016, 0), 0)
        lines = art.split("|")
        for k, s in enumerate(lines):
            text(s, .16 if len(s) < 6 else .10, "#ffffff", g, (0, -.026, (len(lines) - 1) * .075 - k * .15), .004, kind="matte")
    return g


def sofa(p, at, yaw=0, color="#4f8fd9", w=1.75):
    g = group("sofa", at, yaw, p)
    c = material(color, "cloth")
    block("base", (w, .78, .24), c, g, (0, 0, .20), .07, 6)
    block("back", (w, .24, .56), c, g, (0, .30, .52), .10, 6)
    for s in (-1, 1):
        block("arm", (.22, .80, .44), c, g, (s * (w / 2 - .06), 0, .34), .09, 6)
        block("cushion", (w / 2 - .16, .56, .16), material(color, "cloth", **{"Roughness": .95}), g, (s * (w / 4 - .07), -.08, .38), .06, 6)
    for s, col in ((-1, "#ffd35c"), (1, "#ff8f7a")):
        o = block("pillow", (.34, .12, .32), material(col, "cloth"), g, (s * (w / 2 - .34), .08, .58), .055, 6)
        o.rotation_euler = (-.25, s * .18, 0)
    return fuse(g)


def floor_lamp(p, at, color="#ffe3b0", h=1.5):
    g = group("lamp", at, 0, p)
    m = material("#3a3f4c", "metal")
    rod("base", (0, 0, .01), (0, 0, .02), .13, m, g)
    rod("pole", (0, 0, .02), (0, 0, h), .012, m, g)
    block("shade", (.36, .36, .28), material(color, "cloth", glow=1.6), g, (0, 0, h + .05), .06, 5, taper=(1, .72))
    return g


def tv(p, at, w=1.15, on="#5aa9ff"):
    g = group("tv", at, 0, p)
    block("case", (w, .045, w * .57), material("#1b1e26", "gloss"), g, (0, 0, 0), .014)
    block("screen", (w - .05, .004, w * .57 - .05), material(on, "matte", glow=.7), g, (0, -.024, 0), 0)
    return g


def rug(p, at, w=2.2, d=1.4, colors=("#ff9c7a", "#fff1dc")):
    g = group("rug", at, 0, p)
    block("rug", (w, d, .02), material(colors[0], "cloth"), g, (0, 0, .010), .009, 2)
    block("mid", (w - .26, d - .26, .006), material(colors[1], "cloth"), g, (0, 0, .022), 0)
    block("mid", (w - .42, d - .42, .006), material(colors[0], "cloth"), g, (0, 0, .025), 0)
    return g


def xmas_tree(p, at, size=1.0, seed=2):
    """The lights are a separate piece ("lit"), so a scene can switch them off."""
    g = group("tree", at, 0, p)
    rng = np.random.default_rng(seed)
    body, lit, dead = group("treebody", (0, 0, 0), 0, g), group("treelit", (0, 0, 0), 0, g), group("treedead", (0, 0, 0), 0, g)
    rod("trunk", (0, 0, 0), (0, 0, .3), .06, material("#7a4a2c", "matte"), body)
    for k, (z, r) in enumerate(((.28, .56), (.62, .47), (.94, .37), (1.22, .26))):
        n = 13 - 2 * k
        clay("tier", [(math.cos(a) * r * .62, math.sin(a) * r * .62, z + .05, (r * .44, r * .44, .12)) for a in np.linspace(0, math.tau, n, endpoint=False)]
             + [(0, 0, z + .16, (r * .74, r * .74, .16)), (0, 0, z + .30, (r * .42, r * .42, .15))], material(("#2f8f5b", "#36a066")[k % 2], "plastic", **{"Roughness": .6}), body, voxel=.026, smooth=4)
    star = []
    for k in range(10):
        a, r = math.pi / 2 + k * math.pi / 5, .12 if k % 2 == 0 else .05
        star.append((math.cos(a) * r, 0, math.sin(a) * r))
    me = bpy.data.meshes.new("star")
    me.from_pydata(star + [(0, -.035, 0), (0, .035, 0)], [], [f for i in range(10) for f in ((i, 10, (i + 1) % 10), (i, (i + 1) % 10, 11))])
    o = bpy.data.objects.new("star", me)
    bpy.context.scene.collection.objects.link(o)
    o.parent, o.location = body, (0, 0, 1.68)
    me.materials.append(material("#ffd24a", "plastic", glow=.5))
    for k in range(20):
        a, t = k * 2.399, (k + .5) / 20
        z, r = .34 + t * 1.06, (.60 - .44 * t)
        ball("bauble", .042, material(("#e8443c", "#ffd24a", "#3f83e0", "#ffffff")[k % 4], "gloss"), body, (math.cos(a) * r, math.sin(a) * r, z), 14)
    for k in range(64):  # a string of bulbs winding up the tree
        t = k / 64
        a, z, r = t * math.tau * 5.5, .30 + t * 1.18, .625 - .50 * t
        c = ("#ff2a1a", "#ffb414", "#1fdc5a", "#2a8cff")[k % 4]
        at2 = (math.cos(a) * r, math.sin(a) * r, z + .02 * math.sin(k))
        ball("bulb", .026, material(c, "matte", glow=5), lit, at2, 10)
        ball("bulb", .024, material("#565b66", "plastic"), dead, at2, 10)
    g.scale = (size,) * 3
    for q in (body, lit, dead):
        fuse(q)
    return g


def gift(p, at, size=(.26, .24, .20), color="#e8443c", ribbon="#ffd24a", yaw=0):
    g = group("gift", at, yaw, p)
    w, d, h = size
    block("box", size, material(color, "plastic"), g, (0, 0, h / 2), .012)
    block("r1", (.035, d + .008, h + .008), material(ribbon, "gloss"), g, (0, 0, h / 2), .008)
    block("r2", (w + .008, .035, h + .008), material(ribbon, "gloss"), g, (0, 0, h / 2), .008)
    for s in (-1, 1):
        ball("bow", (.05, .025, .03), material(ribbon, "gloss"), g, (s * .045, 0, h + .025)).rotation_euler = (0, s * .5, 0)
    return g


def tablet(p, at=(0, 0, 0), screen="dead", yaw=0, w=.32, h=.23):
    """Facing the front. screen: dead (empty battery), glow (charging), or any short text."""
    g = group("tablet", at, yaw, p)
    block("case", (w, .018, h), material("#e9ecf2", "plastic"), g, (0, 0, 0), .009, 3)
    block("bezel", (w - .012, .004, h - .012), material("#14161c", "matte"), g, (0, -.0085, 0), 0)
    lit = screen != "dead"
    glass = "#07080c" if not lit else "#1fbf6b" if "%" in screen else "#59b4ff"
    block("glass", (w - .040, .003, h - .040), material(glass, "matte", glow=1.5 if lit else 0), g, (0, -.0115, 0), 0)

    def battery(color, full, glow):
        m, k = material(color, "matte", glow=glow), h / .23
        for q, x, z in (((.140, .003, .009), 0, .036), ((.140, .003, .009), 0, -.036), ((.009, .003, .081), -.0655, 0), ((.009, .003, .081), .0655, 0), ((.012, .003, .032), .079, 0)):
            block("battery", (q[0] * k, q[1], q[2] * k), m, g, (x * k, -.0145, z * k), 0)
        block("battery", (.108 * full * k, .003, .050 * k), m, g, ((-.054 + .054 * full) * k, -.0145, 0), 0)

    if screen == "dead":
        battery("#ff3127", .20, 2.2)
    elif screen == "glow":
        battery("#ffffff", .42, 2.0)
    else:
        text(screen, h * .48, "#ffffff", g, (0, -.014, 0), .003, glow=2.5, kind="matte")
    return g


def phone(p, at=(0, 0, 0), color="#20242e", lit=True):
    g = group("cell", at, 0, p)
    block("case", (.082, .013, .165), material(color, "plastic"), g, (0, 0, 0), .009)
    block("glass", (.072, .003, .150), material("#9fd3ff", "matte", glow=.9 if lit else 0), g, (0, -.0065, 0), 0)
    return g


def card(p, at=(0, 0, 0), color="#6a5cff"):
    g = group("card", at, 0, p)
    block("card", (.17, .006, .105), material(color, "plastic"), g, (0, 0, 0), .003)
    block("chip", (.028, .004, .022), material("#ffd24a", "metal"), g, (-.045, -.004, .008), .002)
    block("strip", (.10, .004, .010), material("#d9d4ff", "matte"), g, (-.01, -.004, -.026), 0)
    return g


def sign(words, color="#ff4d5e", size=.17):
    """A floating tag that hangs above someone's head: a price, a battery level, a secret."""
    g = group("sign")
    t = text(words, size, "#ffffff", g, (0, -.032, 0), .02, glow=.35, kind="plastic")
    w = t.dimensions.x + size * .9
    block("tag", (w, .045, size * 1.65), material(color, "plastic"), g, (0, 0, 0), .045, 6)
    ball("tip", (.05, .022, .05), material(color, "plastic"), g, (0, 0, -size * .86))
    return g


def extra(p, kind, at, yaw, turn=0, **look):
    """Someone who works in the background: never moves, always out of focus. Only there in the wider shots: close to a
    speaker's face they'd just be a dark shape that pulls the eye."""
    from . import cast
    from .moods import face_of

    f = cast.Figure(kind, look=look)
    f.headset()
    f.pose({**f.rest(), "nod": 9, "turn": turn, "hr": (-.10, -.30, .20), "hl": (.10, -.30, .20)})
    f.face.set(face_of("neutral"))
    f.face.drip("", 0)
    f.root.parent, f.root.location, f.root.rotation_euler = p, at, (0, 0, math.radians(yaw))
    for o in _all(f.root):  # face parts that aren't showing would come back when everything is melted together
        if o.type == "MESH" and o.hide_render:
            bpy.data.objects.remove(o)
    return fuse(f.root), lambda q: "crowd" in q


# ----- rooms -----
def room(p, wall, floor, w=7.0, back=2.3, h=2.75, band=None, ceiling="#f7f3ea", skirting="#ffffff", planks=False, tiles=False):
    m = material(wall, "matte")
    block("floor", (w + 4, 9, .1), material(floor, "matte"), p, (0, -1.4, -.05), 0)
    if planks:
        for k in range(26):
            block("gap", (w + 4, .006, .002), material("#a8703f", "matte"), p, (0, -4.6 + k * .27, .001), 0)
    block("wall", (w + 4, .1, h), m, p, (0, back + .05, h / 2), 0)
    for s in (-1, 1):
        block("wall", (.1, 9, h), m, p, (s * w / 2, -1.4, h / 2), 0)
    if band:
        block("band", (w, .02, .92), material(band, "matte"), p, (0, back - .008, .46), 0)
        block("rail", (w, .035, .035), material(skirting, "plastic"), p, (0, back - .015, .93), .008)
    block("skirting", (w, .035, .12), material(skirting, "plastic"), p, (0, back - .015, .06), .010)
    block("ceiling", (w + 4, 9, .1), material(ceiling, "matte"), p, (0, -1.4, h + .05), 0)
    if tiles:
        for k in range(12):
            block("grid", (.018, 9, .012), material("#d8d3c8", "matte"), p, (-w / 2 + k * .62, -1.4, h - .004), 0)
            block("grid", (w, .018, .012), material("#d8d3c8", "matte"), p, (0, back - k * .62, h - .004), 0)


def callcenter(p, accent):
    room(p, "#cfe5e4", "#5e7f9e", band="#5aa7ad", tiles=True)
    parts = windows(p, (-1.55, 2.25, 1.66), 1.75, 1.05, blinds=.28)
    parts.append((garland(group("garland", parent=p), (-.25, 2.17, 2.42), (2.2, 2.17, 2.42)), lambda q: "christmas" in q))
    g = group("board", (.55, 2.24, 1.88), 0, p)
    block("board", (1.42, .06, .50), material("#22345c", "plastic"), g, (0, 0, 0), .05, 5)
    text("HELP DESK", .27, "#ffd24a", g, (0, -.045, 0), .03, glow=.7)
    clock(p, (1.62, 2.22, 1.92))
    picture(p, (2.28, 2.24, 1.45), .50, .62, "KEEP|CALM|AND HOLD")
    for x, y in ((-1.7, 1.0), (0, 1.0), (1.7, 1.0), (-1.7, -.9), (0, -.9), (1.7, -.9)):
        panel_light(p, (x, y, 2.72))
    for k, x in enumerate((-2.1, -.68, .74, 2.16)):  # a row of desks at the back
        cubicle(p, (x, 1.25, 0), 0, 1.36, .98, "#6f9cc2" if k % 2 else "#86b0c9")
        desk(p, (x, 1.22, 0), 1.2, .5)
        monitor(p, (x - .22, 1.18, .60), 20, size=.85)
        if k % 2:
            mug(p, (x + .35, 1.1, .60), ("#ffd24a", "#ff6b5e")[k > 1])
    parts.append(extra(p, "mom", (-.03, 1.95, -.16), 62, skin="#8a5a3f", hair="#3a2a2a", top="#f2a93b", brow="#17131a", turn=10))
    parts.append(extra(p, "customer", (1.86, 1.80, -.12), -62, skin="#f4bd97", hair="#d9a441", top="#4bb27a", brow="#8f6420", turn=-8))
    plant(p, (-1.32, .52, 0), 1.25, seed=4)
    plant(p, (1.55, .30, 0), 1.05, pot="#ffcf6b", seed=8)
    cooler = group("cooler", (2.35, .75, 0), 0, p)
    block("body", (.32, .30, .92), material("#f4f6fa", "plastic"), cooler, (0, 0, .46), .03)
    rod("bottle", (0, 0, 1.0), (0, 0, 1.22), .13, material("#7cc6ff", "gloss"), cooler)
    # the main desk, right in front
    desk(p, (0, -.52, 0), 1.75, .62, .62, panel="#3d7ea6")
    chair(p, (0, .26, 0), 0, accent)
    monitor(p, (-.58, -.50, .62), 36)
    keyboard(p, (.02, -.46, .62), 180)
    desk_phone(p, (.60, -.64, .62), -20)
    mug(p, (.36, -.42, .62), "#ffd24a")
    papers(p, (.66, -.36, .62), -12)
    for k, c in enumerate(("#ffd84d", "#ff8fa3")):
        block("note", (.075, .003, .075), material(c, "matte"), p, (-.26 - k * .05, -.72, .623 + k * .003), 0).rotation_euler = (0, 0, .2 + k * .5)
    return Place(
        lights=[("AREA", (-1.7, -2.6, 2.55), (0, 0, 1.0), 1.5, 95, "#ffe9cf"), ("AREA", (1.9, -2.2, 2.0), (0, 0, .9), 1.8, 26, "#cfe2ff"),
                ("AREA", (.9, 1.3, 2.6), (0, -.1, 1.1), 1.0, 60, "#fff2df"), ("AREA", (-1.5, 1.95, 1.75), (0, -.4, .6), 1.5, 40, "#cfeaff")],
        air=("#e6f0ff", .72), desk=.62, marks=MARKS["callcenter"], parts=parts)


def home(p, accent):
    """A living room. States: night, christmas (tree, presents, snow), lights off, plugged (a tablet hangs on the tree lights)."""
    room(p, "#74c3cc", "#d39a63", band=None, planks=True, back=2.0)
    day, night, snow = group("day", parent=p), group("night", parent=p), group("snow", parent=p)
    window(day, (-1.05, 1.95, 1.50), 1.25, 1.15, sky=("#7ec8ff", "#e4f6ff"), glow=2.0, city=False)
    for x, r, c in ((-1.45, .24, "#5fb87e"), (-1.12, .19, "#4ea46d"), (-.72, .27, "#66c088")):
        ball("tree", (r, .02, r), material(c, "matte", glow=.7), day, (x, 1.972, 1.0))
    window(night, (-1.05, 1.95, 1.50), 1.25, 1.15, sky=("#20356b", "#5a6fb5"), glow=.9, city=False)
    for k in range(16):
        rng = np.random.default_rng(k)
        ball("flake", .014, material("#ffffff", "matte", glow=2), snow, (-1.05 + rng.uniform(-.58, .58), 1.965, 1.5 + rng.uniform(-.52, .52)), 8)
    for s in (-1, 1):
        curtain(p, (-1.05 + s * .80, 1.86, 1.42), 1.75, .34, "#e2574c")
    rod("rail", (-2.05, 1.86, 2.31), (-.05, 1.86, 2.31), .016, material("#8a5a3c", "matte"), p)
    picture(p, (.42, 1.94, 1.72), .46, .56)
    picture(p, (1.02, 1.94, 1.62), .46, .56, "HOME|SWEET|WI-FI", "#8a5a3c")
    sofa(p, (.35, 1.25, 0), 0, "#efb04c", 1.9)
    floor_lamp(p, (-.88, 1.45, 0))
    shelf(p, (2.30, 1.70, 0), .95, 1.75, seed=9)
    rug(p, (0, -.05, 0), 2.6, 1.7, ("#f6e4c8", "#d95a4c"))
    side = group("side", (-.78, .30, 0), 0, p)
    block("top", (.44, .40, .035), material(DARKWOOD, "plastic"), side, (0, 0, .50), .014)
    for x in (-1, 1):
        for y in (-1, 1):
            rod("leg", (x * .17, y * .15, .02), (x * .16, y * .14, .48), .016, material(DARKWOOD, "matte"), side)
    mug(p, (-.80, .26, .518), "#3f83e0")
    # what stands on the right: a plant and an armchair, or the Christmas tree
    usual, xmas = group("usual", parent=p), group("xmas", parent=p)
    plant(usual, (1.52, 1.02, 0), 1.65, seed=21)
    chair_ = group("armchair", (1.12, .52, 0), -28, usual)
    c = material("#5a8fd6", "cloth")
    block("seat", (.62, .62, .26), c, chair_, (0, 0, .25), .08, 6)
    block("back", (.64, .20, .62), c, chair_, (0, .26, .58), .09, 6)
    for x in (-1, 1):
        block("arm", (.16, .62, .40), c, chair_, (x * .32, 0, .36), .07, 6)
    fuse(chair_)
    tree = xmas_tree(xmas, (1.02, .72, 0), 1.12)
    for x, y, size, col, r, yaw in ((.72, -.02, (.30, .26, .22), "#3f83e0", "#ffffff", 15), (1.08, -.12, (.40, .28, .30), "#e8443c", "#ffd24a", -6),
                                    (1.46, .10, (.32, .26, .18), "#4bb27a", "#ffffff", 8), (.52, .20, (.20, .20, .16), "#ffd24a", "#e8443c", 30)):
        gift(xmas, (x, y, 0), size, col, r, yaw)
    hung = group("hung", (1.06, -.10, .435), 0, p)  # a tablet that someone plugged into the tree lights
    tablet(hung, (0, 0, 0), "glow", w=.36, h=.26).rotation_euler = (math.radians(-14), 0, math.radians(-6))
    cord = [Vector(q) for q in ((.17, .02, -.04), (.27, -.02, -.07), (.33, .02, .02), (.31, .12, .14), (.24, .20, .24), (.12, .25, .30), (-.04, .27, .33))]
    for q, w in zip(cord, cord[1:]):
        rod("cord", q, w, .011, material("#1d7a45", "plastic"), hung)
    block("plug", (.05, .035, .035), material("#1d7a45", "plastic"), hung, (.185, .015, -.045), .008)
    for k, col in enumerate(("#ffb414", "#ff2a1a", "#2a8cff", "#1fdc5a", "#ff2a1a")):
        ball("bulb", .030, material(col, "matte", glow=5), hung, cord[k + 1] + Vector((0, -.035, 0)))
    lit, dead = (next(q for q in tree.children if q.name.startswith(n)) for n in ("treelit", "treedead"))
    return Place(
        lights=[("AREA", (-1.8, -2.5, 2.3), (0, 0, 1.0), 1.4, 90, "#ffe6c8"), ("AREA", (2.0, -2.0, 1.7), (0, 0, .9), 1.8, 24, "#d5dcff"),
                ("AREA", (.2, 1.5, 2.5), (0, -.1, 1.1), .9, 48, "#ffdcae"), ("POINT", (-.88, 1.40, 1.45), None, .12, 14, "#ffc27a")],
        air=("#fff3e6", .66),
        marks=MARKS["home"],
        parts=[(day, lambda q: not q & {"night", "christmas"}), (night, lambda q: bool(q & {"night", "christmas"})), (snow, lambda q: "christmas" in q),
               (usual, lambda q: "christmas" not in q), (xmas, lambda q: "christmas" in q), (hung, lambda q: "plugged" in q),
               (lit, lambda q: "christmas" in q and "lights off" not in q), (dead, lambda q: "christmas" in q and "lights off" in q)])


def office(p, accent):
    room(p, "#e9e3d6", "#b98a5e", band=None, planks=True)
    parts = windows(p, (-.75, 2.25, 1.55), 2.5, 1.45)
    shelf(p, (1.55, 2.02, 0), 1.05, 1.95, seed=5, wood=DARKWOOD)
    picture(p, (2.42, 2.24, 1.6), .5, .6, "chart")
    for x, y in ((-1.4, .9), (.6, .9), (-1.4, -1.1), (.6, -1.1)):
        panel_light(p, (x, y, 2.72))
    desk(p, (-1.65, 1.35, 0), 1.2, .55, .60, 0, "#c98d58")
    monitor(p, (-1.65, 1.3, .60), 12)
    chair(p, (-1.65, 1.85, 0), 0, "#3f83e0")
    desk(p, (.42, 1.45, 0), 1.2, .55, .60, 0, "#c98d58")
    monitor(p, (.30, 1.4, .60), -10)
    papers(p, (.78, 1.35, .60))
    plant(p, (-.62, 1.65, 0), 1.35, seed=11)
    plant(p, (1.72, .72, 0), 1.15, pot="#ff9c7a", seed=6)
    rug(p, (0, .1, 0), 2.9, 1.9, ("#efd9b8", "#d9825b"))
    return Place(
        lights=[("AREA", (-1.8, -2.6, 2.5), (0, 0, 1.0), 1.5, 100, "#ffeccf"), ("AREA", (2.0, -2.2, 1.9), (0, 0, .9), 1.8, 28, "#cfe0ff"),
                ("AREA", (-.7, 1.9, 1.8), (0, -.3, .8), 1.7, 62, "#d9edff"), ("AREA", (1.0, 1.2, 2.6), (0, -.1, 1.1), .9, 36, "#fff2df")],
        air=("#e9f1ff", .70),
        marks=MARKS["office"], parts=parts)


SETS = {"callcenter": callcenter, "home": home, "office": office}
