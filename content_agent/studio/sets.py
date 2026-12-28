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
from .shapes import ball, block, channels, clay, empty, fade, material, rgb, ring, rod, turned

FONT = Path(__file__).resolve().parents[2] / "assets" / "fonts" / "Anton-Regular.ttf"
MODELS = Path(__file__).resolve().parents[2] / "assets" / "models"  # furniture other people gave away (LICENSES.md)
WOOD, DARKWOOD, INK, PAPER = "#dca06a", "#8a5a3c", "#262a35", "#fbf8f1"


@dataclass
class Place:
    lights: list = field(default_factory=list)  # (kind, position, aim, size, power, colour)
    air: tuple = ("#cfe3ff", 0.5)  # light from everywhere: colour, strength
    marks: dict = field(default_factory=dict)  # name: (x, y, yaw)
    desk: float = 0.0  # height of the desk in front of the "desk" mark (0 = none)
    parts: list = field(default_factory=list)  # (thing, rule): only there when rule(the scene's state) says so
    outdoors: bool = False  # at night it's dark here (indoors someone switched the lights on)


# ----- helpers -----
def group(name, at=(0, 0, 0), yaw=0.0, parent=None):
    g = empty(name, parent, at)
    g.rotation_euler = (0, 0, math.radians(yaw))
    return g


def dark(color: str, k=.5) -> str:
    """The same colour in the shade."""
    return "#" + "".join(f"{round(x * k):02x}" for x in channels(color))


def text(s, size, color, parent=None, at=(0, 0, 0), depth=0.02, glow=0.0, kind="plastic", tilt=90, edge=""):
    """Solid 3D letters, centred, facing the front. Their sides are darker: seen from below or from the side in the same
    colour, a 6 reads like an 8. (No rounded edges: Blender's grow spikes at the sharp corners of a 4 or a W.)"""
    c = bpy.data.curves.new("text", "FONT")
    c.body, c.size, c.align_x, c.align_y = s, size, "CENTER", "CENTER"
    c.extrude, c.resolution_u, c.space_character = depth / 2, 4, 1.05
    c.font = next((f for f in bpy.data.fonts if f.filepath == str(FONT)), None) or bpy.data.fonts.load(str(FONT))
    o = bpy.data.objects.new("text", c)
    bpy.context.scene.collection.objects.link(o)
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(o)
    o = bpy.data.objects.new("text", me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.clear()
    me.materials.append(material(color, kind, glow))
    me.materials.append(material(edge or dark(color), "matte"))
    for f in me.polygons:
        f.material_index = 0 if f.normal.z > .5 else 1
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


_loaded: dict = {}


def model(p, name, at=(0, 0, 0), size=1.0, yaw=0.0):
    """A ready-made piece of furniture from assets/models ("kitchen/fridge_A"). `size`: one number, or one per direction. Its loose
    parts (a door) stay loose, on their hinges: `piece(g, "door_top")`."""
    g = group(name.rpartition("/")[2], at, yaw, p)
    g.scale = (size,) * 3 if isinstance(size, (int, float)) else size
    if name not in _loaded or not all(_alive(o) for o in _loaded[name]):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(MODELS / f"{name}.gltf"))
        new = [o for o in bpy.data.objects if o not in before]
        for o in new:
            o.rotation_mode = "XYZ"
            for slot in o.material_slots:  # they all share one little picture with colours
                slot.material = _loaded.setdefault("material " + slot.material.name.partition(".")[0], slot.material)
            for c in list(o.users_collection):  # the first one is only there to copy from
                c.objects.unlink(o)
        _loaded[name] = new
    copies = {o: o.copy() for o in _loaded[name]}
    for o, c in copies.items():
        bpy.context.scene.collection.objects.link(c)
        c.parent = copies.get(o.parent, g)
    return g


def _alive(o) -> bool:
    try:
        return bool(o.name)
    except ReferenceError:  # someone emptied the whole scene
        return False


def piece(g, name):
    return next(o for o in _all(g) if name in o.name)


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
    turned("cup", [(0, -.016), (.030, -.016), (.037, -.010), (.040, .004), (.041, .094), (.0395, .098), (.0365, .097), (.035, .090), (.035, .080)], material(color, "gloss"), g)
    turned("coffee", [(.0352, .082), (.034, .0815), (0, .0815)], material("#4a2a18", "gloss"), g)
    ring("handle", .025, .0075, material(color, "gloss"), g, (.040, 0, .042), (-90, 90), 16, 1.15)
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
        block("rail", (w + .10, .13, .06), fr, g, (0, -.01, s * (h / 2 + .02)), .014)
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


def sign(words, color="#ff4d5e", size=.17, most=.72):
    """A floating tag that hangs above someone's head: a price, a battery level, a secret. Never wider than a close-up shows
    (`most`): long words get smaller letters, a long sentence gets two lines."""
    g, words, rows = group("sign"), " ".join(words.split()), 1
    letters = lambda s: text(s, size, "#ffffff", g, (0, -.032, 0), .018, glow=.35, edge=dark(color, .55))
    t = letters(words)
    wide = t.dimensions.x + size * .9
    if most / wide < .62 and " " in words:
        cut = min((i for i, c in enumerate(words) if c == " "), key=lambda i: abs(i - len(words) / 2))
        bpy.data.objects.remove(t)
        t, rows = letters(words[:cut] + "\n" + words[cut + 1:]), 2
        wide = t.dimensions.x + size * .9
    k = min(1.0 if rows == 1 else .68, most / wide)
    high = size * k * (1.65 if rows == 1 else 2.65)
    up = high / 2 - size * .825  # it hangs just above the head, however high it is
    t.scale, t.location = (k, k, 1), (0, -.032, up)
    block("tag", (wide * k, .045, high), material(color, "plastic"), g, (0, 0, up), .045 * max(.7, k), 6)
    ball("tip", (.05, .022, .05), material(color, "plastic"), g, (0, 0, -size * .86))
    g["wide"], g["top"] = wide * k, up + high / 2  # for the camera: how much room it needs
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
    floor_lamp(p, (-2.15, .80, 0))  # in the corner: right behind a head it would be a hat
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
                ("AREA", (.2, 1.5, 2.5), (0, -.1, 1.1), .9, 48, "#ffdcae"), ("POINT", (-2.12, .74, 1.45), None, .12, 18, "#ffc27a")],
        air=("#fff3e6", .66),
        marks=MARKS["home"],
        parts=[(day, lambda q: not q & {"night", "christmas"}), (night, lambda q: bool(q & {"night", "christmas"})), (snow, lambda q: "christmas" in q),
               (usual, lambda q: "christmas" not in q), (xmas, lambda q: "christmas" in q), (hung, lambda q: "plugged" in q),
               (lit, lambda q: "christmas" in q and "lights off" not in q), (dead, lambda q: "christmas" in q and "lights off" in q)])


def kitchen(p, accent):
    """The family's kitchen. States: night, christmas (snow, lights on the wall), lights off, fridge open (full of food), fridge empty (open, and nothing in it)."""
    room(p, "#f7d9a0", "#e9dfcf", band=None, back=2.0)
    for k in range(-5, 6):  # floor tiles, two colours
        for j in range(-6, 4):
            if (k + j) % 2:
                block("tile", (.70, .70, .004), material("#9fcfc4", "plastic"), p, (k * .70, j * .70 - .10, .001), 0)
    day, night, snow = group("day", parent=p), group("night", parent=p), group("snow", parent=p)
    window(day, (-.16, 1.95, 1.62), 1.02, .92, sky=("#7ec8ff", "#e4f6ff"), glow=2.0, city=False)
    for x, r, c in ((-.52, .20, "#5fb87e"), (-.20, .15, "#4ea46d"), (.14, .22, "#66c088")):
        ball("tree", (r, .02, r), material(c, "matte", glow=.7), day, (x, 1.972, 1.10 + r))
    window(night, (-.16, 1.95, 1.62), 1.02, .92, sky=("#20356b", "#5a6fb5"), glow=.9, city=False)
    for k in range(14):
        rng = np.random.default_rng(k)
        ball("flake", .013, material("#ffffff", "matte", glow=2), snow, (-.16 + rng.uniform(-.46, .46), 1.965, 1.62 + rng.uniform(-.40, .40)), 8)
    # along the wall, from left to right: fridge, sink under the window, stove with its hood, and a counter with a cupboard
    unit, y = (.52, .42, .66), 1.57
    fridges = []
    for name in ("closed", "open"):
        g = group(name, parent=p)
        f = model(g, "kitchen/fridge_A", (-1.25, y, 0), (.54, .42, .70))
        fridges.append(g)
    inside = group("food", (-1.25, y, 0), 0, p)
    block("light", (.60, .30, .015), material("#f4fbff", "matte", glow=6), fridges[1], (-1.25, y - .02, 1.535), 0)
    for name, x, z, size, yaw in (("food_ingredient_cheese", -.16, 1.087, .44, 12), ("ketchup", .14, 1.087, .42, 0), ("mustard", .26, 1.087, .42, 0),
                                  ("food_ingredient_ham", -.14, .860, .36, -15), ("jar_A_medium", .20, .702, .42, 0),
                                  ("food_ingredient_lettuce", -.17, .182, .40, 0), ("food_ingredient_carrot", .17, .398, .36, 60)):
        model(inside, f"kitchen/{name}", (x, -.06, z), size, yaw)
    piece(f, "door_top").rotation_euler.z += math.radians(112)
    piece(f, "door_bottom").rotation_euler.z += math.radians(104)
    model(p, "kitchen/kitchencounter_sink_backsplash", (-.16, y, 0), unit)
    model(p, "kitchen/stove_multi", (.90, y, 0), (.52, .42, .55))
    model(p, "kitchen/extractorhood", (.90, 1.99, .52), (.50, .34, .52))
    model(p, "kitchen/kitchencounter_straight_A_backsplash", (1.95, y, 0), unit)
    model(p, "kitchen/kitchencabinet", (1.95, 1.99, .46), (.52, .34, .52))
    model(p, "kitchen/kitchencounter_straight_B_backsplash", (-2.34, y, 0), unit)
    model(p, "kitchen/kitchencabinet", (-2.34, 1.99, .46), (.52, .34, .52))
    for name, x, dy, z, size, yaw in (("pan_A", .68, .10, .67, .36, 200), ("pot_A", 1.12, .10, .67, .36, 0), ("dishrack_plates", -.50, .06, .66, .30, 0), ("papertowel", .24, .16, .66, .36, 0),
                                      ("cuttingboard", 1.78, -.12, .66, .40, 8), ("food_ingredient_tomato", 1.70, -.12, .72, .34, 0), ("food_ingredient_lettuce", 1.98, -.08, .72, .30, 0),
                                      ("jar_A_medium", 2.22, .14, .66, .42, 0), ("jar_B_medium", 2.02, .16, .66, .42, 0), ("jar_C_small", -2.10, .12, .66, .42, 0)):
        model(p, f"kitchen/{name}", (x, y + dy, z), size, yaw)
    # where they eat
    model(p, "kitchen/table_round_A_small", (1.56, .42, 0), (.62, .62, .58))
    model(p, "kitchen/chair_A", (2.14, .56, 0), .62, 70)
    model(p, "kitchen/chair_A", (1.66, 1.02, 0), .62, 6)
    for name, x, yy, size in (("food_dinner", 1.44, .26, .30), ("ketchup", 1.76, .50, .30), ("mustard", 1.66, .62, .30), ("bowl", 1.40, .64, .22)):
        model(p, f"kitchen/{name}", (x, yy, .58), size)
    clock(p, (-1.25, 1.94, 2.30), .15)
    lights = garland(group("lights", parent=p), (-2.6, 1.90, 2.42), (2.6, 1.90, 2.42), 34, .12)
    return Place(
        lights=[("AREA", (-1.8, -2.5, 2.3), (0, 0, 1.0), 1.4, 90, "#ffeeda"), ("AREA", (2.0, -2.0, 1.7), (0, 0, .9), 1.8, 26, "#d5e4ff"),
                ("AREA", (.2, 1.2, 2.55), (0, -.1, 1.0), .9, 48, "#fff0d4"), ("POINT", (.90, 1.35, 1.40), None, .10, 6, "#ffd9a0")],
        air=("#fffaf0", .66),
        marks=MARKS["kitchen"],
        parts=[(day, lambda q: not q & {"night", "christmas"}), (night, lambda q: bool(q & {"night", "christmas"})), (snow, lambda q: "christmas" in q),
               (lights, lambda q: "christmas" in q), (fridges[0], lambda q: not q & {"fridge open", "fridge empty"}), (fridges[1], lambda q: bool(q & {"fridge open", "fridge empty"})),
               (inside, lambda q: "fridge open" in q and "fridge empty" not in q)])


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


# ----- outside and out and about -----
def car(p, at, yaw=0, color="#e23b3b"):
    """A small cartoon car, seen from its side when yaw is 0."""
    g = group("car", at, yaw, p)
    m, glass, dark = material(color, "gloss", **{"Roughness": .16}), material("#23324d", "gloss"), material("#23262f", "matte")
    block("body", (2.05, .88, .40), m, g, (0, 0, .40), .15, 6)
    block("cabin", (1.16, .78, .42), m, g, (-.06, 0, .74), .16, 6, taper=(1.12, .84))
    for s in (-1, 1):
        block("glass", (.44, .80, .24), glass, g, (-.06 + s * .245, 0, .755), .05, 5)
        block("bumper", (.10, .80, .11), material("#e9ebef", "metal"), g, (s * 1.0, 0, .28), .04)
        ball("lamp", (.05, .09, .09), material("#fff3c4" if s < 0 else "#ff5a4a", "gloss", glow=1.2), g, (s * .985, -.28, .45))
        for y in (-.40, .40):
            rod("tyre", (s * .62, y - .07, .20), (s * .62, y + .07, .20), .20, dark, g, segs=28)
            rod("cap", (s * .62, y - .10 * (1 if y < 0 else -1), .20), (s * .62, y - .085 * (1 if y < 0 else -1), .20), .095, material("#dfe3ea", "metal"), g)
    block("handle", (.13, .02, .03), material("#e9ebef", "metal"), g, (.02, -.445, .52), .01)
    return fuse(g)


def street_lamp(p, at, h=2.35, side=1):
    g = group("streetlamp", at, 0, p)
    m = material("#2f3a4a", "metal", **{"Metallic": .3})
    rod("foot", (0, 0, 0), (0, 0, .16), .075, m, g)
    rod("pole", (0, 0, .1), (0, 0, h), .035, m, g)
    rod("arm", (0, 0, h), (side * .42, 0, h + .05), .026, m, g)
    ball("shade", (.15, .12, .075), m, g, (side * .44, 0, h + .02))
    ball("bulb", (.115, .09, .05), material("#fff0c9", "matte", glow=2.5), g, (side * .44, 0, h - .03))
    return fuse(g)


def street_tree(p, at, size=1.0, seed=3):
    g = group("tree", at, 0, p)
    rng = np.random.default_rng(seed)
    rod("trunk", (0, 0, 0), (.03 * size, 0, 1.25 * size), .075 * size, material("#8a5f3e", "matte"), g, r2=.05 * size)
    blobs = [(rng.uniform(-.34, .34) * size, rng.uniform(-.25, .25) * size, (1.55 + rng.uniform(-.22, .42)) * size, rng.uniform(.24, .36) * size) for _ in range(12)]
    clay("leaves", blobs, material("#58b368", "matte"), g, voxel=.045, smooth=8)
    block("planter", (.66 * size, .66 * size, .16), material("#c9c2b4", "matte"), g, (0, 0, .08), .03)
    return fuse(g)


def shopfront(p, evening, x, w, h, wall, awning, words, y=4.4, seed=1):
    """One building across the street: a shop below, windows above. evening: gets the lights that are on at night."""
    g, on = group("building", (x, y, 0), 0, p), group("on", (x, y, 0), 0, evening)
    rng = np.random.default_rng(seed)
    block("wall", (w - .03, .6, h), material(wall, "matte"), g, (0, .3, h / 2), .03)
    block("cornice", (w + .04, .70, .12), material("#fff7e8", "matte"), g, (0, .28, h), .03)
    block("glass", (w * .56, .04, .95), material("#9fd6f2", "gloss", glow=.25), g, (-w * .16, -.02, .72), .02)
    block("rim", (w * .60, .03, 1.03), material("#fff7e8", "plastic"), g, (-w * .16, 0, .72), .02)
    block("door", (w * .22, .05, 1.18), material(awning, "plastic"), g, (w * .30, -.02, .60), .02)
    block("pane", (w * .13, .02, .55), material("#bfe6f7", "gloss", glow=.2), g, (w * .30, -.055, .82), .02)
    block("light", (w * .55, .02, .93), material("#ffdf9c", "matte", glow=1.3), on, (-w * .16, -.045, .72), .02)
    block("light", (w * .125, .02, .54), material("#ffdf9c", "matte", glow=1.3), on, (w * .30, -.07, .82), .02)
    n = 7
    for k in range(n):  # a striped awning
        o = block("stripe", (w * .92 / n + .002, .52, .035), material((awning, "#ffffff")[k % 2], "cloth"), g, (-w * .46 + (k + .5) * w * .92 / n, -.24, 1.42), .008, 2)
        o.rotation_euler = (math.radians(24), 0, 0)
    block("board", (w * .72, .05, .30), material(awning, "plastic"), g, (0, -.02, 1.78), .03)
    text(words, .23, "#ffffff", g, (0, -.05, 1.78), .015, glow=.8, edge=dark(awning, .55))
    for z in np.arange(2.25, h - .35, .85):
        for k in (-1, 1):
            block("window", (w * .24, .04, .50), material("#a9d3ee", "gloss", glow=.15), g, (k * w * .22, -.02, z), .02)
            block("light", (w * .235, .02, .49), material("#ffd98a", "matte", glow=1.5) if rng.random() < .6 else material("#1f2a4d", "gloss"), on, (k * w * .22, -.045, z), .02)
            block("sill", (w * .29, .09, .05), material("#fff7e8", "matte"), g, (k * w * .22, -.04, z - .29), .01)
    return fuse(g)


def sky(p, day, y=9.0):
    """What's behind everything outside: blue with soft clouds, or stars and a moon."""
    g = group("sky", (0, y, 0), 0, p)
    low, high = ("#eaf7ff", "#6fbfff") if day else ("#4a5aa0", "#0f1738")
    block("air", (26, .05, 11), fade(low, high, 7.5, 1.0 if day else .55), g, (0, 0, 5.5), 0)
    rng = np.random.default_rng(4)
    if day:
        for x, z, k in ((-3.4, 5.4, 1.0), (.8, 6.3, 1.25), (4.2, 5.0, .9)):
            for _ in range(7):
                ball("cloud", (rng.uniform(.35, .62) * k, .10, rng.uniform(.22, .36) * k), material("#ffffff", "matte", glow=1.15), g, (x + rng.uniform(-.8, .8) * k, -.3, z + rng.uniform(-.12, .2) * k), 16)
    else:
        ball("moon", (.42, .05, .42), material("#fff6d8", "matte", glow=2.2), g, (-2.6, -.3, 6.1))
        for _ in range(40):
            ball("star", rng.uniform(.015, .035), material("#ffffff", "matte", glow=2), g, (rng.uniform(-6, 6), -.3, rng.uniform(3.6, 8.4)), 6)
    return fuse(g)


def street(p, accent):
    """The pavement of a sunny shopping street; shops and a parked car on the other side."""
    day, night, evening = sky(p, True), sky(p, False), group("evening", parent=p)
    block("pavement", (14, 4.4, .12), material("#e3d9c8", "matte"), p, (0, -1.15, -.06), 0)
    for k in range(-6, 7):
        block("gap", (.012, 4.4, .002), material("#c9bda8", "matte"), p, (k * .8 + .3, -1.15, .001), 0)
    for k in range(5):
        block("gap", (14, .012, .002), material("#c9bda8", "matte"), p, (0, -3.0 + k * .9, .001), 0)
    block("kerb", (14, .16, .14), material("#f4eee2", "matte"), p, (0, 1.02, -.03), .03)
    block("road", (16, 2.7, .05), material("#5d6472", "matte"), p, (0, 2.42, -.13), 0)
    for k in range(-4, 5):
        block("line", (.72, .09, .004), material("#ffffff", "matte"), p, (k * 1.45, 2.35, -.102), 0)
    block("far", (16, .9, .12), material("#e3d9c8", "matte"), p, (0, 4.1, -.06), .02)
    for x, w, h, wall, col, words in ((-3.5, 1.9, 3.4, "#f2b8a0", "#3f83e0", "BOOKS"), (-1.62, 1.8, 2.9, "#f7d98b", "#e4574c", "COFFEE"), (.22, 1.8, 3.6, "#a9d8c8", "#8a63d8", "PIZZA"),
                                      (2.08, 1.85, 3.0, "#f3a7b5", "#2f9e78", "PHONES"), (3.95, 1.8, 3.5, "#b9c6ee", "#ef8b45", "BANK")):
        shopfront(p, evening, x, w, h, wall, col, words, seed=int(w * h * 10))
    car(p, (1.15, 1.72, -.10), 0, "#e23b3b")
    car(p, (-2.45, 3.05, -.10), 180, "#3f83e0")
    street_lamp(p, (-2.15, .98, 0))  # behind the bench, never right behind a head
    street_tree(p, (1.95, .72, 0), 1.05)
    bench = group("bench", (-1.95, .62, 0), 0, p)
    for k in range(3):
        block("slat", (.95, .09, .035), material("#c98d58", "matte"), bench, (0, -.14 + k * .115, .36), .010)
        block("slat", (.95, .03, .09), material("#c98d58", "matte"), bench, (0, .20, .48 + k * .12), .010)
    for x in (-.38, .38):
        rod("leg", (x, -.1, 0), (x, -.1, .34), .022, material("#2f3a4a", "metal"), bench)
        rod("leg", (x, .2, 0), (x, .2, .75), .022, material("#2f3a4a", "metal"), bench)
    dark = {"night", "christmas"}
    return Place(
        lights=[("SUN", (-3, -4, 5), (0, 0, 0), .12, 2.6, "#fff1d8"), ("AREA", (-1.8, -2.6, 2.5), (0, 0, 1.0), 1.5, 52, "#ffeed6"),
                ("AREA", (2.0, -2.2, 1.9), (0, 0, .9), 1.8, 22, "#cfe4ff"), ("AREA", (.8, 1.0, 2.5), (0, -.1, 1.1), .9, 30, "#fff4e0"),
                ("POINT", (-1.35, .70, 2.20), None, .10, 38, "#ffd9a0")],
        air=("#d9ecff", .95), marks=MARKS["street"], outdoors=True,
        parts=[(day, lambda q: not q & dark), (night, lambda q: bool(q & dark)), (evening, lambda q: bool(q & dark))])


def goods(p, at, w=1.5, rows=4, h=1.72, yaw=0, seed=1):
    """A supermarket shelf, fully stocked."""
    g = group("goods", at, yaw, p)
    rng, frame = np.random.default_rng(seed), material("#eef1f5", "plastic")
    block("rear", (w, .04, h), material("#dfe5ec", "matte"), g, (0, .20, h / 2), .01)
    for s in (-1, 1):
        block("side", (.035, .42, h), frame, g, (s * w / 2, 0, h / 2), .01)
    colors = ("#ff5a4a", "#ffc83d", "#3f83e0", "#46b978", "#ff8ab0", "#8a63d8", "#ff9142", "#35b7c9")
    for r in range(rows):
        z = .10 + r * (h - .12) / rows
        block("board", (w, .42, .035), frame, g, (0, 0, z), .008)
        block("price", (w - .02, .012, .05), material("#ffd84d", "plastic"), g, (0, -.215, z), .004)
        x = -w / 2 + .07
        while x < w / 2 - .10:  # the same thing a few times in a row, like in a real shop
            kind, c, n = rng.integers(3), material(str(rng.choice(colors)), "plastic"), int(rng.integers(2, 5))
            t, hh = (.095, rng.uniform(.17, .25)) if kind == 0 else (.082, .15) if kind == 1 else (.080, .23)
            for _ in range(n):
                if x > w / 2 - .10:
                    break
                if kind == 0:
                    block("box", (t - .006, .15, hh), c, g, (x + t / 2, -.06, z + .02 + hh / 2), .008, 2)
                    block("label", (t - .03, .004, hh * .4), material("#ffffff", "matte"), g, (x + t / 2, -.137, z + .02 + hh * .55), 0)
                elif kind == 1:
                    rod("can", (x + t / 2, -.08, z + .035), (x + t / 2, -.08, z + hh), .036, c, g, segs=14)
                else:
                    rod("bottle", (x + t / 2, -.08, z + .04), (x + t / 2, -.08, z + .15), .034, c, g, segs=14)
                    rod("neck", (x + t / 2, -.08, z + .15), (x + t / 2, -.08, z + hh), .014, material("#ffffff", "plastic"), g, segs=10)
                x += t + .004
            x += .012
    block("top", (w, .42, .035), frame, g, (0, 0, h), .008)
    return fuse(g)


def cart(p, at, yaw=0):
    g = group("cart", at, yaw, p)
    m = material("#aab3c0", "metal")
    for z, a, b in ((.42, .23, .36), (.56, .25, .39), (.70, .27, .42)):
        pts = [(-a, -b * .6, z), (a, -b * .6, z), (a, b * .8, z), (-a, b * .8, z)]
        for q, r in zip(pts, pts[1:] + pts[:1]):
            rod("wire", q, r, .010, m, g, segs=8)
    for k in np.linspace(-1, 1, 6):
        for y in (-.24, .31):
            rod("wire", (k * .22, y * .9, .42), (k * .26, y, .70), .006, m, g, segs=6)
    rod("handle", (-.27, .42, .80), (.27, .42, .80), .020, material("#e4574c", "plastic"), g)
    for x in (-1, 1):
        rod("post", (x * .26, .33, .70), (x * .27, .42, .80), .010, m, g)
        for y in (-.2, .26):
            rod("leg", (x * .20, y, .42), (x * .20, y, .10), .011, m, g, segs=8)
            ball("wheel", (.02, .05, .05), material("#23262f", "matte"), g, (x * .20, y, .05), 14)
    block("bag", (.22, .18, .26), material("#d9a86c", "matte"), g, (-.08, .02, .58), .02)
    rod("bread", (-.02, 0, .60), (.10, .06, .94), .038, material("#e2a35c", "matte"), g)
    ball("melon", .11, material("#4bb27a", "plastic"), g, (.12, -.08, .55))
    return fuse(g)


def store(p, accent):
    """A supermarket aisle."""
    room(p, "#f4f0e6", "#dfe6ea", band="#46b978", tiles=True)
    for x in (-3, -2, -1, 0, 1, 2, 3):
        block("gap", (.010, 8, .002), material("#c5ced6", "matte"), p, (x * .8, -1.4, .001), 0)
    for k in range(9):
        block("gap", (7, .010, .002), material("#c5ced6", "matte"), p, (0, 2.0 - k * .8, .001), 0)
    for k, x in enumerate((-2.35, -.78, .79, 2.36)):
        goods(p, (x, 1.95, 0), 1.52, 4, 1.62, 0, seed=k + 3)
    goods(p, (-2.05, .55, 0), 1.5, 4, 1.45, 62, seed=11)
    goods(p, (2.15, .45, 0), 1.5, 4, 1.45, -62, seed=12)
    for x, words, c in ((-.9, "SNACKS", "#3f83e0"), (1.0, "SALE -50%", "#ff4d5e")):
        g = group("hanging", (x, 1.35, 2.12), 0, p)
        block("sign", (1.22, .05, .36), material(c, "plastic"), g, (0, 0, 0), .05, 5)
        text(words, .22, "#ffffff", g, (0, -.035, 0), .018, glow=.35, edge=dark(c, .55))
        for k in (-.5, .5):
            rod("wire", (k, 0, .17), (k, 0, .62), .002, material("#c9cdd4", "matte"), g, segs=6)
    cart(p, (1.28, .42, 0), -24)
    for x, y in ((-1.6, .8), (0, .8), (1.6, .8), (-1.6, -1.0), (0, -1.0), (1.6, -1.0)):
        panel_light(p, (x, y, 2.72))
    return Place(
        lights=[("AREA", (-1.7, -2.6, 2.55), (0, 0, 1.0), 1.5, 95, "#fff3e2"), ("AREA", (1.9, -2.2, 2.0), (0, 0, .9), 1.8, 30, "#dbe9ff"),
                ("AREA", (0, 1.0, 2.6), (0, 1.8, .8), 1.6, 40, "#ffffff"), ("AREA", (.8, 1.0, 2.6), (0, -.1, 1.1), .9, 38, "#ffffff")],
        air=("#f2f7ff", .74), marks=MARKS["store"])


def stage(p, accent):
    """A small theatre stage: red curtain, wooden floor, a microphone, warm bulbs."""
    block("floor", (9, 6, .10), material("#a8693f", "plastic", **{"Roughness": .38}), p, (0, -.6, -.05), 0)
    for k in range(20):
        block("gap", (.008, 6, .002), material("#7d4a2a", "matte"), p, (-3.8 + k * .4, -.6, .001), 0)
    folds, deep = group("curtain", parent=p), group("deep", parent=p)
    for k in range(46):
        x = -3.4 + k * .15
        rod("fold", (x, 1.75 + .05 * (k % 2), .02), (x, 1.75 + .05 * (k % 2), 4.6), .098, material("#8f1a2e" if k % 2 else "#a82138", "cloth"), folds, segs=14)
    fuse(folds)
    for s in (-1, 1):  # the side curtains, tied back
        for k in range(6):
            x = s * (1.55 + k * .13)
            rod("fold", (x, 1.15 - .02 * k, .02), (x + s * .05, 1.15 - .02 * k, 4.6), .092, material("#7d1527" if k % 2 else "#94192f", "cloth"), deep, segs=14)
    fuse(deep)
    block("valance", (4.6, .16, .42), material("#6f1022", "cloth"), p, (0, 1.10, 2.62), .06)
    for k in range(17):
        ball("bulb", .045, material("#ffd9a0", "matte", glow=3.2), p, (-2.0 + k * .25, 1.0, 2.44 + .03 * (k % 2)), 14)
    stand = group("mic", (.02, -.42, 0), 0, p)
    metal = material("#c9ced8", "metal")
    ball("base", (.12, .12, .022), material("#2b2f3a", "metal"), stand, (0, 0, .015))
    rod("pole", (.0, 0, .02), (.0, 0, .66), .012, metal, stand)
    rod("mic", (0, .01, .66), (0, .05, .73), .020, material("#2b2f3a", "plastic"), stand)
    ball("head", .034, metal, stand, (0, .06, .755))
    stool = group("stool", (1.05, .62, 0), 0, p)
    ball("seat", (.18, .18, .035), material("#dca06a", "plastic"), stool, (0, 0, .52))
    for a in range(4):
        q = math.radians(45 + a * 90)
        rod("leg", (math.cos(q) * .16, math.sin(q) * .16, .01), (math.cos(q) * .10, math.sin(q) * .10, .50), .016, material(DARKWOOD, "matte"), stool)
    rod("glass", (.02, 0, .56), (.02, 0, .66), .034, material("#bfe6f7", "gloss"), stool)
    return Place(
        lights=[("AREA", (-1.5, -2.7, 2.7), (0, 0, 1.0), 1.0, 112, "#fff0dc"), ("AREA", (2.1, -1.9, 2.1), (0, 0, .9), 1.4, 26, "#cfe0ff"),
                ("AREA", (.5, 1.0, 2.7), (0, -.1, 1.1), .8, 62, "#ffe2b8"), ("AREA", (0, .6, 2.7), (0, 1.8, 1.2), 1.4, 22, "#ffb8a8")],
        air=("#eef0ff", .50), marks=MARKS["stage"])


SETS = {"callcenter": callcenter, "home": home, "kitchen": kitchen, "office": office, "street": street, "store": store, "stage": stage}
