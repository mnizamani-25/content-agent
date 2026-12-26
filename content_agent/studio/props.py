"""The things a joke is about: a duck, a parcel, a heap of money, a robot vacuum. Runs inside Blender's Python.

Same rounded toy shapes as the cast and the rooms. Every thing is built facing the front, at any size: make() brings it to
the size it needs and melts it into one object. After a colon a script can say what's written on it or its colour:
"box:FRAGILE", "duck:#ff5aa0". What isn't here, a script can build itself from simple parts (`things`).
The names and how big they are on the floor are in things.py.
"""
from __future__ import annotations

import math
import re

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import machines, sets, shapes
from .sets import text
from .shapes import ball, block, clay, empty, material, ring, rod, turned

INK, CREAM, GOLD, WHITE = "#22252f", "#fff4e0", "#ffc53a", "#fbfbf8"


def _eyes(g, x, y, z, r=.020):
    """Two shiny beads."""
    for s in (-1, 1):
        ball("eye", (r, r * .7, r * 1.15), material(INK, "gloss"), g, (s * x, y, z), 16)
        ball("spark", r * .32, material("#ffffff", "matte", glow=1.5), g, (s * x - r * .3, y - r * .62, z + r * .45), 8)


def _disc(g, r, deep, stuff, at, facing=True, segs=40):
    """A flat round piece: facing us, or lying down."""
    b = min(deep * .35, r * .2)
    o = turned("disc", [(0, -deep / 2), (r - b, -deep / 2), (r, -deep / 2 + b), (r, deep / 2 - b), (r - b, deep / 2), (0, deep / 2)], stuff, g, at, segs)
    if facing:
        o.rotation_euler = (math.pi / 2, 0, 0)
    return o


def _band(g, line, wide, stuff, thick=.006):
    """A strip of paper that follows a line [(y, z)], `wide` from left to right."""
    import bmesh

    bm, rows = bmesh.new(), []
    p = np.array(line, float)
    way = np.gradient(p, axis=0)
    way /= np.maximum(1e-9, np.linalg.norm(way, axis=1))[:, None]
    for (y, z), (dy, dz) in zip(p, way):
        n = (-dz * thick / 2, dy * thick / 2)
        rows.append([bm.verts.new((sx * wide / 2, y + s * n[0], z + s * n[1])) for s, sx in ((1, -1), (1, 1), (-1, 1), (-1, -1))])
    for a, b in zip(rows, rows[1:]):
        for i in range(4):
            bm.faces.new((a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]))
    bm.faces.new(rows[0])
    bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return shapes._finish("paper", bm, stuff, g, (0, 0, 0))


def _words(g, words, size, color, at, depth=.006, wide=None, **k):
    """Letters on a thing, made smaller until they fit."""
    t = text(words, size, color, g, at, depth, **k)
    bpy.context.view_layer.update()
    if wide and t.dimensions.x > wide:
        t.scale = (wide / t.dimensions.x,) * 3
    return t


# ----- for the office and the internet -----
def box(g, say, c):
    tan = material(c or "#c98f56", "matte")
    block("box", (.42, .36, .32), tan, g, (0, 0, .16), .010)
    block("tape", (.075, .366, .326), material("#efd3a4", "plastic"), g, (0, 0, .16), .008)
    if say:
        block("label", (.36, .006, .13), material(WHITE, "matte"), g, (0, -.183, .16), .003)
        _words(g, say, .10, "#d3261f", (0, -.188, .16), .004, .32, kind="matte")
    else:
        block("label", (.13, .004, .085), material(WHITE, "matte"), g, (.115, -.182, .20), .002)
        for k in range(3):
            block("line", (.09 - .02 * k, .003, .008), material(INK, "matte"), g, (.105 - .01 * k, -.185, .222 - .020 * k), 0)
    for s in (-1, 1):
        block("flap", (.20, .18, .008), tan, g, (0, s * .092, .323), .003).rotation_euler = (s * .05, 0, 0)


def laptop(g, say, c):
    grey = material(c or "#c3c9d4", "plastic")
    block("base", (.36, .25, .020), grey, g, (0, -.06, .010), .009)
    block("keys", (.31, .12, .006), material(INK, "matte"), g, (0, -.035, .021), .003)
    block("pad", (.10, .055, .004), material("#aab1bd", "plastic"), g, (0, -.135, .021), .002)
    lid = empty("lid", g, (0, .062, .018))
    lid.rotation_euler = (math.radians(-13), 0, 0)
    block("lid", (.36, .014, .245), grey, lid, (0, .004, .125), .007)
    block("screen", (.335, .004, .215), material("#2f7bff" if not say else "#d92f3a" if say.upper() in ("ERROR", "HACKED", "FAILED", "404") else "#1d2b52", "matte", glow=1.1), lid, (0, -.005, .127), 0)
    if say:
        _words(lid, say, .085, "#ffffff", (0, -.009, .127), .003, .29, glow=2.2, kind="matte")
    else:
        for k, (w, x) in enumerate(((.16, -.06), (.24, -.02), (.20, -.04), (.12, -.08))):
            block("line", (w, .003, .016), material("#ffffff", "matte", glow=2.0), lid, (x, -.008, .185 - .036 * k), 0)


def printer(g, say, c):
    body = material(c or "#e9ecf2", "plastic")
    block("body", (.44, .34, .20), body, g, (0, 0, .10), .030)
    block("top", (.40, .28, .03), material("#4a5262", "plastic"), g, (0, .01, .205), .012)
    block("slot", (.32, .02, .030), material("#14161c", "matte"), g, (0, -.166, .10), .004)
    paper = material(WHITE, "matte")
    _band(g, [(-.13, .10), (-.18, .098), (-.24, .088), (-.29, .066), (-.32, .034)], .26, paper)
    _band(g, [(.10, .20), (.13, .28), (.16, .36), (.19, .43)], .26, paper)
    ball("light", .012, material("#ff3127" if say else "#38e07b", "matte", glow=3), g, (.17, -.165, .175), 12)
    block("screen", (.10, .006, .035), material("#59b4ff", "matte", glow=1), g, (.08, -.170, .172), .002)


def router(g, say, c):
    block("body", (.32, .20, .045), material(c or INK, "plastic"), g, (0, 0, .03), .018)
    for x in (-.13, -.045, .045, .13):
        rod("antenna", (x, .085, .05), (x * 1.25, .11, .27), .010, material(c or INK, "plastic"), g, .007)
    for k in range(5):
        ball("light", .009, material("#38e07b" if not say else "#ff3127", "matte", glow=4), g, (-.08 + .04 * k, -.100, .034), 10)


def speaker(g, say, c):
    turned("body", [(0, 0), (.092, 0), (.108, .012), (.112, .05), (.112, .20), (.104, .225), (.085, .235), (0, .235)], material(c or "#59627a", "cloth"), g)
    o = ring("light", .088, .009, material("#36c8ff", "matte", glow=4), g, (0, 0, .234))
    o.rotation_euler = (math.pi / 2, 0, 0)
    for k in range(3):  # its "thinking" lights, at the front
        ball("dot", .010, material("#36c8ff", "matte", glow=4), g, (-.034 + .034 * k, -.110, .19), 10)


def server(g, say, c):
    dark = material(c or "#2b3040", "plastic")
    block("rack", (.52, .46, 1.30), dark, g, (0, 0, .65), .022)
    rng = np.random.default_rng(4)
    for k in range(8):
        z = .13 + k * .148
        block("unit", (.45, .02, .120), material("#3b4358", "plastic"), g, (0, -.228, z), .008)
        for q in range(6):
            ball("light", .010, material(str(rng.choice(["#38e07b", "#38e07b", "#36c8ff", "#ff9a2e"])), "matte", glow=4), g, (-.185 + .030 * q, -.242, z + .022), 8)
        for q in range(7):
            block("vent", (.012, .006, .060), material("#1b1f2b", "matte"), g, (.045 + .024 * q, -.240, z), 0)


def chip(g, say, c):
    lean = empty("lean", g, (0, 0, .15))
    lean.rotation_euler = (math.radians(-18), 0, 0)
    gold = material(GOLD, "metal")
    for k in range(6):
        q = -.095 + .038 * k
        for x, z, s in ((q, 0, (.014, .012, .30)), (0, q, (.30, .012, .014))):
            block("pin", s, gold, lean, (x, .006, z), .003)
    block("chip", (.24, .034, .24), material(c or "#20263a", "plastic"), lean, (0, 0, 0), .012)
    block("edge", (.18, .004, .18), material("#39435f", "plastic"), lean, (0, -.0175, 0), .002)
    _words(lean, say or "AI", .12, "#7fe3ff", (0, -.021, 0), .004, .16, glow=1.6)


def brain(g, say, c):
    pink = material(c or "#ff9fb2", "plastic")
    rng = np.random.default_rng(7)
    for s in (-1, 1):
        blobs = [(s * .050, 0, .15, (.076, .13, .10))]
        for k in range(26):  # folds
            a, b = rng.uniform(0, 2 * math.pi), rng.uniform(-.5, 1.25)
            blobs.append((s * (.050 + .074 * math.cos(b) * abs(math.cos(a))), .128 * math.cos(b) * math.sin(a), .15 + .098 * math.sin(b), .027))
        clay("half", blobs, pink, g, voxel=.009, smooth=3)
    clay("stem", [(0, .05, .05, (.05, .05, .05)), (0, .06, .02, .03)], material("#f08aa0", "plastic"), g, voxel=.012)


def camera(g, say, c):
    block("body", (.32, .13, .20), material(c or "#2f3646", "plastic"), g, (0, 0, .10), .025)
    block("grip", (.33, .132, .055), material("#e9ecf2", "plastic"), g, (0, 0, .175), .018)
    block("top", (.10, .09, .04), material("#2f3646", "plastic"), g, (0, 0, .215), .012)
    for r, y, col, kind in ((.080, -.075, INK, "plastic"), (.066, -.105, "#59627a", "plastic"), (.050, -.122, "#16305c", "gloss")):
        _disc(g, r, .05, material(col, kind), (0, y, .095))
    ball("glint", .012, material("#ffffff", "matte", glow=1.5), g, (-.018, -.150, .115), 10)
    block("flash", (.055, .010, .030), material("#fff7d8", "matte", glow=1.2), g, (.115, -.066, .178), .004)


def drone(g, say, c):
    body = material(c or "#e9ecf2", "plastic")
    ball("body", (.10, .13, .055), body, g, (0, 0, .13))
    ball("eye", .030, material("#16305c", "gloss"), g, (0, -.125, .115), 20)
    for x in (-1, 1):
        for y in (-1, 1):
            rod("arm", (x * .05, y * .05, .135), (x * .20, y * .16, .15), .013, material("#59627a", "plastic"), g)
            rod("motor", (x * .20, y * .16, .14), (x * .20, y * .16, .18), .020, material(INK, "plastic"), g)
            for a in (.5, .5 + math.pi):
                block("blade", (.13, .024, .005), material("#8fd0ff", "plastic"), g, (x * .20 + .06 * math.cos(a + x + y), y * .16 + .06 * math.sin(a + x + y), .192), .002).rotation_euler = (0, 0, a + x + y)
        rod("foot", (x * .07, -.09, .01), (x * .07, .09, .01), .010, material("#59627a", "plastic"), g)
        for y in (-.05, .05):
            rod("leg", (x * .055, y, .10), (x * .07, y, .01), .008, material("#59627a", "plastic"), g)


def controller(g, say, c):
    lean = empty("lean", g, (0, 0, .10))
    lean.rotation_euler = (math.radians(35), 0, 0)
    clay("body", [(0, 0, 0, (.12, .075, .032)), *[(s * .115, -.01, 0, (.062, .066, .034)) for s in (-1, 1)], *[(s * .140, -.085, -.008, (.036, .062, .032)) for s in (-1, 1)]], material(c or "#5a66ff", "plastic"), lean, voxel=.010)
    for x, y in ((-.055, -.030), (.055, -.030)):
        rod("stick", (x, y, .02), (x, y, .050), .012, material(INK, "plastic"), lean)
        ball("knob", (.024, .024, .010), material(INK, "plastic"), lean, (x, y, .054), 16)
    for dx, dy, col in ((0, .024, "#ffd24a"), (.024, 0, "#ff4d5e"), (0, -.024, "#38c172"), (-.024, 0, "#59b4ff")):
        ball("button", (.012, .012, .008), material(col, "plastic"), lean, (.118 + dx, .012 + dy, .036), 12)
    block("cross", (.055, .018, .012), material(INK, "plastic"), lean, (-.118, .012, .034), .004)
    block("cross", (.018, .055, .012), material(INK, "plastic"), lean, (-.118, .012, .034), .004)


def battery(g, say, c):
    turned("body", [(0, 0), (.066, 0), (.070, .006), (.070, .22), (.066, .226), (0, .226)], material(c or "#2b3040", "plastic"), g)
    turned("cap", [(0, .16), (.0712, .16), (.0712, .222), (.066, .228), (0, .228)], material("#e08a3c", "metal"), g)
    turned("tip", [(0, .22), (.024, .22), (.026, .224), (.026, .246), (.022, .250), (0, .250)], material("#d9dde5", "metal"), g)
    if say:
        _words(g, say, .06, "#ffffff", (0, -.072, .09), .006, .11)
    else:  # a bolt
        for x, z, a in ((.006, .105, .45), (-.006, .070, .45)):
            block("bolt", (.022, .006, .058), material(GOLD, "matte", glow=.6), g, (x, -.071, z), .002).rotation_euler = (0, a, 0)


def bulb(g, say, c):
    turned("glass", [(0, .085), (.036, .085), (.042, .11), (.070, .150), (.092, .195), (.094, .235), (.078, .280), (.044, .308), (0, .318)], material(c or "#ffe071", "matte", glow=1.7), g)
    turned("base", [(0, 0), (.016, 0), (.030, .012), (.037, .020), (.034, .030), (.038, .040), (.034, .050), (.038, .060), (.034, .070), (.038, .090), (0, .090)], material("#c3c9d4", "metal"), g)


# ----- money -----
def money(g, say, c):
    green, light = material(c or "#4fae6c", "matte"), material("#d8f3dc", "matte")

    def bundle(at, lean=0.0, yaw=0.0):
        b = empty("bundle", g, at)
        b.rotation_euler = (lean, 0, yaw)
        block("notes", (.30, .15, .075), green, b, (0, 0, 0), .006)
        for k in (-1, 1):
            block("edge", (.303, .152, .010), light, b, (0, 0, k * .018), 0)
        block("face", (.26, .115, .004), light, b, (0, 0, .037), .002)
        block("band", (.075, .156, .081), material("#fff4e0", "matte"), b, (0, 0, 0), .004)
        t = _words(b, say or "$", .085, "#2f7d4c", (0, 0, .042), .004, .07, tilt=0)
        t.rotation_euler = (0, 0, 0)

    bundle((-.10, .09, .038), 0, .10)
    bundle((.17, .10, .038), 0, -.12)
    bundle((.03, .10, .114), 0, .05)
    bundle((.02, -.055, .085), math.radians(62), .05)


def cash(g, say, c):
    """One bundle, for heaps."""
    green, light = material(c or "#4fae6c", "matte"), material("#d8f3dc", "matte")
    block("notes", (.30, .15, .070), green, g, (0, 0, .035), .006)
    for k in (-1, 1):
        block("edge", (.303, .152, .010), light, g, (0, 0, .035 + k * .017), 0)
    block("face", (.26, .115, .004), light, g, (0, 0, .070), .002)
    block("band", (.075, .156, .076), material("#fff4e0", "matte"), g, (0, 0, .035), .004)


def coin(g, say, c):
    gold = material(c or GOLD, "metal", **{"Metallic": .6})
    _disc(g, .13, .030, gold, (0, 0, .13))
    ring("rim", .117, .013, gold, g, (0, -.012, .13))
    _words(g, say or "$", .17, "#fff0b0", (0, -.018, .13), .012, .17)


def moneybag(g, say, c):
    clay("bag", [(0, 0, .13, (.16, .14, .13)), (0, 0, .21, (.10, .09, .09)), (0, 0, .28, (.045, .045, .04)), *[(.055 * math.cos(a), .055 * math.sin(a), .345, .028) for a in np.linspace(0, 6.28, 7)[:-1]], (0, 0, .325, .045)],
         material(c or "#d8b27a", "cloth"), g, voxel=.012)
    o = ring("tie", .050, .013, material("#a5552f", "cloth"), g, (0, 0, .288))
    o.rotation_euler = (math.pi / 2, 0, 0)
    _words(g, say or "$", .16, "#2f7d4c", (0, -.146, .14), .02, .2)


def piggy(g, say, c):
    pink = material(c or "#ff9fbd", "plastic")
    clay("pig", [(0, .03, .17, (.125, .165, .115)), (0, -.10, .19, (.095, .085, .088)), *[(x * .075, y, .06, (.034, .034, .055)) for x in (-1, 1) for y in (-.05, .13)], *[(x * .062, -.105, .275, (.026, .016, .034)) for x in (-1, 1)]], pink, g, voxel=.010)
    _disc(g, .040, .035, material("#ff83a8", "plastic"), (0, -.188, .180))
    for x in (-1, 1):
        ball("nostril", (.008, .006, .011), material("#c2507a", "matte"), g, (x * .014, -.207, .180), 10)
    _eyes(g, .046, -.172, .226, .014)
    block("slot", (.018, .075, .010), material("#7a2f4a", "matte"), g, (0, .03, .283), .003)
    ring("tail", .022, .007, pink, g, (0, .200, .19))


def receipt(g, say, c):
    paper, ink = material(WHITE, "matte"), material("#9aa1ad", "matte")
    drop = [(-.02 + .02 * math.sin(z * 9), z) for z in np.linspace(.62, .10, 16)]
    tail = [(-.035 - .06 * (1 - math.cos(a)) - .02, .10 - .085 * math.sin(a)) for a in np.linspace(.2, math.pi / 2, 7)]
    run = [(-.12 - q, .018 + .018 * abs(math.sin(q * 12))) for q in np.linspace(.03, .42, 16)]
    _band(g, [*drop, *tail, *run], .20, paper, .005)
    rng = np.random.default_rng(3)
    for k in range(13):
        z = .585 - .032 * k
        y = -.02 + .02 * math.sin(z * 9) - .005
        w = rng.uniform(.05, .10)
        block("line", (w, .003, .010), ink, g, (-.080 + w / 2, y, z), 0)
        block("price", (.030, .003, .010), ink, g, (.065, y, z), 0)
    _words(g, say or "$999", .062, "#e0322b", (0, -.044, .145), .004, .17)


def letter(g, say, c):
    lean = empty("lean", g, (0, 0, .10))
    lean.rotation_euler = (math.radians(-12), 0, 0)
    block("envelope", (.32, .020, .21), material(c or CREAM, "matte"), lean, (0, 0, 0), .006)
    edge = material("#d9c6a0", "matte")
    for s in (-1, 1):
        rod("fold", (s * .150, -.011, .095), (0, -.011, -.010), .0035, edge, lean, segs=8)
    if say:
        _words(lean, say, .06, "#c22a22", (0, -.013, -.050), .003, .27)
    _disc(lean, .026, .012, material("#e0322b", "plastic"), (0, -.014, -.006))


def trophy(g, say, c):
    gold = material(c or GOLD, "metal", **{"Metallic": .65, "Roughness": .22})
    turned("cup", [(0, .13), (.024, .13), (.022, .165), (.050, .190), (.092, .235), (.108, .300), (.112, .345), (.104, .347), (.098, .305), (.060, .24), (0, .225)], gold, g)
    for s in (-1, 1):
        ring("ear", .050, .011, gold, g, (s * .125, 0, .290))
    turned("foot", [(0, .085), (.060, .085), (.056, .105), (.026, .125), (.022, .14), (0, .14)], gold, g)
    block("base", (.17, .15, .085), material("#4a3428", "plastic"), g, (0, 0, .0425), .010)
    block("plate", (.12, .006, .045), gold, g, (0, -.076, .043), .002)
    _words(g, say or "#1", .040, "#4a3428", (0, -.080, .043), .003, .11)


def chart(g, say, c):
    """A flip chart. "chart:down" goes down."""
    down = say.lower() == "down"
    wood = material("#b9834f", "matte")
    for x in (-1, 1):
        rod("leg", (x * .33, -.10, .02), (x * .12, .02, 1.12), .020, wood, g)
    rod("leg", (0, .30, .02), (0, .04, 1.08), .020, wood, g)
    lean = empty("lean", g, (0, -.055, .72))
    lean.rotation_euler = (math.radians(-5), 0, 0)
    block("board", (.74, .025, .56), material(WHITE, "matte"), lean, (0, 0, 0), .010)
    block("top", (.76, .045, .045), material("#59627a", "plastic"), lean, (0, -.004, .285), .012)
    for a, b in (((-.30, -.21), (.30, -.21)), ((-.30, -.21), (-.30, .21))):
        rod("axis", (a[0], -.016, a[1]), (b[0], -.016, b[1]), .006, material(INK, "matte"), lean)
    pts = [(-.26, -.15), (-.13, -.05), (-.03, -.09), (.10, .06), (.24, .17)]
    if down:
        pts = [(x, -z - .01) for x, z in pts]
    red = material(c or ("#e0322b" if down else "#22b573"), "matte", glow=.25)
    for a, b in zip(pts, pts[1:]):
        rod("line", (a[0], -.018, a[1]), (b[0], -.018, b[1]), .013, red, lean)
    d = Vector((pts[-1][0] - pts[-2][0], 0, pts[-1][1] - pts[-2][1])).normalized()
    tip = Vector((pts[-1][0], -.018, pts[-1][1]))
    rod("tip", tip, tip + d * .055, .036, red, lean, .003)


# ----- food -----
def pizza(g, say, c):
    lean = empty("lean", g, (0, 0, .16))
    lean.rotation_euler = (math.radians(52), 0, 0)
    turned("crust", [(0, 0), (.165, 0), (.190, .010), (.198, .026), (.188, .042), (.170, .040), (.160, .026), (0, .026)], material("#d99a4e", "matte"), lean)
    turned("cheese", [(0, .024), (.166, .024), (.160, .034), (0, .036)], material("#ffd257", "plastic"), lean)
    rng = np.random.default_rng(5)
    for k in range(9):
        a, r = k * 2.4, .035 + .108 * math.sqrt((k + .3) / 9)
        _disc(lean, .025, .012, material("#cc3b2b", "plastic"), (r * math.cos(a), r * math.sin(a), .038), False, 18)
    for k in range(10):
        a, r = rng.uniform(0, 6.28), rng.uniform(.02, .14)
        ball("leaf", (.013, .007, .003), material("#3fa35a", "matte"), lean, (r * math.cos(a), r * math.sin(a), .038), 8).rotation_euler = (0, 0, a)


def burger(g, say, c):
    bun = material("#d98f42", "plastic")
    turned("under", [(0, 0), (.115, 0), (.130, .012), (.132, .040), (.120, .052), (0, .052)], bun, g)
    clay("salad", [(.122 * math.cos(a), .122 * math.sin(a), .062 + .006 * math.sin(a * 5), (.030, .030, .012)) for a in np.linspace(0, 6.28, 19)[:-1]] + [(0, 0, .06, (.12, .12, .010))], material("#6fca4f", "plastic"), g, voxel=.010, smooth=2)
    turned("meat", [(0, .070), (.122, .070), (.136, .080), (.136, .100), (.122, .112), (0, .112)], material("#6b3d24", "matte"), g)
    block("cheese", (.215, .215, .010), material("#ffc02e", "plastic"), g, (0, 0, .117), .003).rotation_euler = (0, 0, .5)
    turned("top", [(0, .122), (.128, .122), (.136, .134), (.130, .175), (.104, .215), (.060, .240), (0, .248)], bun, g)
    rng = np.random.default_rng(2)
    for k in range(16):
        a, r = k * 2.4, .018 + .085 * math.sqrt(k / 16)
        ball("seed", (.007, .004, .004), material(CREAM, "matte"), g, (r * math.cos(a), r * math.sin(a), .250 - 4.2 * r * r - .3 * r * .1), 8).rotation_euler = (0, 0, rng.uniform(0, 3))


def donut(g, say, c):
    at = (0, 0, .135)
    ring("dough", .085, .048, material("#d99a4e", "plastic"), g, at)
    ring("icing", .085, .047, material(c or "#ff7fb0", "gloss", **{"Roughness": .2}), g, (0, -.009, .135))
    rng = np.random.default_rng(6)
    for k in range(26):
        a, r = k * 2.4, .085 + rng.uniform(-.026, .026)
        up = math.sqrt(max(0, .048 ** 2 - (r - .085) ** 2))
        block("bit", (.018, .006, .006), material(str(rng.choice(["#ffffff", "#ffd24a", "#59b4ff", "#7fe08a"])), "plastic"), g, (r * math.cos(a), -.010 - up, .135 + r * math.sin(a)), .002).rotation_euler = (0, rng.uniform(0, 3), 0)


def cake(g, say, c):
    top = material(c or "#ff8fb5", "plastic")
    turned("cake", [(0, .02), (.15, .02), (.155, .03), (.155, .14), (0, .14)], material("#fff1dc", "plastic"), g)
    clay("icing", [(0, 0, .142, (.155, .155, .020)), *[(.146 * math.cos(a), .146 * math.sin(a), .118 - .020 * (k % 3), (.024, .024, .036)) for k, a in enumerate(np.linspace(0, 6.28, 15)[:-1])]], top, g, voxel=.010)
    turned("plate", [(0, 0), (.175, 0), (.200, .010), (.200, .018), (0, .018)], material("#dfe6ef", "plastic"), g)
    for k, x in enumerate((-.075, 0, .075)):
        rod("candle", (x, -.03 + .03 * (k % 2), .155), (x, -.03 + .03 * (k % 2), .235), .010, material(("#59b4ff", "#ffd24a", "#7fe08a")[k], "plastic"), g, segs=12)
        ball("flame", (.012, .012, .022), material("#ffb52e", "matte", glow=5), g, (x, -.03 + .03 * (k % 2), .262), 12)
    if say:
        _words(g, say, .07, "#e0322b", (0, -.160, .062), .006, .24)


def coffee(g, say, c):
    turned("cup", [(0, 0), (.058, 0), (.062, .004), (.084, .215), (0, .215)], material(WHITE, "matte"), g)
    turned("sleeve", [(0, .06), (.0705, .06), (.0815, .155), (0, .155)], material(c or "#b9783f", "matte"), g)
    turned("lid", [(0, .212), (.090, .212), (.092, .222), (.086, .232), (.078, .250), (.070, .254), (0, .252)], material("#3a2a22", "plastic"), g)
    if say:
        _words(g, say, .05, "#ffffff", (0, -.082, .107), .008, .12)


def banana(g, say, c):
    yellow = material(c or "#ffd83a", "plastic")
    for k, (turn, y) in enumerate(((-.20, .03), (.0, 0), (.22, -.03))):
        one = empty("one", g, (0, y, .02))
        one.rotation_euler = (0, turn * .5, turn)
        arc = [(-.13 * math.cos(a) , 0, .17 - .15 * math.sin(a), .022 + .016 * math.sin(max(0, min(math.pi, (a + .2) * 1.05)))) for a in np.linspace(-.05, math.pi - .35, 16)]
        clay("banana", arc, yellow, one, voxel=.009, smooth=4)
        x, _, z, _ = arc[-1]
        ball("end", .014, material("#5a4326", "matte"), one, (x + .006, 0, z + .016), 10)
    rod("stem", (-.130, 0, .19), (-.135, 0, .245), .017, material("#8a6b2f", "matte"), g, .013)


def popcorn(g, say, c):
    for k in range(8):
        a = 2 * math.pi * k / 8
        block("stripe", (.079, .012, .26), material("#e8443c" if k % 2 else WHITE, "matte"), g, (.095 * math.sin(a), -.095 * math.cos(a), .13), .003, taper=(.86, 1.12)).rotation_euler = (math.radians(6), 0, a)
    rng = np.random.default_rng(1)
    blobs = [(0, 0, .25, (.095, .095, .05))]
    for k in range(60):
        a, r = k * 2.4, .108 * math.sqrt(k / 60)
        blobs.append((r * math.cos(a), r * math.sin(a), .275 + .055 * (1 - (r / .11) ** 2) + rng.uniform(0, .014), rng.uniform(.017, .025)))
    clay("corn", blobs, material("#fff0bd", "matte"), g, voxel=.008, smooth=1)


# ----- animals and toys -----
def duck(g, say, c):
    y, o = material(c or "#ffcf24", "plastic"), material("#ff7a1f", "plastic")
    clay("duck", [(0, .02, .125, (.140, .175, .115)), (0, .17, .175, (.085, .070, .060)), (0, .225, .215, (.045, .040, .045)), (0, -.085, .235, .070), (0, -.095, .310, .105)], y, g, voxel=.012)
    for s in (-1, 1):
        ball("wing", (.032, .095, .060), y, g, (s * .135, .035, .140), 20).rotation_euler = (.25, 0, s * .12)
    ball("beak", (.050, .050, .017), o, g, (0, -.215, .300), 20).rotation_euler = (-.12, 0, 0)
    ball("beak", (.040, .036, .013), o, g, (0, -.198, .280), 16)
    _eyes(g, .046, -.180, .345, .017)


def dog(g, say, c):
    fur, light, dark = material(c or "#d8944e", "cloth"), material(CREAM, "cloth"), material("#8a5530", "cloth")
    clay("body", [(0, .06, .15, (.115, .125, .130)), (0, .00, .235, (.090, .080, .085)), *[(s * .060, -.075, .125, (.036, .036, .110)) for s in (-1, 1)], *[(s * .105, .03, .075, (.052, .085, .062)) for s in (-1, 1)],
                  (0, -.035, .40, (.115, .100, .098)), (0, .17, .12, .045)], fur, g, voxel=.012)
    clay("chest", [(0, -.070, .215, (.058, .040, .070)), *[(s * .062, -.105, .026, (.042, .056, .028)) for s in (-1, 1)], (0, -.125, .375, (.062, .062, .046))], light, g, voxel=.010)
    rod("tail", (0, .18, .13), (.06, .26, .28), .026, fur, g, .014)
    for s in (-1, 1):
        ball("ear", (.030, .050, .085), dark, g, (s * .120, -.02, .395), 20).rotation_euler = (0, s * .22, 0)
    ball("nose", (.024, .018, .017), material(INK, "gloss"), g, (0, -.185, .400), 16)
    ball("tongue", (.018, .010, .030), material("#ff7f95", "plastic"), g, (0, -.170, .330), 12)
    _eyes(g, .046, -.128, .440, .017)
    o = ring("collar", .082, .013, material("#e8443c", "plastic"), g, (0, -.010, .300))
    o.rotation_euler = (math.pi / 2 - .12, 0, 0)
    _disc(g, .020, .008, material(GOLD, "metal"), (0, -.105, .278), True, 16)


def cat(g, say, c):
    fur, light = material(c or "#8d93a5", "cloth"), material(CREAM, "cloth")
    clay("body", [(0, .05, .14, (.100, .115, .125)), (0, .00, .225, (.076, .070, .070)), *[(s * .050, -.065, .115, (.029, .030, .100)) for s in (-1, 1)], *[(s * .090, .03, .062, (.044, .075, .052)) for s in (-1, 1)],
                  (0, -.030, .365, (.108, .092, .088)), *[(s * .066, -.020, .445, (.034, .020, .045)) for s in (-1, 1)], *[(s * .072, -.018, .480, (.014, .012, .020)) for s in (-1, 1)]], fur, g, voxel=.010)
    clay("chest", [(0, -.062, .205, (.046, .032, .058)), *[(s * .050, -.088, .020, (.032, .042, .022)) for s in (-1, 1)], *[(s * .020, -.112, .338, (.030, .026, .022)) for s in (-1, 1)]], light, g, voxel=.009)
    tail = [(.05, .14, .04), (.13, .16, .06), (.18, .13, .14), (.17, .11, .23), (.13, .12, .29)]
    for a, b in zip(tail, tail[1:]):
        rod("tail", a, b, .022, fur, g)
    ball("nose", (.012, .009, .009), material("#ff8fa3", "plastic"), g, (0, -.140, .352), 12)
    _eyes(g, .044, -.112, .392, .018)
    for s in (-1, 1):
        for k in (-1, 1):
            rod("whisker", (s * .035, -.128, .336 + k * .006), (s * .125, -.115, .340 + k * .022), .0022, material(WHITE, "matte"), g, segs=6)
        ball("ear", (.018, .008, .026), material("#ffb3c1", "matte"), g, (s * .066, -.038, .446), 12)


def teddy(g, say, c):
    fur, light = material(c or "#a96b3c", "cloth"), material("#e8c08a", "cloth")
    clay("bear", [(0, 0, .13, (.115, .095, .120)), (0, -.01, .30, (.112, .096, .100)), *[(s * .095, -.005, .385, (.040, .026, .040)) for s in (-1, 1)], *[(s * .125, -.05, .170, (.040, .060, .044)) for s in (-1, 1)], *[(s * .078, -.085, .045, (.046, .075, .045)) for s in (-1, 1)]], fur, g, voxel=.011)
    clay("snout", [(0, -.090, .275, (.050, .036, .038)), *[(s * .078, -.155, .045, (.030, .014, .030)) for s in (-1, 1)], (0, -.080, .130, (.070, .028, .076))], light, g, voxel=.010)
    ball("nose", (.018, .012, .013), material(INK, "gloss"), g, (0, -.126, .290), 12)
    _eyes(g, .044, -.100, .325, .014)
    for s in (-1, 1):
        ball("bow", (.036, .014, .022), material("#e8443c", "plastic"), g, (s * .034, -.098, .212), 14).rotation_euler = (0, s * .3, 0)
    ball("knot", .014, material("#c2332c", "plastic"), g, (0, -.106, .212), 12)


def football(g, say, c):
    ball("ball", .13, material(c or "#f4f5f7", "plastic"), g, (0, 0, .13), 36)
    phi, dark = (1 + math.sqrt(5)) / 2, material(INK, "plastic")
    for a, b in ((x, y * phi) for x in (-1, 1) for y in (-1, 1)):
        for v in ((0, a, b), (a, b, 0), (b, 0, a)):
            d = Vector(v).normalized()
            o = _disc(g, .040, .010, dark, d * .1275 + Vector((0, 0, .13)), False, 5)
            o.rotation_mode, o.rotation_quaternion = "QUATERNION", d.to_track_quat("Z", "Y")


def balloon(g, say, c):
    col = c or "#ff4d5e"
    turned("balloon", [(0, .80), (.014, .80), (.012, .815), (.050, .850), (.110, .930), (.140, 1.01), (.135, 1.09), (.100, 1.15), (.050, 1.182), (0, 1.190)], material(col, "gloss", **{"Roughness": .16}), g)
    pts = [Vector((.012 * math.sin(z * 9), 0, z)) for z in np.linspace(0, .80, 9)]
    for a, b in zip(pts, pts[1:]):
        rod("string", a, b, .003, material(WHITE, "matte"), g, segs=6)
    if say:
        _words(g, say, .11, "#ffffff", (0, -.142, 1.02), .01, .2)


def rocket(g, say, c):
    turned("body", [(0, .09), (.060, .09), (.078, .13), (.088, .21), (.080, .31), (.054, .40), (.018, .458), (0, .468)], material(WHITE, "plastic"), g)
    turned("nose", [(0, .375), (.0645, .375), (.050, .415), (.020, .463), (0, .474)], material(c or "#e8443c", "plastic"), g)
    for k in range(3):
        a = 2 * math.pi * k / 3 + math.pi / 6
        block("fin", (.090, .018, .125), material(c or "#e8443c", "plastic"), g, (.092 * math.cos(a), .092 * math.sin(a), .115), .008, taper=(1.15, .55)).rotation_euler = (0, 0, a)
    _disc(g, .034, .02, material("#59627a", "plastic"), (0, -.082, .265))
    _disc(g, .026, .02, material("#59b4ff", "gloss"), (0, -.086, .265))
    for r, z, col in ((.038, .052, "#ff7a1f"), (.022, .060, "#ffe071")):
        ball("fire", (r, r, r * 1.5), material(col, "matte", glow=3), g, (0, -.006 if r < .03 else 0, z), 16)


# ----- around the house -----
def vacuum(g, say, c):
    turned("body", [(0, .015), (.165, .015), (.180, .026), (.182, .070), (.170, .086), (0, .090)], material(c or "#eef1f6", "plastic"), g)
    turned("bumper", [(0, .022), (.1845, .022), (.1865, .032), (.1865, .058), (.1845, .066), (0, .066)], material("#3b4358", "plastic"), g)
    turned("lid", [(0, .088), (.060, .088), (.060, .098), (.052, .104), (0, .104)], material("#3b4358", "plastic"), g)
    o = ring("light", .060, .006, material("#36c8ff", "matte", glow=4), g, (0, 0, .097))
    o.rotation_euler = (math.pi / 2, 0, 0)
    for s in (-1, 1):  # it looks at you
        ball("eye", (.012, .006, .014), material("#7fe3ff", "matte", glow=4), g, (s * .036, -.183, .046), 12)
        rod("brush", (s * .12, -.13, .012), (s * .19, -.175, .008), .006, material("#ffb52e", "matte"), g, .002, 8)


def toaster(g, say, c):
    block("body", (.34, .20, .21), material(c or "#e8544a", "plastic"), g, (0, 0, .125), .055, 6)
    block("foot", (.30, .17, .025), material(INK, "plastic"), g, (0, 0, .014), .008)
    for y in (-.040, .040):
        block("slot", (.24, .030, .008), material("#1b1f2b", "matte"), g, (0, y, .230), .003)
        clay("toast", [(-.055, y, .275, (.045, .012, .055)), (.055, y, .275, (.045, .012, .055)), (0, y, .270, (.085, .012, .055)), (-.040, y, .318, (.040, .012, .022)), (.040, y, .318, (.040, .012, .022))], material("#d99a4e", "matte"), g, voxel=.007, smooth=2)
    block("lever", (.018, .045, .018), material(INK, "plastic"), g, (.180, 0, .165), .006)
    _disc(g, .020, .014, material(INK, "plastic"), (.100, -.102, .080))
    _eyes(g, .045, -.103, .150, .014)


def fridge(g, say, c):
    body = material(c or "#dff3ee", "plastic")
    block("body", (.62, .52, 1.34), body, g, (0, 0, .70), .050, 5)
    for z, h in ((1.10, .48), (.46, .74)):
        block("door", (.60, .04, h), body, g, (0, -.262, z), .022, 4)
        rod("handle", (.235, -.300, z - h * .28), (.235, -.300, z + h * .28), .014, material("#9aa6b5", "metal"), g)
    block("screen", (.20, .008, .26), material("#2f7bff" if not say else "#1d2b52", "matte", glow=.9), g, (-.10, -.285, 1.10), .004)
    if say:
        _words(g, say, .06, "#ffffff", (-.10, -.291, 1.10), .003, .18, glow=2, kind="matte")
    else:
        _eyes(g, .036, -.291, 1.0, .001)
        for s in (-1, 1):
            ball("eye", (.014, .004, .020), material("#ffffff", "matte", glow=2.5), g, (-.10 + s * .036, -.291, 1.125), 12)
        ring("smile", .034, .005, material("#ffffff", "matte", glow=2.5), g, (-.10, -.291, 1.085), (200, 340), 20)
    for x, z, col in ((-.15, .72, "#ffd24a"), (.05, .66, "#ff7fb0")):
        block("note", (.10, .004, .10), material(col, "matte"), g, (x, -.284, z), .001).rotation_euler = (0, .12 * (1 if x < 0 else -1), 0)


def washer(g, say, c):
    block("body", (.60, .56, .80), material(c or "#eef1f6", "plastic"), g, (0, 0, .41), .040, 5)
    block("panel", (.58, .02, .12), material("#c9d3df", "plastic"), g, (0, -.280, .725), .008)
    _disc(g, .035, .03, material("#59627a", "plastic"), (.20, -.300, .725))
    block("screen", (.16, .006, .055), material("#1d2b52", "matte", glow=.4), g, (-.16, -.292, .725), .003)
    _words(g, say or "0:42", .040, "#7fe3ff", (-.16, -.297, .725), .002, .14, glow=2, kind="matte")
    ring("door", .185, .026, material("#9aa6b5", "metal"), g, (0, -.288, .38))
    _disc(g, .172, .03, material("#24406e", "gloss"), (0, -.276, .38))
    rng = np.random.default_rng(8)
    for k in range(7):
        a = rng.uniform(3.3, 6.1)
        ball("sock", (.050, .012, .032), material(str(rng.choice(["#ff7fb0", "#ffd24a", "#59b4ff", "#ffffff"])), "cloth"), g, (.10 * math.cos(a), -.290, .38 + .11 * math.sin(a)), 14).rotation_euler = (0, a, 0)


def clock(g, say, c):
    red = material(c or "#e8544a", "plastic")
    _disc(g, .125, .075, red, (0, 0, .160))
    _disc(g, .104, .012, material(WHITE, "matte"), (0, -.038, .160))
    for k in range(12):
        a = math.pi / 6 * k
        block("tick", (.008, .004, .018 if k % 3 == 0 else .009), material(INK, "matte"), g, (.088 * math.sin(a), -.046, .160 + .088 * math.cos(a)), 0).rotation_euler = (0, a, 0)
    for a, long, r in ((-.95, .050, .007), (.55, .072, .005)):
        rod("hand", (0, -.048, .160), (long * math.sin(a), -.048, .160 + long * math.cos(a)), r, material(INK, "matte"), g, segs=8)
    for s in (-1, 1):
        ball("bell", (.052, .040, .040), material(GOLD, "metal"), g, (s * .080, 0, .282), 20).rotation_euler = (0, s * .6, 0)
        rod("foot", (s * .065, 0, .06), (s * .100, 0, .010), .013, red, g)
    rod("hammer", (0, 0, .270), (0, 0, .318), .008, material("#9aa6b5", "metal"), g)


def book(g, say, c):
    lean = empty("lean", g, (0, 0, .165))
    lean.rotation_euler = (math.radians(-10), 0, math.radians(-10))
    cover = material(c or "#3f6fe0", "matte")
    block("pages", (.215, .046, .300), material(CREAM, "matte"), lean, (.006, 0, 0), .003)
    for y in (-.028, .028):
        block("cover", (.235, .010, .320), cover, lean, (0, y, 0), .004)
    block("spine", (.014, .064, .320), cover, lean, (-.114, 0, 0), .006)
    words = (say or "HOW TO AI").split()[:4]
    for z in (-.125, .125):
        block("line", (.18, .004, .006), material(GOLD, "metal"), lean, (0, -.034, z), 0)
    for k, w in enumerate(words):
        _words(lean, w, .068, "#fff4e0", (0, -.035, .072 * ((len(words) - 1) / 2 - k)), .003, .19)


def key(g, say, c):
    gold = material(c or GOLD, "metal", **{"Metallic": .6})
    ring("bow", .055, .016, gold, g, (0, 0, .270))
    rod("stem", (0, 0, .015), (0, 0, .215), .015, gold, g)
    for z, w in ((.030, .055), (.070, .040)):
        block("tooth", (w, .020, .024), gold, g, (w / 2, 0, z), .005)


def cactus(g, say, c):
    green = material(c or "#4fae6c", "plastic")
    turned("pot", [(0, 0), (.070, 0), (.076, .006), (.094, .105), (.102, .110), (.102, .130), (.090, .132), (.086, .118), (0, .118)], material("#e0764a", "matte"), g)
    clay("cactus", [*[(0, 0, z, .062) for z in np.linspace(.13, .34, 8)], *[(-.10, 0, z, .032) for z in (.235, .26, .285)], (-.07, 0, .222, .030), *[(.10, 0, z, .030) for z in (.285, .305, .33)], (.07, 0, .272, .028)], green, g, voxel=.010)
    for k in range(5):
        a = 2 * math.pi * k / 5
        ball("petal", (.020, .020, .012), material("#ff7fb0", "plastic"), g, (.022 * math.cos(a), .022 * math.sin(a), .410), 12)
    ball("flower", .012, material(GOLD, "plastic"), g, (0, 0, .418), 10)
    _eyes(g, .026, -.058, .300, .010)


def roll(g, say, c):
    """Toilet paper, seen from the side so the hole shows."""
    paper, side = material(c or WHITE, "cloth"), empty("side", g)
    side.rotation_euler = (0, 0, math.radians(-52))
    turned("roll", [(.030, -.080), (.088, -.080), (.092, -.075), (.092, .075), (.088, .080), (.030, .080), (.030, -.080)], paper, side, (0, 0, .092)).rotation_euler = (0, math.pi / 2, 0)
    turned("core", [(.024, -.082), (.032, -.082), (.032, .082), (.024, .082), (.024, -.082)], material("#b9834f", "matte"), side, (0, 0, .092)).rotation_euler = (0, math.pi / 2, 0)
    _band(side, [(-.093, .092), (-.095, .060), (-.099, .030), (-.113, .010), (-.150, .005), (-.215, .005)], .156, paper, .004)


def hammer(g, say, c):
    lean = empty("lean", g, (0, 0, .15))
    lean.rotation_euler = (0, math.radians(24), 0)
    rod("handle", (0, 0, -.15), (0, 0, .12), .018, material(c or "#e8544a", "plastic"), lean, .015)
    block("head", (.10, .056, .056), material("#8d95a3", "metal"), lean, (.040, 0, .140), .010)
    rod("claw", (0, 0, .145), (-.085, 0, .120), .022, material("#8d95a3", "metal"), lean, .008)


def extinguisher(g, say, c):
    turned("body", [(0, 0), (.066, 0), (.074, .010), (.074, .300), (.060, .345), (.026, .365), (0, .365)], material(c or "#e0322b", "plastic"), g)
    rod("neck", (0, 0, .36), (0, 0, .40), .020, material(INK, "plastic"), g)
    block("handle", (.030, .13, .022), material(INK, "plastic"), g, (0, -.035, .425), .008).rotation_euler = (-.2, 0, 0)
    hose = [(.02, 0, .39), (.085, 0, .385), (.110, -.01, .30), (.105, -.02, .20)]
    for a, b in zip(hose, hose[1:]):
        rod("hose", a, b, .013, material(INK, "plastic"), g)
    rod("horn", (.105, -.02, .20), (.105, -.03, .13), .016, material(INK, "plastic"), g, .030)
    block("label", (.080, .010, .11), material(WHITE, "matte"), g, (0, -.071, .18), .004)
    ball("flame", (.018, .004, .028), material("#ff7a1f", "matte"), g, (0, -.078, .185), 12)


def cone(g, say, c):
    orange, white = material(c or "#ff7a1f", "plastic"), material(WHITE, "matte")
    block("foot", (.30, .30, .030), orange, g, (0, 0, .015), .012)
    rows = lambda a, b, out=0.0: [(0, a), (.115 - .235 * a + out, a), (.115 - .235 * b + out, b), (0, b)]  # noqa: E731
    turned("cone", [(0, .02), (.115, .02), (.115 - .235 * .40, .40), (.012, .412), (0, .412)], orange, g)
    turned("band", rows(.13, .20, .002), white, g)
    turned("band", rows(.27, .32, .002), white, g)


def crown(g, say, c):
    gold = material(c or GOLD, "metal", **{"Metallic": .6, "Roughness": .22})
    turned("band", [(.118, 0), (.128, 0), (.132, .010), (.132, .070), (.126, .074), (.118, .070), (.118, 0)], gold, g)
    for k in range(7):
        a = 2 * math.pi * k / 7 - math.pi / 2
        x, y = .122 * math.cos(a), .122 * math.sin(a)
        rod("spike", (x, y, .065), (x * 1.10, y * 1.10, .165), .034, gold, g, .008, 10)
        ball("tip", .017, material("#ff5a78", "gloss"), g, (x * 1.11, y * 1.11, .182), 14)
        b = a + math.pi / 7
        ball("gem", .015, material("#59b4ff", "gloss"), g, (.131 * math.cos(b), .131 * math.sin(b), .036), 12)


def shoe(g, say, c):
    side = empty("side", g)
    side.rotation_euler = (0, 0, math.radians(-62))
    block("sole", (.104, .30, .040), material(WHITE, "plastic"), side, (0, 0, .020), .019)
    clay("shoe", [(0, -.095, .058, (.048, .055, .040)), (0, -.03, .070, (.048, .070, .050)), (0, .05, .090, (.046, .066, .062)), (0, .085, .125, (.042, .044, .058))], material(c or "#ff5a4e", "cloth"), side, voxel=.009)
    clay("hole", [(0, .070, .172, (.028, .036, .014))], material(INK, "matte"), side, voxel=.008)
    for k in range(4):
        rod("lace", (-.034, -.070 + .032 * k, .108 + .012 * k), (.034, -.070 + .032 * k, .108 + .012 * k), .0065, material(WHITE, "matte"), side, segs=8)


def dishes(g, say, c):
    """A pile of dirty plates that nobody wants to wash."""
    rng, plate, food = np.random.default_rng(6), material(c or "#eef2f8", "gloss"), material("#a8572e", "gloss")
    z = 0.0
    for k in range(6):
        r = .150 - .006 * k
        x, y = (float(q) for q in rng.uniform(-.016, .016, 2))
        tray = empty("plate", g, (x, y, z))
        tray.rotation_euler = (float(rng.uniform(-.05, .05)), float(rng.uniform(-.05, .05)), 0)
        turned("plate", [(0, .004), (r * .55, .004), (r * .62, 0), (r, .026), (r, .034), (r * .60, .012), (0, .012)], plate, tray)
        for q in range(3):  # what's left of dinner shows at the edges
            a = float(rng.uniform(-2.6, -.5))
            ball("sauce", (.026, .020, .008), food if q else material("#7fb84a", "matte"), tray, (math.cos(a) * r * .82, math.sin(a) * r * .82, .028), 12)
        z += .031
    cup = empty("cup", g, (.012, 0, z + .012))
    cup.rotation_euler = (0, .10, 0)
    turned("mug", [(0, 0), (.046, 0), (.052, .008), (.054, .096), (.046, .098), (.044, .014), (0, .014)], material("#ff8fa3", "gloss"), cup, segs=30)
    ring("ear", .026, .0085, material("#ff8fa3", "gloss"), cup, (.066, 0, .052))
    fork = empty("fork", g, (-.055, -.02, z + .012))
    fork.rotation_euler = (0, math.radians(-24), math.radians(-18))
    metal = material("#c3cbd8", "metal")
    rod("handle", (0, 0, 0), (0, 0, .15), .0065, metal, fork)
    block("head", (.030, .008, .030), metal, fork, (0, 0, .160), .004)
    for x in (-.011, 0, .011):
        rod("tooth", (x, 0, .17), (x, 0, .215), .0034, metal, fork, segs=8)


def laundry(g, say, c):
    """A basket that's far too full."""
    weave, dark = material(c or "#7cc4f2", "plastic"), material("#4f9fd6", "plastic")
    turned("basket", [(0, 0), (.150, 0), (.162, .010), (.192, .190), (.186, .200), (.172, .196), (.146, .016), (0, .016)], weave, g, segs=44)
    ring("rim", .190, .013, dark, g, (0, 0, .195)).rotation_euler = (math.pi / 2, 0, 0)
    for row in range(3):
        for k in range(14):
            a = 2 * math.pi * k / 14
            r = .168 + .0095 * row
            block("hole", (.036, .010, .024), dark, g, (math.sin(a) * r, -math.cos(a) * r, .052 + .045 * row), .005).rotation_euler = (0, 0, a)
    rng = np.random.default_rng(12)
    for k, col in enumerate(("#ff6b5e", "#ffd24a", "#fbfbf8", "#8a63d8", "#46b978", "#ff8fa3", "#3f83e0", "#ff9a2e")):
        a, r = k * 2.4, .100 * math.sqrt((k + .3) / 8)
        o = ball("cloth", (.092, .078, .046), material(col, "cloth"), g, (math.cos(a) * r, math.sin(a) * r, .222 + .050 * (1 - r / .100) + float(rng.uniform(0, .02))), 44)
        o.rotation_euler = (float(rng.uniform(-.5, .5)), float(rng.uniform(-.5, .5)), a)
        way, more = (rng.uniform(0, 6.28, 3) for _ in range(2))
        for v in o.data.vertices:  # crumpled: long folds this way and that
            x, y, z = v.co.x / .092, v.co.y / .078, v.co.z / .046
            fold = .10 * abs(math.sin(5.2 * x + 2.2 * y + way[0])) + .09 * abs(math.sin(4.6 * y - 2.8 * z + way[1])) + .05 * math.sin(9 * x - 6 * y + more[0]) - .11
            v.co *= 1 + fold
    shirt = material("#ff8fa3", "cloth")  # a sleeve and a sock hang over the edge
    rod("sleeve", (-.080, -.120, .235), (-.115, -.186, .205), .036, shirt, g, .034)
    rod("sleeve", (-.115, -.186, .205), (-.124, -.204, .118), .034, shirt, g, .040)
    rod("cuff", (-.124, -.204, .120), (-.125, -.206, .104), .043, material("#fbfbf8", "cloth"), g, .043)
    sock = material("#fbfbf8", "cloth")
    rod("leg", (.085, -.155, .215), (.095, -.212, .195), .027, sock, g)
    rod("leg", (.095, -.212, .195), (.097, -.216, .100), .026, sock, g)
    rod("foot", (.097, -.216, .098), (.150, -.224, .070), .027, sock, g)
    for z in (.150, .128):
        ring("stripe", .0275, .005, material("#e8443c", "cloth"), g, (.096, -.214, z)).rotation_euler = (math.pi / 2, 0, 0)


def trash(g, say, c):
    """A full trash bag, tied at the top, with a banana peel on it."""
    bag = material(c or "#2f3442", "plastic", Roughness=.32)
    o = turned("bag", [(0, 0), (.120, .002), (.172, .040), (.186, .115), (.170, .200), (.112, .272), (.050, .306), (.026, .318), (0, .318)], bag, g, segs=56)
    for v in o.data.vertices:  # creases and bulges
        a = math.atan2(v.co.y, v.co.x)
        h = v.co.z / .318
        k = 1 + (.055 * math.sin(7 * a + 2.4 * h) + .035 * math.sin(11 * a - 3 * h + 1) + .030 * math.sin(3 * a + 6 * h)) * (.35 + math.sin(math.pi * min(1, h)))
        v.co.x, v.co.y = v.co.x * k, v.co.y * k
    ring("tie", .030, .011, material("#e8443c", "plastic"), g, (0, 0, .322)).rotation_euler = (math.pi / 2, 0, 0)
    for k in range(5):
        a = 2 * math.pi * k / 5 + .3
        rod("top", (math.cos(a) * .012, math.sin(a) * .012, .322), (math.cos(a) * .058, math.sin(a) * .050, .385 + .012 * (k % 2)), .017, bag, g, .011)
    skin, inside = material("#ffd23a", "matte"), material("#fff0b8", "matte")
    for k, a in enumerate((-150, -95, -35)):
        q = math.radians(a)
        way = Vector((math.cos(q), math.sin(q), 0))
        at = Vector((.03, -.105, .262))
        rod("peel", at, at + way * .070 + Vector((0, 0, -.026)), .019, skin, g, .014)
        rod("peel", at + way * .070 + Vector((0, 0, -.026)), at + way * .098 + Vector((0, 0, -.082)), .014, skin if k != 1 else inside, g, .007)
    rod("stem", (.03, -.105, .262), (.036, -.112, .302), .012, material("#a37a2a", "matte"), g, .009)


def broccoli(g, say, c):
    stem, green = material("#a9d36a", "matte"), material(c or "#3f9a45", "cloth")
    rod("stem", (0, 0, .0), (0, 0, .13), .050, stem, g, .044)
    for k in range(5):
        a = 2 * math.pi * k / 5 + .5
        rod("arm", (0, 0, .09), (math.cos(a) * .085, math.sin(a) * .075, .185), .026, stem, g, .022)
    rng = np.random.default_rng(9)
    for k in range(30):  # round tufts, close together
        a, h = k * 2.39996, 1 - (k + .5) / 30 * 1.12
        r = math.sqrt(max(0, 1 - h * h))
        ball("tuft", float(rng.uniform(.040, .052)), green, g, (math.cos(a) * r * .125, math.sin(a) * r * .115, .225 + h * .088), 14)


def suitcase(g, say, c):
    col = material(c or "#ff9a2e", "plastic")
    block("case", (.34, .17, .44), col, g, (0, 0, .255), .040, 5)
    for x in (-.11, -.037, .037, .11):
        block("rib", (.016, .182, .36), material(c or "#e88520", "plastic"), g, (x, 0, .255), .006)
    for x in (-1, 1):
        rod("bar", (x * .070, .04, .46), (x * .070, .04, .62), .008, material("#9aa6b5", "metal"), g)
        for y in (-.055, .055):
            ball("wheel", (.018, .026, .026), material(INK, "plastic"), g, (x * .13, y, .022), 14)
    rod("grip", (-.075, .04, .625), (.075, .04, .625), .014, material(INK, "plastic"), g)


def board(g, say, c):
    """A piece of cardboard with words on it: "board:FREE HUGS"."""
    lean = empty("lean", g, (0, 0, .165))
    lean.rotation_euler = (math.radians(-6), 0, 0)
    block("board", (.46, .014, .32), material(c or "#d3a066", "matte"), lean, (0, 0, 0), .005)
    words, rows = (say or "HELP").split(), [""]
    for w in words:  # as few lines as fit
        if rows[-1] and len(rows[-1]) + 1 + len(w) > max(8, max(map(len, words))):
            rows.append("")
        rows[-1] = (rows[-1] + " " + w).strip()
    size = min(.24, .27 / len(rows))
    for k, r in enumerate(rows):
        _words(lean, r, size * .92, INK, (0, -.009, (len(rows) - 1) * size * .55 - k * size * 1.1), .003, .41, kind="matte")


ALL = {f.__name__: f for f in (box, laptop, printer, router, speaker, server, chip, brain, camera, drone, controller, battery, bulb, money, cash, coin, moneybag, piggy, receipt, letter,
                               trophy, chart, pizza, burger, donut, cake, coffee, banana, popcorn, duck, dog, cat, teddy, football, balloon, rocket, vacuum, toaster, fridge, washer, clock, book,
                               key, cactus, roll, hammer, extinguisher, cone, crown, shoe, suitcase, board,
                               dishes, laundry, trash, broccoli)}


def make(name: str, how: str = "", parts: list | None = None):
    """A thing as one object: its middle at x = y = 0, standing on z = 0, its longest side 1 long. `parts` for one that a
    script describes itself, like a machine. Returns the object that holds it."""
    g = empty(name)
    if parts:
        from . import workshop

        built = workshop.Built(machines.Machine({"parts": [{**p, "solid": True, "spin": 0, "move": [], "label": ""} for p in parts], "flows": []}), "#ffffff")
        built.root.parent = g
    else:
        color = how if re.fullmatch("#[0-9a-fA-F]{6}", how) else ""  # "trophy:#1" is words
        ALL[name](g, "" if color else how, color)
    sets.fuse(g)
    o = next(q for q in sets._all(g) if q.type == "MESH")
    if o.parent is not g:
        o.parent = g
    bpy.context.view_layer.update()
    m = g.matrix_world.inverted() @ o.matrix_world
    pts = np.array([[*(m @ v.co)] for v in o.data.vertices])
    lo, hi = pts.min(0), pts.max(0)
    k = 1 / float((hi - lo).max())
    o.data.transform(Matrix.Scale(k, 4) @ Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])) @ m)
    o.matrix_basis, o.matrix_parent_inverse = Matrix.Identity(4), Matrix.Identity(4)
    g["wide"], g["high"] = float((hi[0] - lo[0]) * k), float((hi[2] - lo[2]) * k)
    return g
