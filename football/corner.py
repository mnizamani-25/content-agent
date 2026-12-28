"""Test video: "the corner taken quickly", rebuilt in toy 3D. Run with Blender's Python:
    python corner.py voice.json out_dir [--stills 1,5,9] [--part 1/1]
Positions are our own drawing of a sourced sequence of events, not tracking data."""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

from content_agent.studio import shapes as S

W, H, FPS = 720, 1280, 30
RED, YEL, KEEP = "#d5202e", "#f4d23c", "#3fc46b"
ap = argparse.ArgumentParser()
ap.add_argument("voice")
ap.add_argument("out")
ap.add_argument("--stills", default="")
ap.add_argument("--part", default="1/1")
a = ap.parse_args()
lines = json.loads(Path(a.voice).read_text())["lines"]  # [{text, start, end}]
T = {i: l["start"] for i, l in enumerate(lines)}
END = lines[-1]["end"] + .8

# ---------- scene ----------
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
r, c = sc.render, sc.cycles
r.engine, c.device, c.samples, c.seed = "CYCLES", "CPU", 6, 7
c.use_adaptive_sampling, c.use_denoising, c.denoiser = False, True, "OPENIMAGEDENOISE"
c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 3, 1, 1, 0
c.use_fast_gi, c.fast_gi_method, c.ao_bounces_render = True, "REPLACE", 1
r.use_persistent_data = True
r.resolution_x, r.resolution_y = W, H
r.image_settings.file_format, r.image_settings.compression = "PNG", 15
sc.view_settings.view_transform = "Khronos PBR Neutral"
world = bpy.data.worlds.new("sky")
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (*S.rgb("#1b2a4a"), 1)
bg.inputs["Strength"].default_value = 1.0


def link(o):
    sc.collection.objects.link(o)
    return o


def lamp(kind, rot, power, color="#ffffff", size=.1):
    d = bpy.data.lights.new("l", kind)
    d.energy, d.color = power, S.rgb(color)
    if kind == "SUN":
        d.angle = math.radians(12)
    o = link(bpy.data.objects.new("l", d))
    o.rotation_euler = [math.radians(x) for x in rot]
    return o


lamp("SUN", (38, -18, 0), 3.2, "#fff6e8")
lamp("SUN", (55, 40, 160), 1.0, "#bcd4ff")


def mesh(verts, faces, color, kind="matte", glow=0.0, parent=None, name="m"):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.materials.append(S.material(color, kind, glow))
    o = link(bpy.data.objects.new(name, me))
    o.parent = parent
    return o


def box(cx, cy, cz, sx, sy, sz, color, kind="matte", glow=0.0, parent=None):
    v = [(cx + i * sx / 2, cy + j * sy / 2, cz + k * sz / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return mesh(v, f, color, kind, glow, parent)


def ball_mesh(radius, color, kind="plastic", parent=None, at=(0, 0, 0), scale=(1, 1, 1), seg=20):
    verts, faces = [], []
    n, m = seg, seg // 2
    for j in range(m + 1):
        p = math.pi * j / m
        for i in range(n):
            t = 2 * math.pi * i / n
            verts.append((radius * math.sin(p) * math.cos(t) * scale[0], radius * math.sin(p) * math.sin(t) * scale[1], radius * math.cos(p) * scale[2]))
    for j in range(m):
        for i in range(n):
            faces.append((j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n))
    o = mesh(verts, faces, color, kind, parent=parent)
    o.location = at
    o.data.shade_smooth()
    return o


def empty(parent=None, at=(0, 0, 0)):
    o = link(bpy.data.objects.new("e", None))
    o.parent, o.location = parent, at
    return o


# pitch: goal line at y=0, the field toward -y, the corner at (+34, 0)
box(0, -30, -.6, 140, 120, 1, "#16361f")
for i in range(12):
    box(0, -i * 5.5 - 2.75, -.09, 68, 5.5, .2, "#2f8f46" if i % 2 else "#37a351")
box(0, 3, -.09, 74, 6, .2, "#2a7d3e")


def line(x0, y0, x1, y1, w=.18, color="#f5f7f2", z=.03, glow=0.0, parent=None):
    dx, dy = x1 - x0, y1 - y0
    d = math.hypot(dx, dy) or 1
    nx, ny = -dy / d * w / 2, dx / d * w / 2
    return mesh([(x0 + nx, y0 + ny, z), (x1 + nx, y1 + ny, z), (x1 - nx, y1 - ny, z), (x0 - nx, y0 - ny, z)], [(0, 1, 2, 3)], color, glow=glow, parent=parent)


for seg in [(-34, 0, 34, 0), (-34, 0, -34, -52), (34, 0, 34, -52), (-20.15, 0, -20.15, -16.5), (20.15, 0, 20.15, -16.5), (-20.15, -16.5, 20.15, -16.5),
            (-9.15, 0, -9.15, -5.5), (9.15, 0, 9.15, -5.5), (-9.15, -5.5, 9.15, -5.5), (-34, -52, 34, -52)]:
    line(*seg)
ball_mesh(.22, "#f5f7f2", at=(0, -11, .0), scale=(1, 1, .15))
for k in range(24):  # corner arc and the D
    u, v = math.pi + k / 24 * math.pi / 2, math.pi + (k + 1) / 24 * math.pi / 2
    line(34 + math.cos(u), math.sin(u) , 34 + math.cos(v), math.sin(v), .14)
    u, v = math.radians(217 + k / 24 * 106), math.radians(217 + (k + 1) / 24 * 106)
    line(9.15 * math.cos(u), -11 + 9.15 * math.sin(u), 9.15 * math.cos(v), -11 + 9.15 * math.sin(v))
# goal and net
for x in (-3.66, 3.66):
    box(x, 0, 1.3, .18, .18, 2.6, "#ffffff", "plastic")
box(0, 0, 2.6, 7.5, .18, .18, "#ffffff", "plastic")
for i in range(17):
    x = -3.66 + i * 7.32 / 16
    box(x, 2.0, 1.3, .025, .025, 2.6, "#c9d3df")
    box(x, 1.0, 2.6, .025, 2.0, .025, "#c9d3df")
for k in range(7):
    box(0, 2.0, k * 2.6 / 6 + .02, 7.32, .025, .025, "#c9d3df")
    for x in (-3.66, 3.66):
        box(x, 1.0, k * 2.6 / 6 + .02, .025, 2.0, .025, "#c9d3df")
box(34, 0, .9, .1, .1, 1.8, "#f5f7f2", "plastic")
mesh([(34, 0, 1.8), (33.1, 0, 1.6), (34, 0, 1.35)], [(0, 1, 2)], "#ff9b21")
# stands: rows of dots behind the goal and down both sides
rng = np.random.default_rng(3)
cols = ["#c5202c", "#a3161f", "#e8e8ea", "#d5202e", "#7d1119", "#f4d23c"]
heads = []
for col in cols:
    o = ball_mesh(.42, col, "matte", at=(0, 0, -50), seg=8)
    heads.append(o.data)


def seat(x, y, z):
    o = link(bpy.data.objects.new("fan", heads[int(rng.choice(6, p=[.34, .26, .12, .18, .07, .03]))]))
    o.location = (x + rng.uniform(-.2, .2), y, z + rng.uniform(-.1, .15))


for row in range(8):
    y, z = 7 + row * 1.5, .5 + row * 1.0
    box(0, y + .5, z - .8, 90, 1.5, 1, "#232838")
    for i in range(78):
        seat(-42 + i * 1.1, y, z)
    for side in (-1, 1):
        x = side * (39 + row * 1.5)
        box(x + side * .5, -27, z - .8, 1.5, 66, 1, "#232838")
        for i in range(55):
            seat(x, 5 - i * 1.15, z)
box(0, 6, .6, 84, .3, 1.2, "#8f1019")


# ---------- players ----------
class Player:
    def __init__(self, shirt, shorts, keys, skin="#e0a882", hair="#2a1b14", size=1.45, socks=None):
        self.keys, self.kicks, self.dive, self.cheer = keys, [], None, None  # keys: (time, x, y, faces(x,y) or None)
        self.root = empty()
        self.root.scale = (size,) * 3
        b = self.body = empty(self.root)
        self.legs, self.arms = [], []
        for side in (-1, 1):
            hip = empty(b, (side * .13, 0, .72))
            box(0, 0, -.17, .19, .2, .34, shorts, "cloth", parent=hip)
            box(0, 0, -.47, .14, .15, .3, socks or shirt, "cloth", parent=hip)
            box(0, .06, -.66, .16, .3, .12, "#15171c", "plastic", parent=hip)
            self.legs.append(hip)
            sh = empty(b, (side * .33, 0, 1.25))
            box(0, 0, -.13, .13, .15, .3, shirt, "cloth", parent=sh)
            ball_mesh(.085, skin, "skin", sh, (0, 0, -.36))
            self.arms.append(sh)
        ball_mesh(.3, shirt, "cloth", b, (0, 0, 1.03), (1, .72, 1.25))
        ball_mesh(.31, skin, "skin", b, (0, 0, 1.62))
        ball_mesh(.325, hair, "hair", b, (0, -.04, 1.69), (1, 1, .82))
        for side in (-1, 1):
            ball_mesh(.043, "#141414", "gloss", b, (side * .11, .29, 1.63))

    def where(self, t):
        k = self.keys
        if t <= k[0][0]:
            return Vector((k[0][1], k[0][2], 0))
        for (t0, x0, y0, _), (t1, x1, y1, _) in zip(k, k[1:]):
            if t < t1:
                u = (t - t0) / max(1e-6, t1 - t0)
                u = u * u * (3 - 2 * u)
                return Vector((x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, 0))
        return Vector((k[-1][1], k[-1][2], 0))

    def pose(self, t):
        p = self.where(t)
        v = (self.where(t + .06) - self.where(t - .06)) / .12
        speed = v.length
        look = None
        for t0, _, _, face in self.keys:
            if t >= t0 and face is not None:
                look = face
        d = v if speed > .8 else (Vector((*look, 0)) - p if look else Vector((0, 1, 0)))
        yaw = math.atan2(-d.x, d.y)
        swing = math.sin(t * 9 + self.keys[0][1]) * min(1, speed / 5) * .9
        hop = abs(math.sin(t * 9 + self.keys[0][1])) * min(1, speed / 5) * .09
        self.root.location = p + Vector((0, 0, hop + .08))
        self.root.rotation_euler = (0, 0, yaw)
        for i, side in enumerate((1, -1)):
            self.legs[i].rotation_euler = (swing * side, 0, 0)
            self.arms[i].rotation_euler = (-swing * side * .8, math.radians(12) * (1 if i == 0 else -1), 0)
        for tk in self.kicks:
            if -.3 < t - tk < .35:
                u = t - tk
                self.legs[1].rotation_euler.x = -.9 * min(1, (u + .3) / .2) if u < -.05 else 1.3 * max(0, 1 - max(0, u - .1) / .25)
        self.body.rotation_euler, self.body.location = (0, 0, 0), (0, 0, 0)
        if self.dive is not None and t > self.dive:
            u = min(1, (t - self.dive) / .5)
            self.body.rotation_euler = (0, -1.2 * u, 0)
            self.body.location = (-1.0 * u, 0, .1 * math.sin(u * math.pi))
        if self.cheer is not None and t > self.cheer:
            for i, side in enumerate((1, -1)):
                self.arms[i].rotation_euler = (0, -2.6 * side, 0)


# beats, taken from the narration
ROLL, PLACE, WALK, SEE, KICK = T[3] + .5, T[4] + .2, T[4] + .9, T[6] + .2, T[8] + .75
SHOT = max(KICK + 1.05, T[9] + .05)
NET = SHOT + .3
corner = (33.6, -.4)
goal = (0, 0)
trent = Player(RED, RED, [(0, 27, -7, goal), (T[2], 29, -4.5, corner), (T[3] + 1.0, 33.0, -1.7, corner), (PLACE, 33.0, -1.7, corner),
                          (WALK, 33.0, -1.7, (20, -12)), (SEE, 29.6, -5.0, None), (SEE + .45, 29.6, -5.0, (3, -6)), (KICK, 33.1, -1.0, (3, -6)), (END, 33.1, -1.0, (3, -6))],
              skin="#c98a62", hair="#1b120d")
trent.kicks = [KICK]
shaq = Player(RED, RED, [(0, 22, -17, goal), (T[4], 26, -10, corner), (T[5] + .9, 32.0, -4.2, corner), (KICK, 32.2, -3.8, corner), (NET + 2.5, 8, -9, goal)], hair="#3a2417", size=1.36)
boy = Player("#f2f3f5", "#20242e", [(0, 36.6, -3.4, corner), (ROLL, 36.6, -3.4, corner)], hair="#8a5a2c", size=1.05, socks="#20242e")
origi = Player(RED, RED, [(0, 1.0, -13, corner), (SEE, 2.0, -9.5, corner), (KICK, 2.6, -8.0, corner), (SHOT, 3.0, -5.8, goal), (NET + .3, 3.0, -5.8, (30, -10)), (END, 14, -7, (20, -20))],
               skin="#6b4128", hair="#0d0907", size=1.6)
origi.kicks, origi.cheer = [SHOT], NET + .2
stegen = Player(KEEP, KEEP, [(0, .6, -1.2, (-8, -12)), (KICK + .1, .6, -1.2, (-8, -12)), (KICK + .3, .6, -1.2, (30, -2)), (SHOT - .1, 1.2, -1.4, (3, -6))], hair="#c99a55", size=1.55)
stegen.dive = SHOT + .12
reds = [Player(RED, RED, [(0, x, y, goal), (NET + .3, x, y, goal), (NET + 3, x * .5 + 5, y * .5 - 4, goal)]) for x, y in ((-6, -10), (7, -14), (-13, -15), (-12, -20))]
barca = []
# Barcelona: looking anywhere but at the corner until the ball is on its way, then turning too late
for x, y, look in ((4.6, -4.4, (-20, -14)), (-1.6, -6.2, (-18, -18)), (-5.5, -7.5, (-25, -8)), (8.5, -9.0, (10, -30)),
                   (.5, -11.5, (-10, -30)), (-8, -13, (-30, -20)), (14, -12, (12, -30))):
    barca.append(Player(YEL, YEL, [(0, x, y, look), (KICK + .35, x, y, look), (KICK + .5, x, y, corner), (NET + .2, x, y, corner), (NET + .4, x, y, (0, 4))],
                        hair=["#1d130d", "#4a2e1a", "#0f0b09"][len(barca) % 3]))
everyone = [trent, shaq, boy, origi, stegen, *reds, *barca]

# ---------- ball ----------
ball = empty()
ball_mesh(.34, "#fbfbfb", "plastic", ball)
for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
    ball_mesh(.13, "#20242e", "plastic", ball, tuple(x * .25 for x in d))


def mix(p, q, u):
    return Vector(p).lerp(Vector(q), min(1, max(0, u)))


def ball_at(t):
    spot = (*corner, .34)
    if t < ROLL:
        return Vector((36.2, -3.2, .34))
    if t < PLACE:
        return mix((36.2, -3.2, .34), spot, (t - ROLL) / (PLACE - ROLL))
    if t < KICK:
        return Vector(spot)
    foot = (3.3, -5.2, .5)
    if t < SHOT:
        u = (t - KICK) / (SHOT - KICK)
        return mix(spot, foot, u) + Vector((0, 0, 1.6 * math.sin(math.pi * u)))
    back = (-1.3, 1.6, 1.9)
    if t < NET:
        return mix(foot, back, (t - SHOT) / (NET - SHOT))
    u = min(1, (t - NET) / .7)
    return mix(back, (-1.3, 1.2, .34), u * u)


# ---------- drawn lines ----------
def arrow(points, color, width=.42, z=.09):
    """A glowing dashed arrow on the grass that grows: returns a function of how much to show (0-1)."""
    pts = [Vector((x, y, 0)) for x, y in points]
    total = sum((q - p).length for p, q in zip(pts, pts[1:]))
    parts, done = [], 0
    for p, q in zip(pts, pts[1:]):
        d, u = (q - p), 0
        n = d.normalized()
        while u < d.length:
            s, e = p + n * u, p + n * min(d.length, u + 1.1)
            parts.append(((done + u) / total, line(s.x, s.y, e.x, e.y, width, color, z, 1.6)))
            u += 1.7
        done += d.length
    n = (pts[-1] - pts[-2]).normalized()
    s, side = pts[-1], Vector((-n.y, n.x, 0))
    tip = [s + n * 1.3, s - n * .3 + side * .9, s - n * .3 - side * .9]
    parts.append((1.0, mesh([(v.x, v.y, z) for v in tip], [(0, 1, 2)], color, glow=1.6)))

    def show(f):
        for at, o in parts:
            o.hide_render = not (f > 0 and at <= f)
    show(0)
    return show


def ring(x, y, color, rad=2.0):
    root = empty(at=(x, y, 0))
    for k in range(28):
        u, v = k / 28 * 2 * math.pi, (k + .75) / 28 * 2 * math.pi
        line(rad * math.cos(u), rad * math.sin(u), rad * math.cos(v), rad * math.sin(v), .3, color, .1, 1.8, root)

    def show(on, at=None, t=0):
        for o in root.children:
            o.hide_render = not on
        if at is not None:
            root.location = (at.x, at.y, 0)
        root.rotation_euler = (0, 0, t * 1.2)
    show(False)
    return show


walk_arrow = arrow([(32.4, -2.3), (29.4, -5.2)], "#ffffff")
pass_arrow = arrow([(32.2, -1.0), (20, -2.6), (10, -4.0), (4.6, -5.2)], "#ffdf3a", .5)
shot_arrow = arrow([(2.8, -4.8), (-.6, -.6)], "#ffdf3a", .5)
gaze = [arrow([(x + 1.2 * np.sign(lx - x), y - 1.0), (x + (lx - x) / math.hypot(lx - x, ly - y) * 5, y + (ly - y) / math.hypot(lx - x, ly - y) * 5)], "#7fd4ff", .45)
        for (x, y, lx, ly) in ((4.6, -4.4, -20, -14), (-1.6, -6.2, -18, -18), (-5.5, -7.5, -25, -8), (8.5, -9.0, 10, -30), (.5, -11.5, -10, -30))]
origi_ring = ring(3, -7, "#ff3b4e")
trent_ring = ring(33, -1.7, "#ffffff", 1.8)

# ---------- camera ----------
cam = link(bpy.data.objects.new("cam", bpy.data.cameras.new("cam")))
sc.camera = cam
cam.data.sensor_fit = "VERTICAL"
# (from line, camera from, to, look from, to, lens)
SHOTS = [(0, (27, -34, 17), (25, -30, 14), (13, -4, 0), (13, -4, 0), 30),
         (1, (-4, -36, 13), (0, -33, 11), (0, -4, 1), (0, -3, 1), 36),
         (2, (-1, -40, 34), (-1, -36, 30), (1, -7, 0), (1, -7, 0), 37),
         (3, (27.0, -11.5, 5.0), (28.2, -10, 4.4), (34.4, -2.0, 1.0), (34.0, -1.8, 1.0), 40),
         (4, (33, -23, 15), (32, -21, 13.5), (29.8, -4.2, .6), (29.8, -4.0, .6), 36),
         (6, (42, -1.0, 6.5), (39.5, -2.4, 5.6), (14, -5.4, 1.0), (8, -6, 1.0), 40),
         (7, (-6, -22, 7), (-3, -18, 5.4), (2, -3.5, 1.4), (1.2, -2.5, 1.4), 40),
         (8, (50, -9, 19), (45, -13, 17), (20, -3, 0), (13, -5, 0), 29),
         (9, (12, -26, 9), (9, -20, 7), (5, -6, 1.5), (7, -6, 1.6), 38),
         (10, (1, -42, 36), (1, -46, 40), (4, -8, 0), (4, -8, 0), 36)]


def camera(t):
    n = max(i for i, s in enumerate(SHOTS) if t >= (T[s[0]] - .12 if s[0] else 0))
    s = SHOTS[n]
    t0 = T[s[0]] - .12 if s[0] else 0
    t1 = (T[SHOTS[n + 1][0]] - .12) if n + 1 < len(SHOTS) else END
    u = min(1, max(0, (t - t0) / (t1 - t0)))
    u = u * u * (3 - 2 * u)
    at, look = mix(s[1], s[2], u), mix(s[3], s[4], u)
    cam.location = at
    cam.rotation_euler = (look - at).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = s[5]
    return n


# ---------- words on the picture ----------
FONT = str(REPO / "assets/fonts/Fredoka-Bold.ttf")
BIG = str(REPO / "assets/fonts/Anton-Regular.ttf")


def font(size, path=FONT):
    return ImageFont.truetype(path, size)


def project(p):
    v = world_to_camera_view(sc, cam, Vector(p))
    return (v.x * W, (1 - v.y) * H) if v.z > 0 else None


def tag(d, p, text, color, fg="#ffffff", size=30):
    xy = project(p)
    if not xy or not (20 < xy[0] < W - 20 and 150 < xy[1] < H - 320):
        return
    f = font(size)
    w = d.textlength(text, font=f)
    x, y = min(max(xy[0], w / 2 + 22), W - w / 2 - 22), xy[1]
    d.rounded_rectangle((x - w / 2 - 14, y - size - 16, x + w / 2 + 14, y), 12, fill=color)
    d.polygon([(xy[0] - 9, y), (xy[0] + 9, y), (xy[0], y + 13)], fill=color)
    d.text((x - w / 2, y - size - 12), text, font=f, fill=fg)


def centred(d, y, text, f, fill="#ffffff", stroke=6):
    w = d.textlength(text, font=f)
    d.text(((W - w) / 2, y), text, font=f, fill=fill, stroke_width=stroke, stroke_fill="#000000")


HOT = {"BACKS.", "AWAY.", "BALL", "BOY", "WALKS", "ORIGI.", "ORIGI", "GOAL!", "ALONE.", "FINAL.", "BACK"}


def captions(d, t):
    for l in lines:
        if l["start"] - .05 <= t < l["end"] + .25:
            words = l["text"].upper().split()
            sizes = [len(w) + 1 for w in words]
            chunks, cur = [], []
            for w in words:
                cur.append(w)
                if len(cur) == 3 or w[-1] in ".?!":
                    chunks.append(cur)
                    cur = []
            if cur:
                chunks.append(cur)
            if len(chunks) > 1 and len(chunks[-1]) == 1:
                last = chunks.pop()
                chunks[-1] += last
            total, acc = sum(sizes), 0
            for ch in chunks:
                part = sum(len(w) + 1 for w in ch)
                if t < l["start"] + (l["end"] - l["start"]) * (acc + part) / total or ch is chunks[-1]:
                    f = font(74, BIG)
                    while d.textlength(" ".join(ch), font=f) > W - 60:
                        f = font(f.size - 4, BIG)
                    x = (W - d.textlength(" ".join(ch), font=f)) / 2
                    for w in ch:
                        d.text((x, 990), w, font=f, fill="#ffdf3a" if w in HOT else "#ffffff", stroke_width=7, stroke_fill="#000000")
                        x += d.textlength(w + " ", font=f)
                    return
                acc += part


def overlay(img, t, shot):
    d = ImageDraw.Draw(img)
    if t < T[2]:
        centred(d, 110, "THE CORNER THAT", font(62, BIG))
        centred(d, 180, "BEAT BARCELONA", font(62, BIG), "#ffdf3a")
    if t >= T[1] - .1:  # the scoreboard
        score = "4 - 0  (4 - 3)" if t >= NET else "3 - 0  (3 - 3)"
        d.rounded_rectangle((150, 40, 570, 96), 14, fill="#10141f")
        d.rectangle((150, 40, 162, 96), fill=RED)
        d.rectangle((558, 40, 570, 96), fill=YEL)
        d.text((182, 52), "LIV", font=font(30), fill="#ffffff")
        d.text((490, 52), "BAR", font=font(30), fill="#ffffff")
        f = font(30)
        d.text(((W - d.textlength(score, font=f)) / 2, 52), score, font=f, fill="#ffdf3a")
    if T[1] - .1 <= t < T[2]:
        centred(d, 290, "79th MINUTE", font(46, BIG))
    head = Vector((0, 0, 3.0))
    if shot in (3, 4):
        tag(d, trent.where(t) + head, "ALEXANDER-ARNOLD", RED)
        tag(d, boy.where(t) + Vector((0, 0, 2.2)), "BALL BOY, 14", "#10141f")
    if shot in (0, 2) and t >= T[2]:
        tag(d, (30, -4, 3), "CORNER", RED)
    if shot == 4 and t >= T[5] - .1:
        tag(d, shaq.where(t) + head, "SHAQIRI", RED)
    if shot in (5, 6, 7, 8) and t < T[10]:
        tag(d, origi.where(t) + Vector((0, 0, 3.4)), "ORIGI", RED, size=36)
    if shot == 6:
        tag(d, stegen.where(t) + head, "TER STEGEN", "#1f7a40")
    if shot == 5:
        tag(d, trent.where(t) + head, "ALEXANDER-ARNOLD", RED)
    if NET <= t < T[10]:
        centred(d, 190, "GOAL!", font(150, BIG), "#ffdf3a", 9)
    if t >= T[10]:
        centred(d, 150, "WOULD YOU HAVE", font(60, BIG))
        centred(d, 218, "SEEN IT? YES / NO", font(60, BIG), "#ffdf3a")
    captions(d, t)
    centred(d, H - 46, "our 3D reconstruction, positions approximate", font(22), "#dfe5ee", 3)
    return img


def frame(t, path):
    for p in everyone:
        p.pose(t)
    b = ball_at(t)
    ball.location = b
    ball.rotation_euler = (t * 9 if KICK < t < NET else 0, t * 4 if (ROLL < t < PLACE or KICK < t < NET) else 0, 0)
    shot = camera(t)
    bpy.context.view_layer.update()
    walk_arrow((t - WALK) / .7 if WALK <= t < SEE else 0)
    pass_arrow((t - KICK) / (SHOT - KICK) if KICK <= t < NET else (1 if t >= T[10] else 0))
    shot_arrow((t - SHOT) / .3 if t >= SHOT and (t < NET + .8 or t >= T[10]) else 0)
    for i, g in enumerate(gaze):
        g((t - T[2] - .5 - i * .1) / .5 if T[2] <= t < T[3] else 0)
    origi_ring(SEE <= t < SHOT, origi.where(t), t)
    trent_ring(T[3] <= t < T[4] + .9, trent.where(t), t)
    r.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    overlay(Image.open(path).convert("RGB"), t, shot).save(path.with_suffix(".jpg"), quality=93)
    path.unlink()


out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
if a.stills:
    for i, t in enumerate(float(x) for x in a.stills.split(",")):
        frame(t, out / f"s{i:02d}.png")
else:
    k, n = (int(x) for x in a.part.split("/"))
    for f in range(k - 1, int(END * FPS), n):
        if not (out / f"f{f:05d}.jpg").exists():
            frame(f / FPS, out / f"f{f:05d}.png")
print("done", END)
