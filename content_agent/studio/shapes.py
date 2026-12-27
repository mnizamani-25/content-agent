"""Building blocks for the 3D studio: materials and rounded toy-like shapes. Runs inside Blender's Python (bpy)."""
from __future__ import annotations

import math
import re

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

_mats: dict = {}


def is_color(c: str) -> bool:
    return bool(re.fullmatch("#(?:[0-9a-fA-F]{3}){1,2}", c))


def channels(c: str) -> list[int]:
    """Red, green and blue of '#rrggbb' or '#rgb', 0-255. Anything else is grey: better than no video."""
    c = c[1:] if is_color(c) else "9aa3b0"
    return [int(x, 16) for x in ([c[i:i + 2] for i in (0, 2, 4)] if len(c) == 6 else [q * 2 for q in c])]


def rgb(c) -> tuple[float, float, float]:
    """'#rrggbb' as the linear colour Blender wants."""
    if not isinstance(c, str):
        return tuple(c)
    v = [x / 255 for x in channels(c)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in v)


KINDS = {  # how each stuff reflects light (extra coat layers look the same here and cost a lot of time)
    "skin": {"Roughness": 0.46, "Specular IOR Level": 0.42},
    "cloth": {"Roughness": 0.85, "Specular IOR Level": 0.22},
    "hair": {"Roughness": 0.34, "Specular IOR Level": 0.55},
    "plastic": {"Roughness": 0.28, "Specular IOR Level": 0.55},
    "gloss": {"Roughness": 0.07, "Specular IOR Level": 0.8},
    "matte": {"Roughness": 0.8, "Specular IOR Level": 0.25},
    "metal": {"Roughness": 0.3, "Metallic": 0.9},
}


def _weave(tree, b):
    """Threads both ways and a little fuzz, so clothes look woven and not like plastic. It's a formula, not a picture, and it
    sticks to the thing when that moves. Finer or deeper than this, and it shimmers on a phone."""
    n, link = tree.nodes, tree.links.new
    at, both, bump = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeMath"), n.new("ShaderNodeBump")
    both.operation = "MAXIMUM"
    for i, way in enumerate("XZ"):
        thread = n.new("ShaderNodeTexWave")
        thread.bands_direction = way
        thread.inputs["Scale"].default_value, thread.inputs["Distortion"].default_value = 38, .5
        link(at.outputs["Object"], thread.inputs["Vector"])
        link(thread.outputs[1], both.inputs[i])
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = .32, .005
    link(both.outputs[0], bump.inputs["Height"])
    link(bump.outputs[0], b.inputs["Normal"])
    b.inputs["Sheen Weight"].default_value, b.inputs["Sheen Roughness"].default_value = .14, .5


def material(color, kind: str = "matte", glow: float = 0.0, **over):
    """A material, shared by everything that uses the same colour and stuff."""
    key = (color if isinstance(color, str) else tuple(color), kind, glow, tuple(sorted(over.items())))
    if key in _mats:
        return _mats[key]
    m = bpy.data.materials.new(f"{kind}-{color}")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb(color), 1)
    for k, v in {**KINDS[kind], **over}.items():
        b.inputs[k].default_value = v
    if glow:
        b.inputs["Emission Color"].default_value = (*rgb(color), 1)
        b.inputs["Emission Strength"].default_value = glow
    elif kind == "cloth":
        _weave(m.node_tree, b)
    _mats[key] = m
    return m


def fade(low, high, top: float, glow: float = 1.0):
    """A glowing backdrop that goes from one colour at the ground to another at height `top`: skies."""
    key = ("fade", low, high, top, glow)
    if key in _mats:
        return _mats[key]
    m = bpy.data.materials.new(f"fade-{low}-{high}")
    m.use_nodes = True
    t, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (0, 0, 0, 1), 1
    b.inputs["Emission Strength"].default_value = glow
    where, split, ramp, mix = (t.nodes.new(f"ShaderNode{n}") for n in ("TexCoord", "SeparateXYZ", "MapRange", "MixRGB"))
    ramp.inputs["From Max"].default_value = top
    mix.inputs["Color1"].default_value, mix.inputs["Color2"].default_value = (*rgb(low), 1), (*rgb(high), 1)
    t.links.new(where.outputs["Object"], split.inputs[0])
    t.links.new(split.outputs["Z"], ramp.inputs["Value"])
    t.links.new(ramp.outputs["Result"], mix.inputs["Fac"])
    t.links.new(mix.outputs["Color"], b.inputs["Emission Color"])
    _mats[key] = m
    return m


def forget() -> None:
    _mats.clear()


def empty(name: str, parent=None, at=(0, 0, 0)):
    o = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(o)
    o.parent, o.location = parent, at
    return o


def _finish(name, bm, mat, parent, at, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        me.shade_smooth()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.data.materials.append(mat)
    o.parent, o.location = parent, at
    return o


class Soft:
    """A soft rounded block (a 'squircle' solid): |x/a|^n + |y/b|^n + |z/c|^n = 1, tapered from bottom to top.
    Keeps its formula, so faces and clothes can be laid exactly on its surface."""

    def __init__(self, a, b, c, n=4.0, taper=(1.0, 1.0)):
        self.a, self.b, self.c, self.n, self.taper = a, b, c, n, taper

    def k(self, z):
        t = np.clip((np.asarray(z) / self.c + 1) / 2, 0, 1)
        return self.taper[0] + (self.taper[1] - self.taper[0]) * t

    def front(self, x, z):
        """How far out the front (or back, sign flipped) is at x, z."""
        k = self.k(z)
        inside = 1 - np.abs(np.asarray(x) / (self.a * k)) ** self.n - np.abs(np.asarray(z) / self.c) ** self.n
        return self.b * k * np.clip(inside, 0.0, 1) ** (1 / self.n)

    def mesh(self, name, mat, parent=None, at=(0, 0, 0), div=20, grow=0.0, keep=None):
        """grow makes a slightly bigger copy (a jacket over a body); keep(x, y, z) picks the part to keep (a hair cap,
        whose edge is tucked in so there's no gap under it)."""
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=div - 1, use_grid_fill=True)
        a, b, c, n = self.a + grow, self.b + grow, self.c + grow, self.n
        for v in bm.verts:
            d = [math.tan(q * math.pi / 4) for q in v.co]
            r = (abs(d[0] / a) ** n + abs(d[1] / b) ** n + abs(d[2] / c) ** n) ** (-1 / n)
            z = d[2] * r
            k = float(self.k(z))
            v.co = (d[0] * r * k, d[1] * r * k, z)
        if keep:
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep(*f.calc_center_median())], context="FACES")
            edge = bmesh.ops.extrude_edge_only(bm, edges=[e for e in bm.edges if e.is_boundary])["geom"]
            for v in edge:
                if isinstance(v, bmesh.types.BMVert):
                    v.co *= 1 - .034 / max(.1, v.co.length)
        return _finish(name, bm, mat, parent, at)


def block(name, size, mat, parent=None, at=(0, 0, 0), round_=0.02, segs=4, taper=(1.0, 1.0)):
    """A box with rounded edges. size is the full size."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    for v in bm.verts:
        k = taper[1] if v.co.z > 0 else taper[0]
        v.co = (v.co.x * size[0] * k, v.co.y * size[1] * k, v.co.z * size[2])
    r = min(round_, min(size) * 0.49)
    if r > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=r, segments=segs, profile=0.5, affect="EDGES")
    return _finish(name, bm, mat, parent, at)


def ball(name, size, mat, parent=None, at=(0, 0, 0), segs=24):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=segs // 2, radius=1)
    size = (size,) * 3 if isinstance(size, (int, float)) else size
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    return _finish(name, bm, mat, parent, at)


def rod(name, a, b, r, mat, parent=None, r2=None, segs=20):
    """A capsule from point a to point b (r2: the radius at b)."""
    a, b = Vector(a), Vector(b)
    length = (b - a).length
    r2 = r if r2 is None else r2
    bm = bmesh.new()
    rings = []
    prof = [(-r * math.cos(t), r * math.sin(t)) for t in np.linspace(0.02, math.pi / 2, 6)]
    prof += [(length + r2 * math.sin(t), r2 * math.cos(t)) for t in np.linspace(0, math.pi / 2 - 0.02, 6)]
    for z, rad in prof:
        rings.append([bm.verts.new((rad * math.cos(t), rad * math.sin(t), z)) for t in np.linspace(0, 2 * math.pi, segs, endpoint=False)])
    for p, q in zip(rings, rings[1:]):
        for i in range(segs):
            bm.faces.new((p[i], p[(i + 1) % segs], q[(i + 1) % segs], q[i]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    o = _finish(name, bm, mat, parent, a)
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (b - a).to_track_quat("Z", "Y") if length > 1e-6 else o.rotation_quaternion
    return o


def turned(name, rows, mat, parent=None, at=(0, 0, 0), segs=36):
    """An outline [(radius, height)] turned around the upright axis: cups, vases."""
    bm = bmesh.new()
    rings = [[bm.verts.new((r * math.cos(a), r * math.sin(a), z)) for a in np.linspace(0, 2 * math.pi, segs, endpoint=False)] if r > 1e-5 else [bm.verts.new((0, 0, z))] for r, z in rows]
    for p, q in zip(rings, rings[1:]):
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new(list(dict.fromkeys((p[i % len(p)], p[j % len(p)], q[j % len(q)], q[i % len(q)]))))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _finish(name, bm, mat, parent, at)


def ring(name, radius, thick, mat, parent=None, at=(0, 0, 0), arc=(0, 360), segs=48, squash=1.0):
    """A ring (or part of one) standing up, facing the front. For glasses, headsets, handles."""
    bm = bmesh.new()
    full = arc[1] - arc[0] >= 360
    angles = np.linspace(math.radians(arc[0]), math.radians(arc[1]), segs, endpoint=not full)
    rows = []
    for t in angles:
        c = Vector((radius * math.cos(t), 0, radius * squash * math.sin(t)))
        out = Vector((math.cos(t), 0, math.sin(t)))
        rows.append([bm.verts.new(c + out * thick * math.cos(p) + Vector((0, thick * math.sin(p), 0)))
                     for p in np.linspace(0, 2 * math.pi, 10, endpoint=False)])
    pairs = list(zip(rows, rows[1:])) + ([(rows[-1], rows[0])] if full else [])
    for p, q in pairs:
        for i in range(10):
            bm.faces.new((p[i], p[(i + 1) % 10], q[(i + 1) % 10], q[i]))
    if not full:
        bm.faces.new(rows[0])
        bm.faces.new(list(reversed(rows[-1])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _finish(name, bm, mat, parent, at)


def clay(name, blobs, mat, parent=None, at=(0, 0, 0), voxel=0.014, smooth=6):
    """Melts balls together into one smooth lump, like modelling clay: hair, bushes, clouds.
    blobs: [(x, y, z, size)] where size is a radius or (rx, ry, rz)."""
    bm = bmesh.new()
    for x, y, z, s in blobs:
        s = (s,) * 3 if isinstance(s, (int, float)) else s
        m = Matrix.Translation((x, y, z)) @ Matrix.Diagonal((*s, 1))
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1, matrix=m)
    o = _finish(name, bm, mat, parent, at)
    r = o.modifiers.new("melt", "REMESH")
    r.mode, r.voxel_size, r.use_smooth_shade = "VOXEL", voxel, True
    s = o.modifiers.new("soft", "SMOOTH")
    s.factor, s.iterations = 0.6, smooth
    return bake(o)


def bake(o):
    """Turn modifiers into plain geometry, so every frame renders without working them out again."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    old, o.data = o.data, me
    o.modifiers.clear()
    bpy.data.meshes.remove(old)
    return o


class Patch:
    """A thin piece laid on a Soft shape's front whose outline can change every frame: eyes, brows, a mouth, a tie."""

    def __init__(self, name, soft: Soft, mat, parent, cols=24, rows=8, disc=False, back=False):
        self.soft, self.disc, self.sign = soft, disc, (1 if back else -1)
        if disc:  # a filled disc: rings around a centre point
            th = np.linspace(0, 2 * math.pi, cols, endpoint=False)
            rr = np.linspace(1 / rows, 1, rows)
            self.uv = np.concatenate([[[0.0, 0.0]], np.stack([np.outer(rr, np.cos(th)).ravel(), np.outer(rr, np.sin(th)).ravel()], 1)])
            faces = [(0, 1 + i, 1 + (i + 1) % cols) for i in range(cols)]
            for r in range(rows - 1):
                p, q = 1 + r * cols, 1 + (r + 1) * cols
                faces += [(p + i, q + i, q + (i + 1) % cols, p + (i + 1) % cols) for i in range(cols)]
        else:  # a strip: u across, v from the bottom edge to the top edge
            u, v = np.meshgrid(np.linspace(-1, 1, cols), np.linspace(0, 1, rows))
            self.uv = np.stack([u.ravel(), v.ravel()], 1)
            faces = [(r * cols + i, r * cols + i + 1, (r + 1) * cols + i + 1, (r + 1) * cols + i) for r in range(rows - 1) for i in range(cols - 1)]
        if back:
            faces = [tuple(reversed(f)) for f in faces]
        me = bpy.data.meshes.new(name)
        me.from_pydata([(x, 0, z) for x, z in self.uv], [], faces)
        me.shade_smooth()
        self.o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(self.o)
        self.o.data.materials.append(mat)
        self.o.parent = parent

    def lay(self, x, z, lift=0.004, dome=0.0):
        """Put the points at x, z on the surface, `lift` above it; dome raises the middle (glossy bead eyes)."""
        x, z = np.asarray(x, float), np.asarray(z, float)
        up = lift
        if dome:
            r2 = (self.uv ** 2).sum(1) if self.disc else self.uv[:, 0] ** 2 + (2 * self.uv[:, 1] - 1) ** 2
            up = lift + dome * np.sqrt(np.clip(1 - r2, 0, 1))
        y = self.sign * (self.soft.front(x, z) + up)
        self.o.data.vertices.foreach_set("co", np.stack([x, y, z], 1).ravel())
        self.o.data.update()

    def show(self, on: bool) -> None:
        self.o.hide_render = self.o.hide_viewport = not on
