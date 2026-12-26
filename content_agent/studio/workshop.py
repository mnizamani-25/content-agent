"""Builds the machines of "how it works" videos: solid parts in metal and plastic, housings that are cut open at the front so
you can look inside, and glowing drops for what flows through. Runs inside Blender's Python; shoot.py films it.
"""
from __future__ import annotations

import colorsys
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import machines, sets, shapes
from .shapes import block, empty, material

WALLS = ("#23445f", "#33406e", "#1f4f52", "#4b3a63")  # one per video


def _stuff(color: str):
    """Greys are metal, colours are smooth plastic."""
    c = color.lstrip("#")
    try:
        r, g, b = (int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        r, g, b = .56, .72, 1
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    v = min(.93, max(.16, v))  # black and pure white have no shape left under these lights
    r, g, b = colorsys.hsv_to_rgb(h, min(s, .88), v)
    name = "#%02x%02x%02x" % tuple(round(q * 255) for q in (r, g, b))
    return material(name, "plastic", **({"Metallic": .55, "Roughness": .30} if s < .16 else {"Roughness": .24}))


def _lathe(rows, segs=56):
    """Turn an outline [(radius, height)] around the upright axis."""
    bm = bmesh.new()
    rings = [[bm.verts.new((r * math.cos(a), r * math.sin(a), z)) for a in np.linspace(0, 2 * math.pi, segs, endpoint=False)] if r > 1e-5 else [bm.verts.new((0, 0, z))] for r, z in rows]
    for p, q in zip(rings, rings[1:]):
        for i in range(segs):
            j = (i + 1) % segs
            f = [p[i % len(p)], p[j % len(p)], q[j % len(q)], q[i % len(q)]]
            f = list(dict.fromkeys(f))
            if len(f) > 2:
                bm.faces.new(f)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _sweep(line, r, segs=20, half=False):
    """A tube along a line; half = only its back, like a gutter that's open towards us."""
    bm, rows, p = bmesh.new(), [], np.asarray(line)
    way = np.gradient(p, axis=0)
    way /= np.maximum(1e-9, np.linalg.norm(way, axis=1))[:, None]
    last = None
    for q, d in zip(p, way):
        a = np.array([0, 1, 0]) - d * d[1]  # as much as possible away from us
        if np.linalg.norm(a) < .25:
            a = last if last is not None else np.array([0, 0, 1.0])
            a = a - d * (a @ d)
        a = a / np.linalg.norm(a)
        last, b = a, np.cross(d, a)
        turn = np.linspace(-math.pi / 2, math.pi / 2, segs // 2 + 1) if half else np.linspace(0, 2 * math.pi, segs, endpoint=False)
        rows.append([bm.verts.new(q + r * (math.cos(t) * a + math.sin(t) * b)) for t in turn])
    for u, v in zip(rows, rows[1:]):
        for i in range(len(u) - (1 if half else 0)):
            j = (i + 1) % len(u)
            bm.faces.new((u[i], u[j], v[j], v[i]))
    if not half:
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _gear(r, deep, teeth):
    bm, pts = bmesh.new(), []
    for k in range(teeth):
        a = 2 * math.pi * k / teeth
        for u, q in ((0, .80), (.16, .80), (.30, 1.0), (.62, 1.0), (.76, .80)):
            pts.append((r * q * math.cos(a + u * 2 * math.pi / teeth), r * q * math.sin(a + u * 2 * math.pi / teeth)))
    hole = [(r * .16 * math.cos(a), r * .16 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, len(pts), endpoint=False)]
    front, back, hf, hb = ([bm.verts.new((x, s * deep / 2, z)) for x, z in w] for w, s in ((pts, -1), (pts, 1), (hole, -1), (hole, 1)))
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((front[i], front[j], back[j], back[i]))
        bm.faces.new((hf[i], hf[j], hb[j], hb[i]))
        bm.faces.new((front[i], front[j], hf[j], hf[i]))
        bm.faces.new((back[i], back[j], hb[j], hb[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _mesh(p: machines.Piece, sharp: bool = False):
    """The part as plain geometry around 0, 0, 0, and how round its edges still have to become."""
    s, h = p.size, p.half
    if p.shape == "box":
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2)
        for v in bm.verts:
            v.co = (v.co.x * h[0], v.co.y * h[1], v.co.z * h[2])
        return bm, min(.03, .16 * 2 * min(h))
    if p.shape == "sphere":
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=28, radius=h[0])
        return bm, 0
    if p.shape == "torus":
        r = h[1]
        bm = bmesh.new()
        line = [((h[0] - r) * math.cos(a), 0, (h[0] - r) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)]
        rows = [[bm.verts.new(Vector(q) + Vector((q[0], 0, q[2])).normalized() * r * math.cos(t) + Vector((0, r * math.sin(t), 0))) for t in np.linspace(0, 2 * math.pi, 18, endpoint=False)] for q in line]
        for u, v in zip(rows, rows[1:] + rows[:1]):
            for i in range(18):
                bm.faces.new((u[i], u[(i + 1) % 18], v[(i + 1) % 18], v[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return bm, 0
    if p.shape == "cone":
        return _lathe([(0, -h[2]), (h[0], -h[2]), (h[0] * .985, -h[2] + .01), (.012, h[2]), (0, h[2])]), 0
    if p.shape == "gear":
        return _gear(h[0], 2 * h[1], int(s[2]) if len(s) > 2 and 5 <= s[2] <= 40 else 14), .008
    if p.shape == "pipe":
        return _sweep(p.line - p.at, h[0], half=not p.solid), 0
    if p.shape == "coil":
        turns = s[2] if len(s) > 2 and s[2] else 7
        wire = min(.16 * h[0], h[2] / turns * .72)
        a = np.linspace(0, turns * 2 * math.pi, int(turns * 26))
        return _sweep(np.stack([(h[0] - wire) * np.cos(a), (h[0] - wire) * np.sin(a), np.linspace(-h[2] + wire, h[2] - wire, len(a))], 1), wire, 10), 0
    if sharp:  # a housing: rounded edges would fold over when its walls get thicker
        return _lathe([(0, -h[2]), (h[0], -h[2]), (h[0], h[2]), (0, h[2])]), 0
    b = min(.022, .2 * h[0], .4 * h[2])  # cylinder
    return _lathe([(0, -h[2]), (h[0] - b, -h[2]), (h[0] - b * .3, -h[2] + b * .3), (h[0], -h[2] + b), (h[0], h[2] - b), (h[0] - b * .3, h[2] - b * .3), (h[0] - b, h[2]), (0, h[2])]), 0


def _object(name, bm, mats, parent, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    for m in mats:
        me.materials.append(m)
    if smooth:
        me.shade_auto_smooth(use_auto_smooth=True, angle=math.radians(38)) if hasattr(me, "shade_auto_smooth") else me.shade_smooth()
        with bpy.context.temp_override(active_object=o, object=o, selected_objects=[o], selected_editable_objects=[o]):
            bpy.ops.object.shade_smooth_by_angle(angle=math.radians(38))
    o.parent = parent
    return o


class Built:
    """A machine on the table, ready to be moved."""

    def __init__(self, m: machines.Machine, accent: str):
        self.m, self.root, self.moving, self.drops = m, empty("machine"), [], []
        still = empty("still", self.root)
        for p in m.parts:
            turn = Matrix(p.turn.tolist()).to_4x4()
            alive = bool(p.spin) or bool(p.move.any())
            stuff = _stuff(p.color)
            if p.shape == "fan":
                g = self._fan(p, stuff)
            else:
                house = not p.solid and not p.spin and p.shape not in ("gear", "coil")
                bm, edge = _mesh(p, sharp=house)
                if house:
                    g = self._open(p, bm, turn, stuff, accent)
                    turn = Matrix.Identity(4)
                else:
                    if edge:
                        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=edge, segments=3, profile=.5, affect="EDGES") if p.shape == "box" else None
                    g = _object(p.shape, bm, [stuff], None)
            g.parent = self.root if alive else still
            g.matrix_world = Matrix.Translation(p.at) @ turn
            if alive:
                self.moving.append((g, p, turn))
        sets.fuse(still)
        for f in m.flows:
            _object("way", _sweep(f.line, .011, 8), [material(f.color, "matte", glow=.35)], self.root)
            drop = material(f.color, "matte", glow=1.9)
            drop.cycles.emission_sampling = "NONE"  # it glows for the camera; lighting the room with it costs a lot of noise
            for _ in f.dots(0):
                self.drops.append((shapes.rod("drop", (0, 0, -.08), (0, 0, .03), .010, drop, self.root, r2=.038, segs=12), f))
        self.flashes = [(f, *self._flash(f)) for f in m.flashes]

    def _flash(self, f):
        """A ball of light with a soft edge and rays around it, and a lamp that lights up everything near it."""
        mat = bpy.data.materials.new("flash")
        mat.use_nodes = True
        n, w = mat.node_tree.nodes, mat.node_tree.links
        n.clear()
        light, clear, mix, out, edge, soft = (n.new(k) for k in ("ShaderNodeEmission", "ShaderNodeBsdfTransparent", "ShaderNodeMixShader", "ShaderNodeOutputMaterial", "ShaderNodeLayerWeight", "ShaderNodeMath"))
        soft.operation, soft.inputs[1].default_value = "POWER", 2.2
        turned = n.new("ShaderNodeMath")
        turned.operation, turned.inputs[0].default_value = "SUBTRACT", 1.0
        there = n.new("ShaderNodeMath")  # it fades by getting clear, not dark
        there.operation = "MULTIPLY"
        w.new(edge.outputs["Facing"], turned.inputs[1])
        w.new(turned.outputs[0], soft.inputs[0])
        w.new(soft.outputs[0], there.inputs[0])
        w.new(there.outputs[0], mix.inputs[0])
        w.new(clear.outputs[0], mix.inputs[1])
        w.new(light.outputs[0], mix.inputs[2])
        w.new(mix.outputs[0], out.inputs[0])
        mat.cycles.emission_sampling = "NONE"  # the lamp does the lighting
        color = shapes.rgb(f.color)
        heat = n.new("ShaderNodeValToRGB")  # its own colour at the edge, nearly white in the middle
        heat.color_ramp.elements[0].position, heat.color_ramp.elements[0].color = .25, (*color, 1)
        heat.color_ramp.elements[1].position, heat.color_ramp.elements[1].color = .95, (*(.4 * q + .6 * p for q, p in zip(color, (1, .93, .68))), 1)
        w.new(turned.outputs[0], heat.inputs[0])
        w.new(heat.outputs[0], light.inputs[0])
        g = empty("flash", self.root)
        g.location = f.at
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=36, v_segments=20, radius=.62)
        _object("ball", bm, [mat], g)
        rays = mat.copy()  # the same light, without the soft edge
        rn, rw = rays.node_tree.nodes, rays.node_tree.links
        rmix, rthere = (next(q for q in rn if q.name == p.name) for p in (mix, there))
        rw.remove(rthere.inputs[0].links[0])
        rthere.inputs[0].default_value = 1.0
        next(q for q in rn if q.name == light.name).inputs[1].default_value = 3.4
        rays.cycles.emission_sampling = "NONE"
        for k in range(11):
            a, far = 2 * math.pi * k / 11 + .2, (1.06, .78, .92)[k % 3]
            d = Vector((math.cos(a), -.35, math.sin(a))).normalized()
            shapes.rod("ray", d * .45, d * far, .055, rays, g, r2=.006, segs=6)
        lamp = bpy.data.lights.new("flash", "POINT")
        lamp.color, lamp.shadow_soft_size = tuple(.6 * q + .4 for q in color), .06
        o = bpy.data.objects.new("flash", lamp)
        bpy.context.scene.collection.objects.link(o)
        o.parent, o.location = g, (0, -.1, 0)
        light.inputs[1].default_value = 2.6
        return g, (there, rthere), lamp

    def _fan(self, p, stuff):
        g, r, deep = empty("fan"), p.half[0], 2 * p.half[1]
        many = int(p.size[2]) if len(p.size) > 2 and 2 <= p.size[2] <= 40 else 9
        hub = shapes.ball("hub", (r * .24, deep * .75, r * .24), _stuff("#c3c9d4"), g)
        hub.location.y = 0
        for k in range(many):
            bm, rows = bmesh.new(), []
            wide = min(.9 * 2 * math.pi / many, .75)
            for q in np.linspace(.2, 1, 7):
                twist = math.radians(58 - 34 * q)
                row = []
                for u in np.linspace(-.5, .5, 6):
                    a = u * wide * (1.05 - .35 * q) + .22 * q * q
                    row.append(bm.verts.new((r * q * math.cos(a), u * deep * math.sin(twist) * 1.1, r * q * math.sin(a))))
                rows.append(row)
            for a, b in zip(rows, rows[1:]):
                for i in range(5):
                    bm.faces.new((a[i], a[i + 1], b[i + 1], b[i]))
            o = _object("blade", bm, [stuff], g)
            thick = o.modifiers.new("thick", "SOLIDIFY")
            thick.thickness, thick.offset = .018, 0
            shapes.bake(o)
            o.rotation_euler = (0, 2 * math.pi * k / many, 0)
        return sets.fuse(g)

    @staticmethod
    def _open(p, bm, turn, stuff, accent):
        """Cut the front half away and give what's left thick walls, with the cut in a bright colour, like a real cutaway."""
        bm.transform(turn)
        if p.shape != "pipe":
            geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
            bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, 0), plane_no=(0, -1, 0), clear_outer=True)
        o = _object("housing", bm, [stuff, material(accent, "plastic", glow=.12)], None)
        wall = o.modifiers.new("wall", "SOLIDIFY")
        wall.thickness = max(.022, min(.055, .10 * 2 * float(min(p.half)))) if p.shape != "pipe" else max(.012, .16 * p.half[0])
        wall.offset, wall.use_even_offset, wall.use_rim, wall.material_offset_rim = (-1 if p.shape != "pipe" else 1), True, True, 1
        return shapes.bake(o)

    def pose(self, t: float) -> None:
        for g, p, turn in self.moving:
            spin = Matrix.Rotation(p.spin * t * 2 * math.pi, 4, "Y" if p.shape in machines.FACING else "Z") if p.spin else Matrix.Identity(4)
            g.matrix_local = Matrix.Translation(p.where(t)) @ turn @ spin
        k = 0
        for f in self.m.flows:
            for at, way, size in f.dots(t):
                o = self.drops[k][0]
                o.location = at
                o.rotation_quaternion = Vector(way).to_track_quat("Z", "Y")
                o.scale = (max(.02, size),) * 3
                k += 1
        for f, g, there, lamp in self.flashes:
            on = f.glow(t)
            for o in sets._all(g):
                o.hide_render = on < .03
            g.scale = (f.size * (.55 + .45 * min(1, f.since(t) / .12)) * (.35 + .65 * on ** .5),) * 3
            for q in there:
                q.inputs[1].default_value = min(1.0, 1.25 * on)
            lamp.energy = 260 * f.size ** 1.5 * on


def room(p, accent, wall=WALLS[0]):
    """A photographer's backdrop with a round table: the floor curves up into the wall, so there's no corner to see."""
    bm, rows = bmesh.new(), []
    line = [(-7.0, 0.0), (2.2, 0.0)] + [(2.2 + 2.2 * math.sin(a), 2.2 - 2.2 * math.cos(a)) for a in np.linspace(.08, math.pi / 2, 14)] + [(4.4, 9.0)]
    for y, z in line:
        rows.append([bm.verts.new((x, y, z)) for x in (-22, 22)])  # so wide that a fast swing never sees its end
    for a, b in zip(rows, rows[1:]):
        bm.faces.new((a[0], a[1], b[1], b[0]))
    _object("cove", bm, [material(wall, "matte", **{"Roughness": .62})], p)
    top = _object("table", _lathe([(0, -.10), (1.30, -.10), (1.32, -.085), (1.32, -.02), (1.30, 0), (0, 0)], 96), [material(tuple(min(1.0, 1.5 * q + .012) for q in shapes.rgb(wall)), "plastic", **{"Roughness": .35})], p)
    top.location.z = .10
    return sets.Place(
        lights=[("AREA", (-2.3, -2.6, 3.0), (0, 0, .9), 1.5, 210, "#fff3e2"), ("AREA", (2.9, -1.4, 2.0), (0, 0, .9), 1.6, 80, "#cfe4ff"),
                ("AREA", (1.2, 2.2, 3.1), (0, 0, 1.0), 1.0, 120, "#ffffff"), ("AREA", (0, 1.6, .5), (0, 4.4, 1.9), 1.6, 95, "#7fc4ff")],
        air=("#cfe0f5", .42))
